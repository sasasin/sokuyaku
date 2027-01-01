package gguf

import (
	"bufio"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
	"sync"
	"syscall"
)

const (
	// MagicGGUF is the little-endian "GGUF" file header magic.
	MagicGGUF uint32 = 0x46554747
	// DefaultAlignment is the default GGUF tensor data alignment in bytes.
	DefaultAlignment uint64 = 32
)

// ValueType matches GGUF v3 metadata value types.
type ValueType uint32

const (
	ValUint8   ValueType = 0
	ValInt8    ValueType = 1
	ValUint16  ValueType = 2
	ValInt16   ValueType = 3
	ValUint32  ValueType = 4
	ValInt32   ValueType = 5
	ValFloat32 ValueType = 6
	ValBool    ValueType = 7
	ValString  ValueType = 8
	ValArray   ValueType = 9
	ValUint64  ValueType = 10
	ValInt64   ValueType = 11
	ValFloat64 ValueType = 12
)

// TensorType matches GGML / GGUF tensor quantization IDs.
type TensorType uint32

const (
	TypeF32  TensorType = 0
	TypeF16  TensorType = 1
	TypeQ4_0 TensorType = 2
	TypeQ4_1 TensorType = 3
	TypeQ5_0 TensorType = 6
	TypeQ5_1 TensorType = 7
	TypeQ8_0 TensorType = 8
	TypeQ8_1 TensorType = 9
	TypeQ2_K TensorType = 10
	TypeQ3_K TensorType = 11
	TypeQ4_K TensorType = 12
	TypeQ5_K TensorType = 13
	TypeQ6_K TensorType = 14
	TypeQ8_K TensorType = 15
	TypeBF16 TensorType = 30
)

var tensorTypeNames = map[TensorType]string{
	TypeF32:  "F32",
	TypeF16:  "F16",
	TypeQ4_0: "Q4_0",
	TypeQ4_1: "Q4_1",
	TypeQ5_0: "Q5_0",
	TypeQ5_1: "Q5_1",
	TypeQ8_0: "Q8_0",
	TypeQ8_1: "Q8_1",
	TypeQ2_K: "Q2_K",
	TypeQ3_K: "Q3_K",
	TypeQ4_K: "Q4_K",
	TypeQ5_K: "Q5_K",
	TypeQ6_K: "Q6_K",
	TypeQ8_K: "Q8_K",
	TypeBF16: "BF16",
}

func (t TensorType) String() string {
	if s, ok := tensorTypeNames[t]; ok {
		return s
	}
	return fmt.Sprintf("TYPE(%d)", uint32(t))
}

// BlockSpec returns (elements per block QK, bytes per block) for supported GGML types.
func (t TensorType) BlockSpec() (qk uint64, blockBytes uint64, ok bool) {
	switch t {
	case TypeF32:
		return 1, 4, true
	case TypeF16, TypeBF16:
		return 1, 2, true
	case TypeQ4_0:
		return 32, 18, true
	case TypeQ5_0:
		return 32, 22, true
	case TypeQ8_0:
		return 32, 34, true
	case TypeQ4_K:
		return 256, 144, true
	case TypeQ6_K:
		return 256, 210, true
	default:
		return 0, 0, false
	}
}

// TensorInfo describes one tensor in a GGUF file.
type TensorInfo struct {
	Name       string
	Dims       []uint64 // GGUF order: ne0 (innermost/contiguous), ne1, ne2, ne3
	Type       TensorType
	Offset     uint64 // relative to DataOffset
	FileOffset uint64 // absolute file offset (DataOffset + Offset)
	SizeBytes  uint64
	File       *File
}

// NumElements returns the product of all tensor dimensions.
func (ti *TensorInfo) NumElements() uint64 {
	if len(ti.Dims) == 0 {
		return 0
	}
	n := uint64(1)
	for _, d := range ti.Dims {
		n *= d
	}
	return n
}

// RowBytes returns the byte width of one innermost row.
func (ti *TensorInfo) RowBytes() (uint64, error) {
	if len(ti.Dims) == 0 {
		return 0, fmt.Errorf("tensor %s has 0 dims", ti.Name)
	}
	qk, bb, ok := ti.Type.BlockSpec()
	if !ok {
		return 0, fmt.Errorf("unsupported tensor type %s", ti.Type)
	}
	if ti.Dims[0]%qk != 0 {
		return 0, fmt.Errorf("tensor %s dim0=%d not divisible by QK=%d", ti.Name, ti.Dims[0], qk)
	}
	return (ti.Dims[0] / qk) * bb, nil
}

// File represents a parsed read-only GGUF v2/v3 file with optional read-only mmap view.
type File struct {
	Path       string
	Version    uint32
	Alignment  uint64
	DataOffset uint64
	FileSize   int64
	Metadata   map[string]any
	Tensors    []*TensorInfo
	TensorMap  map[string]*TensorInfo

	f          *os.File
	mmap       []byte
	prefetchWG sync.WaitGroup
}

// OpenOptions configures GGUF file parsing and memory mapping.
type OpenOptions struct {
	SkipLargeArrays bool
	Mmap            bool
}

func readHeader(r *countingReader, path string) (version uint32, tensorCount, kvCount uint64, err error) {
	magic, err := r.u32()
	if err != nil {
		return 0, 0, 0, fmt.Errorf("gguf %s: read magic: %w", path, err)
	}
	if magic != MagicGGUF {
		return 0, 0, 0, fmt.Errorf("gguf %s: invalid magic 0x%08x", path, magic)
	}
	version, err = r.u32()
	if err != nil {
		return 0, 0, 0, err
	}
	if version < 2 || version > 3 {
		return 0, 0, 0, fmt.Errorf("gguf %s: unsupported version %d", path, version)
	}
	tensorCount, err = r.u64()
	if err != nil {
		return 0, 0, 0, err
	}
	kvCount, err = r.u64()
	if err != nil {
		return 0, 0, 0, err
	}
	return version, tensorCount, kvCount, nil
}

func readMetadata(r *countingReader, gf *File, kvCount uint64, skipLarge bool) error {
	for i := range kvCount {
		key, err := r.str()
		if err != nil {
			return fmt.Errorf("gguf %s: kv[%d] key: %w", gf.Path, i, err)
		}
		vtype, err := r.u32()
		if err != nil {
			return fmt.Errorf("gguf %s: kv %q type: %w", gf.Path, key, err)
		}
		val, err := r.val(ValueType(vtype), skipLarge)
		if err != nil {
			return fmt.Errorf("gguf %s: kv %q val: %w", gf.Path, key, err)
		}
		gf.Metadata[key] = val
	}
	if a, ok := gf.Uint64("general.alignment"); ok && a > 0 {
		gf.Alignment = a
	}
	return nil
}

func readTensorEntry(r *countingReader, gf *File, idx uint64) (*TensorInfo, error) {
	name, err := r.str()
	if err != nil {
		return nil, fmt.Errorf("gguf %s: tensor[%d] name: %w", gf.Path, idx, err)
	}
	ndims, err := r.u32()
	if err != nil {
		return nil, err
	}
	dims := make([]uint64, ndims)
	for d := range ndims {
		dims[d], err = r.u64()
		if err != nil {
			return nil, err
		}
	}
	tt, err := r.u32()
	if err != nil {
		return nil, err
	}
	off, err := r.u64()
	if err != nil {
		return nil, err
	}
	ti := &TensorInfo{
		Name:   name,
		Dims:   dims,
		Type:   TensorType(tt),
		Offset: off,
		File:   gf,
	}
	if qk, bb, ok := ti.Type.BlockSpec(); ok && len(dims) > 0 && dims[0]%qk == 0 {
		rows := uint64(1)
		for _, d := range dims[1:] {
			rows *= d
		}
		ti.SizeBytes = (dims[0] / qk) * bb * rows
	}
	return ti, nil
}

// Open parses a GGUF v2/v3 file header and optionally mmaps the file read-only.
func Open(path string, opts OpenOptions) (*File, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	st, err := f.Stat()
	if err != nil {
		_ = f.Close()
		return nil, err
	}
	r := &countingReader{br: bufio.NewReaderSize(f, 1<<20)}
	version, tensorCount, kvCount, err := readHeader(r, path)
	if err != nil {
		_ = f.Close()
		return nil, err
	}
	gf := &File{
		Path:      path,
		Version:   version,
		Alignment: DefaultAlignment,
		FileSize:  st.Size(),
		Metadata:  make(map[string]any, kvCount),
		Tensors:   make([]*TensorInfo, 0, tensorCount),
		TensorMap: make(map[string]*TensorInfo, tensorCount),
		f:         f,
	}
	if err := readMetadata(r, gf, kvCount, opts.SkipLargeArrays); err != nil {
		_ = f.Close()
		return nil, err
	}
	for i := range tensorCount {
		ti, err := readTensorEntry(r, gf, i)
		if err != nil {
			_ = f.Close()
			return nil, err
		}
		gf.Tensors = append(gf.Tensors, ti)
		gf.TensorMap[ti.Name] = ti
	}
	pos := r.n
	if rem := pos % gf.Alignment; rem != 0 {
		pos += gf.Alignment - rem
	}
	gf.DataOffset = pos
	for _, ti := range gf.Tensors {
		ti.FileOffset = gf.DataOffset + ti.Offset
	}
	if opts.Mmap && gf.FileSize > 0 {
		mm, err := syscall.Mmap(int(f.Fd()), 0, int(gf.FileSize), syscall.PROT_READ, syscall.MAP_SHARED)
		if err != nil {
			_ = f.Close()
			return nil, fmt.Errorf("gguf %s: mmap(%d): %w", path, gf.FileSize, err)
		}
		gf.mmap = mm
	}
	return gf, nil
}

// StartPrefetch triggers background MADV_WILLNEED readahead on the mapped file.
func (gf *File) StartPrefetch() {
	if gf == nil || len(gf.mmap) == 0 {
		return
	}
	mm := gf.mmap
	gf.prefetchWG.Add(1)
	go func() {
		defer gf.prefetchWG.Done()
		_ = syscall.Madvise(mm, syscall.MADV_WILLNEED)
	}()
}

// Close unmaps any active mmap view and closes the underlying file.
func (gf *File) Close() error {
	if gf == nil {
		return nil
	}
	gf.prefetchWG.Wait()
	if gf.mmap != nil {
		_ = syscall.Munmap(gf.mmap)
		gf.mmap = nil
	}
	if gf.f != nil {
		err := gf.f.Close()
		gf.f = nil
		return err
	}
	return nil
}

// RawBytes returns a zero-copy mmap slice for tensor ti (requires OpenOptions.Mmap == true).
func (gf *File) RawBytes(ti *TensorInfo) ([]byte, error) {
	if gf.mmap == nil {
		return nil, fmt.Errorf("gguf %s: not mmapped", gf.Path)
	}
	end := ti.FileOffset + ti.SizeBytes
	if end > uint64(len(gf.mmap)) {
		return nil, fmt.Errorf("gguf %s: tensor %s [%d:%d] out of file bounds %d", gf.Path, ti.Name, ti.FileOffset, end, len(gf.mmap))
	}
	return gf.mmap[ti.FileOffset:end], nil
}

// String returns a string metadata value by key.
func (gf *File) String(key string) (string, bool) {
	v, ok := gf.Metadata[key]
	if !ok {
		return "", false
	}
	s, ok := v.(string)
	return s, ok
}

// Bool returns a bool metadata value by key.
func (gf *File) Bool(key string) (bool, bool) {
	v, ok := gf.Metadata[key]
	if !ok {
		return false, false
	}
	b, ok := v.(bool)
	return b, ok
}

// Uint64 returns an integer metadata value widened to uint64.
func (gf *File) Uint64(key string) (uint64, bool) {
	v, ok := gf.Metadata[key]
	if !ok {
		return 0, false
	}
	switch x := v.(type) {
	case uint64:
		return x, true
	case uint32:
		return uint64(x), true
	case uint16:
		return uint64(x), true
	case uint8:
		return uint64(x), true
	case int64:
		return uint64(x), true
	case int32:
		return uint64(x), true
	default:
		return 0, false
	}
}

// Float64 returns a floating-point metadata value widened to float64.
func (gf *File) Float64(key string) (float64, bool) {
	v, ok := gf.Metadata[key]
	if !ok {
		return 0, false
	}
	switch x := v.(type) {
	case float32:
		return float64(x), true
	case float64:
		return x, true
	default:
		return 0, false
	}
}

// StringSlice returns a string slice metadata value by key.
func (gf *File) StringSlice(key string) ([]string, bool) {
	v, ok := gf.Metadata[key]
	if !ok {
		return nil, false
	}
	s, ok := v.([]string)
	return s, ok
}

// Float32Slice returns a float32 slice metadata value by key.
func (gf *File) Float32Slice(key string) ([]float32, bool) {
	v, ok := gf.Metadata[key]
	if !ok {
		return nil, false
	}
	s, ok := v.([]float32)
	return s, ok
}

// Int32Slice returns an int32 slice metadata value by key.
func (gf *File) Int32Slice(key string) ([]int32, bool) {
	v, ok := gf.Metadata[key]
	if !ok {
		return nil, false
	}
	s, ok := v.([]int32)
	return s, ok
}

type countingReader struct {
	br *bufio.Reader
	n  uint64
}

func (r *countingReader) readFull(b []byte) error {
	n, err := io.ReadFull(r.br, b)
	r.n += uint64(n)
	return err
}

func (r *countingReader) skip(n uint64) error {
	for n > 0 {
		step := int(min(n, 1<<20))
		d, err := r.br.Discard(step)
		r.n += uint64(d)
		if err != nil {
			return err
		}
		n -= uint64(d)
	}
	return nil
}

func (r *countingReader) u8() (uint8, error) {
	b, err := r.br.ReadByte()
	if err == nil {
		r.n++
	}
	return b, err
}

func (r *countingReader) u16() (uint16, error) {
	var b [2]byte
	if err := r.readFull(b[:]); err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint16(b[:]), nil
}

func (r *countingReader) u32() (uint32, error) {
	var b [4]byte
	if err := r.readFull(b[:]); err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint32(b[:]), nil
}

func (r *countingReader) u64() (uint64, error) {
	var b [8]byte
	if err := r.readFull(b[:]); err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint64(b[:]), nil
}

func (r *countingReader) str() (string, error) {
	ln, err := r.u64()
	if err != nil {
		return "", err
	}
	if ln > 64<<20 {
		return "", fmt.Errorf("string length too large: %d", ln)
	}
	b := make([]byte, ln)
	if err := r.readFull(b); err != nil {
		return "", err
	}
	return string(b), nil
}

func (r *countingReader) skipStr() error {
	ln, err := r.u64()
	if err != nil {
		return err
	}
	return r.skip(ln)
}

func (r *countingReader) skipArray(elemType ValueType, cnt uint64) (any, error) {
	var width uint64
	switch elemType {
	case ValUint8, ValInt8, ValBool:
		width = 1
	case ValUint16, ValInt16:
		width = 2
	case ValUint32, ValInt32, ValFloat32:
		width = 4
	case ValUint64, ValInt64, ValFloat64:
		width = 8
	case ValString:
		for range cnt {
			if err := r.skipStr(); err != nil {
				return nil, err
			}
		}
		return fmt.Sprintf("<skipped string[%d]>", cnt), nil
	default:
		return nil, fmt.Errorf("cannot skip array of type %d", elemType)
	}
	return fmt.Sprintf("<skipped array[%d] of %d>", cnt, elemType), r.skip(cnt * width)
}

func (r *countingReader) readArray(elemType ValueType, cnt uint64, skipLarge bool) (any, error) {
	if skipLarge && cnt > 1024 {
		return r.skipArray(elemType, cnt)
	}
	switch elemType {
	case ValUint32:
		return r.readU32Slice(cnt)
	case ValInt32:
		return r.readI32Slice(cnt)
	case ValUint64:
		return r.readU64Slice(cnt)
	case ValInt64:
		return r.readI64Slice(cnt)
	case ValFloat32:
		return r.readF32Slice(cnt)
	case ValString:
		return r.readStringSlice(cnt)
	default:
		out := make([]any, cnt)
		for i := range cnt {
			v, err := r.val(elemType, skipLarge)
			if err != nil {
				return nil, err
			}
			out[i] = v
		}
		return out, nil
	}
}

func (r *countingReader) readU32Slice(cnt uint64) ([]uint32, error) {
	out := make([]uint32, cnt)
	for i := range cnt {
		v, err := r.u32()
		if err != nil {
			return nil, err
		}
		out[i] = v
	}
	return out, nil
}

func (r *countingReader) readI32Slice(cnt uint64) ([]int32, error) {
	out := make([]int32, cnt)
	for i := range cnt {
		v, err := r.u32()
		if err != nil {
			return nil, err
		}
		out[i] = int32(v)
	}
	return out, nil
}

func (r *countingReader) readU64Slice(cnt uint64) ([]uint64, error) {
	out := make([]uint64, cnt)
	for i := range cnt {
		v, err := r.u64()
		if err != nil {
			return nil, err
		}
		out[i] = v
	}
	return out, nil
}

func (r *countingReader) readI64Slice(cnt uint64) ([]int64, error) {
	out := make([]int64, cnt)
	for i := range cnt {
		v, err := r.u64()
		if err != nil {
			return nil, err
		}
		out[i] = int64(v)
	}
	return out, nil
}

func (r *countingReader) readF32Slice(cnt uint64) ([]float32, error) {
	out := make([]float32, cnt)
	for i := range cnt {
		v, err := r.u32()
		if err != nil {
			return nil, err
		}
		out[i] = math.Float32frombits(v)
	}
	return out, nil
}

func (r *countingReader) readStringSlice(cnt uint64) ([]string, error) {
	out := make([]string, cnt)
	for i := range cnt {
		s, err := r.str()
		if err != nil {
			return nil, err
		}
		out[i] = s
	}
	return out, nil
}

func (r *countingReader) val(vt ValueType, skipLarge bool) (any, error) {
	switch vt {
	case ValUint8:
		return r.u8()
	case ValInt8:
		v, err := r.u8()
		return int8(v), err
	case ValUint16:
		return r.u16()
	case ValInt16:
		v, err := r.u16()
		return int16(v), err
	case ValUint32:
		return r.u32()
	case ValInt32:
		v, err := r.u32()
		return int32(v), err
	case ValFloat32:
		v, err := r.u32()
		return math.Float32frombits(v), err
	case ValBool:
		v, err := r.u8()
		return v != 0, err
	case ValString:
		return r.str()
	case ValUint64:
		return r.u64()
	case ValInt64:
		v, err := r.u64()
		return int64(v), err
	case ValFloat64:
		v, err := r.u64()
		return math.Float64frombits(v), err
	case ValArray:
		et, err := r.u32()
		if err != nil {
			return nil, err
		}
		cnt, err := r.u64()
		if err != nil {
			return nil, err
		}
		return r.readArray(ValueType(et), cnt, skipLarge)
	default:
		return nil, fmt.Errorf("unknown GGUF value type %d", vt)
	}
}
