package tokenizer

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"syscall"
	"unsafe"
)

const (
	tokCacheHeaderSize = 8 + 256*4 + 4 + 4 + 16
	fnvOffset64        = uint64(14695981039346656037)
	fnvPrime64         = uint64(1099511628211)
)

var tokCacheMagic = [8]byte{'S', 'O', 'K', 'U', 'T', 'O', 'K', '2'}

func fnvMixByte(h uint64, b byte) uint64 {
	return (h ^ uint64(b)) * fnvPrime64
}

func fnvMixU32(h uint64, v uint32) uint64 {
	h = fnvMixByte(h, byte(v))
	h = fnvMixByte(h, byte(v>>8))
	h = fnvMixByte(h, byte(v>>16))
	return fnvMixByte(h, byte(v>>24))
}

func fnvMixU64(h uint64, v uint64) uint64 {
	h = fnvMixU32(h, uint32(v))
	return fnvMixU32(h, uint32(v>>32))
}

func tokCacheKey(tokens []string, scores []float32, tokenTypes []int32) string {
	h := fnvOffset64
	h = fnvMixU64(h, uint64(len(tokens)))
	for _, t := range tokens {
		h = fnvMixU32(h, uint32(len(t)))
		for i := range len(t) {
			h = fnvMixByte(h, t[i])
		}
	}
	for _, s := range scores {
		h = fnvMixU32(h, math.Float32bits(s))
	}
	h = fnvMixU32(h, uint32(len(tokenTypes)))
	for _, tt := range tokenTypes {
		h = fnvMixU32(h, uint32(tt))
	}
	return fmt.Sprintf("v2_%016x.bin", h)
}

func tokCachePath(key string) (string, bool) {
	dir, err := os.UserCacheDir()
	if err != nil || dir == "" {
		return "", false
	}
	return filepath.Join(dir, "sokuyaku", "tokcache", key), true
}

func buildSuffixHashTable(m map[int64]int32) ([]suffixSlot, uint64) {
	target := max(2, len(m)*2)
	size := 2
	for size < target {
		size <<= 1
	}
	mask := uint64(size - 1)
	slots := make([]suffixSlot, size)
	for k, v := range m {
		if v == 0 {
			continue
		}
		idx := hashPieceCode(k) & mask
		for slots[idx].val != 0 {
			idx = (idx + 1) & mask
		}
		slots[idx] = suffixSlot{key: k, val: v}
	}
	return slots, mask
}

func loadTokCache(path string) (byteTokens [256]int32, suffixTable []suffixSlot, suffixMask uint64, table []tableRow, mmapData []byte, ok bool) {
	f, err := os.Open(path)
	if err != nil {
		return byteTokens, nil, 0, nil, nil, false
	}
	defer func() { _ = f.Close() }()
	st, err := f.Stat()
	if err != nil || st.Size() < tokCacheHeaderSize {
		return byteTokens, nil, 0, nil, nil, false
	}
	data, err := syscall.Mmap(int(f.Fd()), 0, int(st.Size()), syscall.PROT_READ, syscall.MAP_SHARED)
	if err != nil {
		return byteTokens, nil, 0, nil, nil, false
	}
	fail := func() ([256]int32, []suffixSlot, uint64, []tableRow, []byte, bool) {
		_ = syscall.Munmap(data)
		return byteTokens, nil, 0, nil, nil, false
	}
	if [8]byte(data[:8]) != tokCacheMagic {
		return fail()
	}
	off := 8
	for i := range 256 {
		byteTokens[i] = int32(binary.LittleEndian.Uint32(data[off : off+4]))
		off += 4
	}
	nHash := int(binary.LittleEndian.Uint32(data[off : off+4]))
	off += 4
	nTable := int(binary.LittleEndian.Uint32(data[off : off+4]))
	if nHash < 2 || (nHash&(nHash-1)) != 0 || nTable < 0 {
		return fail()
	}
	hashBytes := int64(nHash) * 16
	tableBytes := int64(nTable) * 16
	if int64(len(data)) != int64(tokCacheHeaderSize)+hashBytes+tableBytes {
		return fail()
	}
	hashOff := tokCacheHeaderSize
	tableOff := hashOff + int(hashBytes)
	suffixTable = unsafe.Slice((*suffixSlot)(unsafe.Pointer(&data[hashOff])), nHash)
	if nTable > 0 {
		table = unsafe.Slice((*tableRow)(unsafe.Pointer(&data[tableOff])), nTable)
	}
	return byteTokens, suffixTable, uint64(nHash - 1), table, data, true
}

func saveTokCache(path string, byteTokens [256]int32, suffixTable []suffixSlot, table []tableRow) {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return
	}
	hashBytes := len(suffixTable) * 16
	tableBytes := len(table) * 16
	buf := make([]byte, tokCacheHeaderSize+hashBytes+tableBytes)
	copy(buf[:8], tokCacheMagic[:])
	off := 8
	for i := range 256 {
		binary.LittleEndian.PutUint32(buf[off:off+4], uint32(byteTokens[i]))
		off += 4
	}
	binary.LittleEndian.PutUint32(buf[off:off+4], uint32(len(suffixTable)))
	off += 4
	binary.LittleEndian.PutUint32(buf[off:off+4], uint32(len(table)))
	if hashBytes > 0 {
		copy(buf[tokCacheHeaderSize:tokCacheHeaderSize+hashBytes], unsafe.Slice((*byte)(unsafe.Pointer(&suffixTable[0])), hashBytes))
	}
	if tableBytes > 0 {
		tOff := tokCacheHeaderSize + hashBytes
		copy(buf[tOff:tOff+tableBytes], unsafe.Slice((*byte)(unsafe.Pointer(&table[0])), tableBytes))
	}
	tmp := path + fmt.Sprintf(".%d.tmp", os.Getpid())
	if err := os.WriteFile(tmp, buf, 0o600); err != nil {
		_ = os.Remove(tmp)
		return
	}
	if err := os.Rename(tmp, path); err != nil {
		_ = os.Remove(tmp)
	}
}
