package tokenizer

import (
	"encoding/binary"
	"fmt"
	"hash/fnv"
	"math"
	"os"
	"path/filepath"
)

var tokCacheMagic = [8]byte{'S', 'O', 'K', 'U', 'T', 'O', 'K', '1'}

func tokCacheKey(tokens []string, scores []float32, tokenTypes []int32) string {
	h := fnv.New64a()
	var buf [8]byte
	binary.LittleEndian.PutUint64(buf[:], uint64(len(tokens)))
	_, _ = h.Write(buf[:])
	for _, t := range tokens {
		binary.LittleEndian.PutUint32(buf[:4], uint32(len(t)))
		_, _ = h.Write(buf[:4])
		_, _ = h.Write([]byte(t))
	}
	for _, s := range scores {
		binary.LittleEndian.PutUint32(buf[:4], math.Float32bits(s))
		_, _ = h.Write(buf[:4])
	}
	binary.LittleEndian.PutUint32(buf[:4], uint32(len(tokenTypes)))
	_, _ = h.Write(buf[:4])
	for _, tt := range tokenTypes {
		binary.LittleEndian.PutUint32(buf[:4], uint32(tt))
		_, _ = h.Write(buf[:4])
	}
	return fmt.Sprintf("v1_%016x.bin", h.Sum64())
}

func tokCachePath(key string) (string, bool) {
	dir, err := os.UserCacheDir()
	if err != nil || dir == "" {
		return "", false
	}
	return filepath.Join(dir, "sokuyaku", "tokcache", key), true
}

func loadTokCache(path string) (byteTokens [256]int32, toSuffixID map[int64]int32, table []tableRow, ok bool) {
	data, err := os.ReadFile(path)
	if err != nil || len(data) < 8+256*4+8 {
		return byteTokens, nil, nil, false
	}
	if [8]byte(data[:8]) != tokCacheMagic {
		return byteTokens, nil, nil, false
	}
	off := 8
	for i := range 256 {
		byteTokens[i] = int32(binary.LittleEndian.Uint32(data[off : off+4]))
		off += 4
	}
	nMap := int(binary.LittleEndian.Uint32(data[off : off+4]))
	off += 4
	nTable := int(binary.LittleEndian.Uint32(data[off : off+4]))
	off += 4
	need := off + nMap*12 + nTable*16
	if nMap < 0 || nTable < 0 || len(data) != need {
		return byteTokens, nil, nil, false
	}
	toSuffixID = make(map[int64]int32, nMap)
	for range nMap {
		k := int64(binary.LittleEndian.Uint64(data[off : off+8]))
		v := int32(binary.LittleEndian.Uint32(data[off+8 : off+12]))
		toSuffixID[k] = v
		off += 12
	}
	table = make([]tableRow, nTable)
	for i := range nTable {
		table[i] = tableRow{
			pieceLen: int32(binary.LittleEndian.Uint32(data[off : off+4])),
			tokenID:  int32(binary.LittleEndian.Uint32(data[off+4 : off+8])),
			score:    int32(binary.LittleEndian.Uint32(data[off+8 : off+12])),
			pieceID:  int32(binary.LittleEndian.Uint32(data[off+12 : off+16])),
		}
		off += 16
	}
	return byteTokens, toSuffixID, table, true
}

func saveTokCache(path string, byteTokens [256]int32, toSuffixID map[int64]int32, table []tableRow) {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return
	}
	size := 8 + 256*4 + 8 + len(toSuffixID)*12 + len(table)*16
	buf := make([]byte, size)
	copy(buf[:8], tokCacheMagic[:])
	off := 8
	for i := range 256 {
		binary.LittleEndian.PutUint32(buf[off:off+4], uint32(byteTokens[i]))
		off += 4
	}
	binary.LittleEndian.PutUint32(buf[off:off+4], uint32(len(toSuffixID)))
	off += 4
	binary.LittleEndian.PutUint32(buf[off:off+4], uint32(len(table)))
	off += 4
	for k, v := range toSuffixID {
		binary.LittleEndian.PutUint64(buf[off:off+8], uint64(k))
		binary.LittleEndian.PutUint32(buf[off+8:off+12], uint32(v))
		off += 12
	}
	for _, row := range table {
		binary.LittleEndian.PutUint32(buf[off:off+4], uint32(row.pieceLen))
		binary.LittleEndian.PutUint32(buf[off+4:off+8], uint32(row.tokenID))
		binary.LittleEndian.PutUint32(buf[off+8:off+12], uint32(row.score))
		binary.LittleEndian.PutUint32(buf[off+12:off+16], uint32(row.pieceID))
		off += 16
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
