package quant

import (
	"encoding/binary"
	"fmt"
	"math"
	"runtime"
	"sync"

	"github.com/sasasin/sokuyaku/internal/gguf"
)

// FP16ToF32 converts IEEE-754 binary16 bits to float32 (exact for all normals, subnormals, zero, Inf, NaN).
func FP16ToF32(h uint16) float32 {
	sign := uint32(h>>15) << 31
	exp := uint32((h >> 10) & 0x1F)
	mant := uint32(h & 0x03FF)
	switch exp {
	case 0:
		if mant == 0 {
			return math.Float32frombits(sign)
		}
		exp32 := uint32(127 - 14)
		for (mant & 0x0400) == 0 {
			mant <<= 1
			exp32--
		}
		mant &= 0x03FF
		return math.Float32frombits(sign | (exp32 << 23) | (mant << 13))
	case 31:
		if mant == 0 {
			return math.Float32frombits(sign | 0x7F800000)
		}
		return math.Float32frombits(sign | 0x7FC00000 | (mant << 13))
	default:
		return math.Float32frombits(sign | ((exp + (127 - 15)) << 23) | (mant << 13))
	}
}

func dequantRowF32(src []byte, dst []float32) error {
	n := len(dst)
	if len(src) < n*4 {
		return fmt.Errorf("F32 src too short: %d < %d", len(src), n*4)
	}
	for i := range n {
		dst[i] = math.Float32frombits(binary.LittleEndian.Uint32(src[i*4:]))
	}
	return nil
}

func dotRowF32(w []byte, x []float32) float32 {
	var sum float32
	for i, xv := range x {
		sum += math.Float32frombits(binary.LittleEndian.Uint32(w[i*4:])) * xv
	}
	return sum
}

// DequantizeRow decodes one contiguous row of len(dst) elements of type typ from src.
func DequantizeRow(typ gguf.TensorType, src []byte, dst []float32) error {
	switch typ {
	case gguf.TypeF32:
		return dequantRowF32(src, dst)
	case gguf.TypeQ4_K:
		return dequantRowQ4K(src, dst)
	case gguf.TypeQ6_K:
		return dequantRowQ6K(src, dst)
	default:
		return fmt.Errorf("unsupported tensor type %s", typ)
	}
}

// DotF32 computes the inner product of one quantized weight row w and FP32 vector x.
func DotF32(typ gguf.TensorType, w []byte, x []float32) float32 {
	switch typ {
	case gguf.TypeF32:
		return dotRowF32(w, x)
	case gguf.TypeQ4_K:
		return dotRowQ4K(w, x)
	case gguf.TypeQ6_K:
		return dotRowQ6K(w, x)
	default:
		panic(fmt.Sprintf("unsupported tensor type %s", typ))
	}
}

// MatVecF32 computes y[r] = dot(W[r], x) for r in [0, rows) using parallel CPU workers.
func MatVecF32(typ gguf.TensorType, wBytes []byte, rows, cols int, x, y []float32) {
	qk, bb, ok := typ.BlockSpec()
	if !ok {
		panic(fmt.Sprintf("unsupported tensor type %s", typ))
	}
	rowBytes := (cols / int(qk)) * int(bb)
	workers := min(runtime.GOMAXPROCS(0), max(1, rows/32))
	if workers <= 1 || rows < 64 {
		for r := range rows {
			off := r * rowBytes
			y[r] = DotF32(typ, wBytes[off:off+rowBytes], x)
		}
		return
	}
	var wg sync.WaitGroup
	chunk := (rows + workers - 1) / workers
	for w := range workers {
		start := w * chunk
		end := min(start+chunk, rows)
		if start >= end {
			break
		}
		wg.Add(1)
		go func(s, e int) {
			defer wg.Done()
			for r := s; r < e; r++ {
				off := r * rowBytes
				y[r] = DotF32(typ, wBytes[off:off+rowBytes], x)
			}
		}(start, end)
	}
	wg.Wait()
}
