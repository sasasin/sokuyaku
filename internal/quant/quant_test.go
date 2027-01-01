package quant

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/sasasin/sokuyaku/internal/gguf"
)

func TestFP16ToF32(t *testing.T) {
	cases := []struct {
		h    uint16
		want float32
	}{
		{0x0000, 0.0},
		{0x3C00, 1.0},
		{0xBC00, -1.0},
		{0x4000, 2.0},
		{0x3800, 0.5},
		{0x0001, float32(math.Ldexp(1, -24))},
	}
	for _, tc := range cases {
		got := FP16ToF32(tc.h)
		if got != tc.want {
			t.Errorf("FP16ToF32(0x%04x) = %g, want %g", tc.h, got, tc.want)
		}
	}
	if !math.IsInf(float64(FP16ToF32(0x7C00)), 1) {
		t.Error("expected +Inf")
	}
	if !math.IsNaN(float64(FP16ToF32(0x7E00))) {
		t.Error("expected NaN")
	}
}

func TestQ4KAndQ6KDequantAndDot(t *testing.T) {
	x := make([]float32, 256)
	for i := range x {
		x[i] = float32((i%17)-8) * 0.125
	}

	// Synthetic Q4_K block
	q4 := make([]byte, q4kBlockBytes)
	binary.LittleEndian.PutUint16(q4[0:2], 0x3800) // d = 0.5
	binary.LittleEndian.PutUint16(q4[2:4], 0x3400) // dmin = 0.25
	for i := range 12 {
		q4[4+i] = byte((i + 1) | ((i + 2) << 6))
	}
	for i := range 128 {
		q4[16+i] = byte((i % 16) | (((i + 5) % 16) << 4))
	}
	deq4 := make([]float32, 256)
	if err := DequantizeRow(gguf.TypeQ4_K, q4, deq4); err != nil {
		t.Fatalf("Q4_K dequant: %v", err)
	}
	var ref4 float32
	for i := range 256 {
		ref4 += deq4[i] * x[i]
	}
	got4 := DotF32(gguf.TypeQ4_K, q4, x)
	if math.Abs(float64(got4-ref4)) > 1e-3 {
		t.Fatalf("Q4_K dot mismatch: got %v want %v", got4, ref4)
	}

	// Synthetic Q6_K block
	q6 := make([]byte, q6kBlockBytes)
	for i := range 128 {
		q6[i] = byte((i * 7) & 0xFF)
	}
	for i := range 64 {
		q6[128+i] = byte((i * 13) & 0xFF)
	}
	for i := range 16 {
		q6[192+i] = byte(int8(i - 7))
	}
	binary.LittleEndian.PutUint16(q6[208:210], 0x3800) // d = 0.5
	deq6 := make([]float32, 256)
	if err := DequantizeRow(gguf.TypeQ6_K, q6, deq6); err != nil {
		t.Fatalf("Q6_K dequant: %v", err)
	}
	var ref6 float32
	for i := range 256 {
		ref6 += deq6[i] * x[i]
	}
	got6 := DotF32(gguf.TypeQ6_K, q6, x)
	if math.Abs(float64(got6-ref6)) > 1e-3 {
		t.Fatalf("Q6_K dot mismatch: got %v want %v", got6, ref6)
	}

	// Parallel MatVecF32
	y := make([]float32, 2)
	w2 := append(append([]byte(nil), q4...), q4...)
	MatVecF32(gguf.TypeQ4_K, w2, 2, 256, x, y)
	if math.Abs(float64(y[0]-got4)) > 1e-5 || math.Abs(float64(y[1]-got4)) > 1e-5 {
		t.Fatalf("MatVecF32 mismatch: got %v want %v", y, got4)
	}
}
