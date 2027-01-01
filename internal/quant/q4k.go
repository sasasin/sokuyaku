package quant

import (
	"encoding/binary"
	"fmt"
)

const (
	q4kBlockElems = 256
	q4kBlockBytes = 144
)

func getScaleMinK4(j int, scales []byte) (sc, m uint8) {
	if j < 4 {
		return scales[j] & 63, scales[j+4] & 63
	}
	sc = (scales[j+4] & 0x0F) | ((scales[j-4] >> 6) << 4)
	m = (scales[j+4] >> 4) | ((scales[j] >> 6) << 4)
	return sc, m
}

func dequantRowQ4K(src []byte, dst []float32) error {
	n := len(dst)
	if n%q4kBlockElems != 0 {
		return fmt.Errorf("Q4_K len %d not multiple of %d", n, q4kBlockElems)
	}
	nb := n / q4kBlockElems
	if len(src) < nb*q4kBlockBytes {
		return fmt.Errorf("Q4_K src too short: %d < %d", len(src), nb*q4kBlockBytes)
	}
	for b := range nb {
		blk := src[b*q4kBlockBytes : (b+1)*q4kBlockBytes]
		d := FP16ToF32(binary.LittleEndian.Uint16(blk[0:2]))
		dmin := FP16ToF32(binary.LittleEndian.Uint16(blk[2:4]))
		scales := blk[4:16]
		qs := blk[16:144]
		out := dst[b*q4kBlockElems : (b+1)*q4kBlockElems]
		for g := range 4 {
			sc0, m0 := getScaleMinK4(g*2, scales)
			sc1, m1 := getScaleMinK4(g*2+1, scales)
			d1, min1 := d*float32(sc0), dmin*float32(m0)
			d2, min2 := d*float32(sc1), dmin*float32(m1)
			q := qs[g*32 : g*32+32]
			y := out[g*64 : g*64+64]
			for l := range 32 {
				y[l] = d1*float32(q[l]&0x0F) - min1
				y[l+32] = d2*float32(q[l]>>4) - min2
			}
		}
	}
	return nil
}

func dotRowQ4K(w []byte, x []float32) float32 {
	nb := len(x) / q4kBlockElems
	var acc float32
	for b := range nb {
		blk := w[b*q4kBlockBytes : (b+1)*q4kBlockBytes]
		d := FP16ToF32(binary.LittleEndian.Uint16(blk[0:2]))
		dmin := FP16ToF32(binary.LittleEndian.Uint16(blk[2:4]))
		scales := blk[4:16]
		qs := blk[16:144]
		xb := x[b*q4kBlockElems : (b+1)*q4kBlockElems]
		for g := range 4 {
			sc0, m0 := getScaleMinK4(g*2, scales)
			sc1, m1 := getScaleMinK4(g*2+1, scales)
			d1, min1 := d*float32(sc0), dmin*float32(m0)
			d2, min2 := d*float32(sc1), dmin*float32(m1)
			q := qs[g*32 : g*32+32]
			xg := xb[g*64 : g*64+64]
			var s0, s1, sx0, sx1 float32
			for l := range 32 {
				x0 := xg[l]
				x1 := xg[l+32]
				s0 += float32(q[l]&0x0F) * x0
				s1 += float32(q[l]>>4) * x1
				sx0 += x0
				sx1 += x1
			}
			acc += d1*s0 - min1*sx0 + d2*s1 - min2*sx1
		}
	}
	return acc
}
