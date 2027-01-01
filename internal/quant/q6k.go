package quant

import (
	"encoding/binary"
	"fmt"
)

const (
	q6kBlockElems = 256
	q6kBlockBytes = 210
)

func dequantRowQ6K(src []byte, dst []float32) error {
	n := len(dst)
	if n%q6kBlockElems != 0 {
		return fmt.Errorf("Q6_K len %d not multiple of %d", n, q6kBlockElems)
	}
	nb := n / q6kBlockElems
	if len(src) < nb*q6kBlockBytes {
		return fmt.Errorf("Q6_K src too short: %d < %d", len(src), nb*q6kBlockBytes)
	}
	for b := range nb {
		blk := src[b*q6kBlockBytes : (b+1)*q6kBlockBytes]
		ql := blk[0:128]
		qh := blk[128:192]
		sc := blk[192:208]
		d := FP16ToF32(binary.LittleEndian.Uint16(blk[208:210]))
		y := dst[b*q6kBlockElems : (b+1)*q6kBlockElems]
		for half := range 2 {
			qlH := ql[half*64:]
			qhH := qh[half*32:]
			scH := sc[half*8:]
			yH := y[half*128:]
			for l := range 32 {
				is := l / 16
				q1 := int32((qlH[l]&0x0F)|(((qhH[l]>>0)&3)<<4)) - 32
				q2 := int32((qlH[l+32]&0x0F)|(((qhH[l]>>2)&3)<<4)) - 32
				q3 := int32((qlH[l]>>4)|(((qhH[l]>>4)&3)<<4)) - 32
				q4 := int32((qlH[l+32]>>4)|(((qhH[l]>>6)&3)<<4)) - 32
				yH[l+0] = d * float32(int8(scH[is+0])) * float32(q1)
				yH[l+32] = d * float32(int8(scH[is+2])) * float32(q2)
				yH[l+64] = d * float32(int8(scH[is+4])) * float32(q3)
				yH[l+96] = d * float32(int8(scH[is+6])) * float32(q4)
			}
		}
	}
	return nil
}

func dotRowQ6K(w []byte, x []float32) float32 {
	nb := len(x) / q6kBlockElems
	var acc float32
	for b := range nb {
		blk := w[b*q6kBlockBytes : (b+1)*q6kBlockBytes]
		ql := blk[0:128]
		qh := blk[128:192]
		sc := blk[192:208]
		d := FP16ToF32(binary.LittleEndian.Uint16(blk[208:210]))
		xb := x[b*q6kBlockElems : (b+1)*q6kBlockElems]
		var blkAcc float32
		for half := range 2 {
			qlH := ql[half*64:]
			qhH := qh[half*32:]
			scH := sc[half*8:]
			xH := xb[half*128:]
			for l := range 32 {
				is := l / 16
				q1 := int32((qlH[l]&0x0F)|(((qhH[l]>>0)&3)<<4)) - 32
				q2 := int32((qlH[l+32]&0x0F)|(((qhH[l]>>2)&3)<<4)) - 32
				q3 := int32((qlH[l]>>4)|(((qhH[l]>>4)&3)<<4)) - 32
				q4 := int32((qlH[l+32]>>4)|(((qhH[l]>>6)&3)<<4)) - 32
				blkAcc += float32(int8(scH[is+0])) * float32(q1) * xH[l+0]
				blkAcc += float32(int8(scH[is+2])) * float32(q2) * xH[l+32]
				blkAcc += float32(int8(scH[is+4])) * float32(q3) * xH[l+64]
				blkAcc += float32(int8(scH[is+6])) * float32(q4) * xH[l+96]
			}
		}
		acc += d * blkAcc
	}
	return acc
}
