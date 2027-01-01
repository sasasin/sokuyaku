package spirv

// EmbedQ4KPC is the push-constant layout for BuildEmbedLookupQ4K (32 bytes).
type EmbedQ4KPC struct {
	AddrW    uint64
	AddrOut  uint64
	AddrMeta uint64
	Cols     uint32
	Pad0     uint32
}

// decodeQ4KScaleMin decodes (sc, m) as float32 for sub-block j (0..7) inside a Q4_K block.
func decodeQ4KScaleMin(kb *KernelBuilder, wU8, scalesOff, j uint32) (scF, mF uint32) {
	c4 := kb.M.ConstantU32(kb.TU32, 4)
	c6 := kb.M.ConstantU32(kb.TU32, 6)
	c0F := kb.M.ConstantU32(kb.TU32, 0x0F)
	c3F := kb.M.ConstantU32(kb.TU32, 0x3F)

	isLow := kb.ULt(j, c4)
	jLo := kb.UMin(j, kb.C3)
	jHi := kb.Select(kb.TU32, isLow, kb.C0, kb.ISub(j, c4))

	sJ := kb.LoadU8AsU32(wU8, kb.IAdd(scalesOff, j))
	sJ4 := kb.LoadU8AsU32(wU8, kb.IAdd(scalesOff, kb.IAdd(jLo, c4)))
	sJp4 := kb.LoadU8AsU32(wU8, kb.IAdd(scalesOff, kb.IAdd(jHi, kb.C8)))
	sJm4 := kb.LoadU8AsU32(wU8, kb.IAdd(scalesOff, jHi))

	scLow := kb.BitAnd(sJ, c3F)
	mLow := kb.BitAnd(sJ4, c3F)
	scHigh := kb.BitOr(kb.BitAnd(sJp4, c0F), kb.Shl(kb.Shr(sJm4, c6), c4))
	mHigh := kb.BitOr(kb.Shr(sJp4, c4), kb.Shl(kb.Shr(sJ, c6), c4))

	sc := kb.Select(kb.TU32, isLow, scLow, scHigh)
	m := kb.Select(kb.TU32, isLow, mLow, mHigh)
	return kb.U32ToF32(sc), kb.U32ToF32(m)
}

// BuildEmbedLookupQ4K dequantizes one Q4_K row indexed by meta[0] into FP32 output.
// Dispatch: gx = Cols/256, gy = 1, gz = 1, local_size_x = 128.
func BuildEmbedLookupQ4K() []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}
	offsets := []uint32{0, 8, 16, 24, 28}
	kb := NewKernelBuilder(128, types, offsets, false)
	kb.BeginMain(128)

	wU8 := kb.U64ToBuf(kb.PtrBufU8, kb.LoadPC(0, kb.TU64))
	outF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	meta := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(2, kb.TU64))
	cols := kb.LoadPC(3, kb.TU32)
	row := kb.LoadU32(meta, kb.C0)

	c144 := kb.M.ConstantU32(kb.TU32, 144)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c0F := kb.M.ConstantU32(kb.TU32, 0x0F)
	c31 := kb.M.ConstantU32(kb.TU32, 31)

	blk := kb.WGIdX()
	tid := kb.LocalIdx()
	nBlocks := kb.Shr(cols, kb.C8)
	rowOff := kb.IMul(row, kb.IMul(nBlocks, c144))
	blkOff := kb.IAdd(rowOff, kb.IMul(blk, c144))

	d := kb.UnpackFP16Low(kb.LoadUnalignedU16AsU32(wU8, blkOff))
	dmin := kb.UnpackFP16Low(kb.LoadUnalignedU16AsU32(wU8, kb.IAdd(blkOff, kb.C2)))
	scalesOff := kb.IAdd(blkOff, kb.C4)

	g := kb.Shr(tid, kb.C5)
	l := kb.BitAnd(tid, c31)
	j0 := kb.Shl(g, kb.C1)
	j1 := kb.IAdd(j0, kb.C1)

	sc0, m0 := decodeQ4KScaleMin(kb, wU8, scalesOff, j0)
	sc1, m1 := decodeQ4KScaleMin(kb, wU8, scalesOff, j1)
	d0, min0 := kb.FMul(d, sc0), kb.FMul(dmin, m0)
	d1, min1 := kb.FMul(d, sc1), kb.FMul(dmin, m1)

	qb := kb.LoadU8AsU32(wU8, kb.IAdd(blkOff, kb.IAdd(kb.C16, kb.IAdd(kb.IMul(g, kb.C32), l))))
	qLo := kb.U32ToF32(kb.BitAnd(qb, c0F))
	qHi := kb.U32ToF32(kb.Shr(qb, kb.C4))

	outBase := kb.IAdd(kb.IMul(blk, c256), kb.IAdd(kb.IMul(g, c64), l))
	kb.StoreF32(outF32, outBase, kb.FSub(kb.FMul(d0, qLo), min0))
	kb.StoreF32(outF32, kb.IAdd(outBase, kb.C32), kb.FSub(kb.FMul(d1, qHi), min1))
	return kb.EndMain()
}
