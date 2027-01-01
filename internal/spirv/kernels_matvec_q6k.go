package spirv

// MatVecQ6KPC is the push-constant layout for BuildMatVecQ6K (32 bytes).
type MatVecQ6KPC struct {
	AddrW uint64
	AddrX uint64
	AddrY uint64
	Rows  uint32
	Cols  uint32
}

func loadSignedI8AsF32(kb *KernelBuilder, wU8, off uint32) uint32 {
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	b := kb.LoadU8AsU32(wU8, off)
	isNeg := kb.UGe(b, c128)
	s := kb.Select(kb.TU32, isNeg, kb.ISub(b, c256), b)
	return kb.S32ToF32(s)
}

type q6kHalfArgs struct {
	wU8, xF32, blkOff, xBlk, lane, half uint32
}

func emitQ6KHalf(kb *KernelBuilder, a q6kHalfArgs, acc uint32) uint32 {
	c0F := kb.M.ConstantU32(kb.TU32, 0x0F)
	c32 := kb.M.ConstantU32(kb.TU32, 32)
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c96 := kb.M.ConstantU32(kb.TU32, 96)
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	c192 := kb.M.ConstantU32(kb.TU32, 192)
	cH64 := kb.M.ConstantU32(kb.TU32, a.half*64)
	cH32 := kb.M.ConstantU32(kb.TU32, a.half*32)
	cH8 := kb.M.ConstantU32(kb.TU32, a.half*8)
	cH128 := kb.M.ConstantU32(kb.TU32, a.half*128)

	is := kb.Shr(a.lane, kb.C4)
	ql0 := kb.LoadU8AsU32(a.wU8, kb.IAdd(a.blkOff, kb.IAdd(cH64, a.lane)))
	ql1 := kb.LoadU8AsU32(a.wU8, kb.IAdd(a.blkOff, kb.IAdd(kb.IAdd(cH64, c32), a.lane)))
	qhB := kb.LoadU8AsU32(a.wU8, kb.IAdd(a.blkOff, kb.IAdd(c128, kb.IAdd(cH32, a.lane))))

	scBase := kb.IAdd(a.blkOff, kb.IAdd(c192, kb.IAdd(cH8, is)))
	s0 := loadSignedI8AsF32(kb, a.wU8, scBase)
	s1 := loadSignedI8AsF32(kb, a.wU8, kb.IAdd(scBase, kb.C2))
	s2 := loadSignedI8AsF32(kb, a.wU8, kb.IAdd(scBase, kb.C4))
	s3 := loadSignedI8AsF32(kb, a.wU8, kb.IAdd(scBase, kb.C6))

	q0 := kb.S32ToF32(kb.ISub(kb.BitOr(kb.BitAnd(ql0, c0F), kb.Shl(kb.BitAnd(qhB, kb.C3), kb.C4)), c32))
	q1 := kb.S32ToF32(kb.ISub(kb.BitOr(kb.BitAnd(ql1, c0F), kb.Shl(kb.BitAnd(kb.Shr(qhB, kb.C2), kb.C3), kb.C4)), c32))
	q2 := kb.S32ToF32(kb.ISub(kb.BitOr(kb.Shr(ql0, kb.C4), kb.Shl(kb.BitAnd(kb.Shr(qhB, kb.C4), kb.C3), kb.C4)), c32))
	q3 := kb.S32ToF32(kb.ISub(kb.BitOr(kb.Shr(ql1, kb.C4), kb.Shl(kb.BitAnd(kb.Shr(qhB, kb.C6), kb.C3), kb.C4)), c32))

	xBase := kb.IAdd(a.xBlk, kb.IAdd(cH128, a.lane))
	acc = kb.FMA(kb.FMul(s0, q0), kb.LoadF32(a.xF32, xBase), acc)
	acc = kb.FMA(kb.FMul(s1, q1), kb.LoadF32(a.xF32, kb.IAdd(xBase, c32)), acc)
	acc = kb.FMA(kb.FMul(s2, q2), kb.LoadF32(a.xF32, kb.IAdd(xBase, c64)), acc)
	acc = kb.FMA(kb.FMul(s3, q3), kb.LoadF32(a.xF32, kb.IAdd(xBase, c96)), acc)
	return acc
}

// BuildMatVecQ6K computes y[row] = dot(W[row], x) for Q6_K weight matrix W [Rows, Cols].
// Uses 4 Wave32 subgroups per workgroup (1 wave per row).
// Dispatch: gx = (Rows+3)/4, gy = 1, gz = 1, local_size_x = 128.
func BuildMatVecQ6K() []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}
	offsets := []uint32{0, 8, 16, 24, 28}
	kb := NewKernelBuilder(128, types, offsets, true)
	kb.BeginMain(128)

	wU8 := kb.U64ToBuf(kb.PtrBufU8, kb.LoadPC(0, kb.TU64))
	xF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	yF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	rows := kb.LoadPC(3, kb.TU32)
	cols := kb.LoadPC(4, kb.TU32)

	wave := kb.Shr(kb.LocalIdx(), kb.C5)
	lane := kb.SubLane()
	row := kb.IAdd(kb.Shl(kb.WGIdX(), kb.C2), wave)

	kb.If(kb.ULt(row, rows), func() {
		c210 := kb.M.ConstantU32(kb.TU32, 210)
		c208 := kb.M.ConstantU32(kb.TU32, 208)
		c256 := kb.M.ConstantU32(kb.TU32, 256)
		nBlocks := kb.Shr(cols, kb.C8)
		rowOff := kb.IMul(row, kb.IMul(nBlocks, c210))
		acc := kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(acc, kb.CF0)

		kb.ForU32DontUnroll(kb.C0, nBlocks, kb.C1, func(b uint32) {
			blkOff := kb.IAdd(rowOff, kb.IMul(b, c210))
			xBlk := kb.IMul(b, c256)
			d := kb.UnpackFP16Low(kb.LoadUnalignedU16AsU32(wU8, kb.IAdd(blkOff, c208)))
			blkSum := emitQ6KHalf(kb, q6kHalfArgs{wU8: wU8, xF32: xF32, blkOff: blkOff, xBlk: xBlk, lane: lane, half: 0}, kb.CF0)
			blkSum = emitQ6KHalf(kb, q6kHalfArgs{wU8: wU8, xF32: xF32, blkOff: blkOff, xBlk: xBlk, lane: lane, half: 1}, blkSum)
			kb.StoreLocal(acc, kb.FMA(d, blkSum, kb.LoadLocal(kb.TF32, acc)))
		})
		sum := kb.SubgroupFAdd(kb.LoadLocal(kb.TF32, acc))
		kb.If(kb.IEq(lane, kb.C0), func() {
			kb.StoreF32(yF32, row, sum)
		})
	})
	return kb.EndMain()
}
