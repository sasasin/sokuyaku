package spirv

// MatVecQ6KPC is the push-constant layout for BuildMatVecQ6K (32 bytes).
type MatVecQ6KPC struct {
	AddrW uint64
	AddrX uint64
	AddrY uint64
	Rows  uint32
	Cols  uint32
}

func loadSignedI8FromU16(kb *KernelBuilder, u16Val, shift uint32) uint32 {
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	cFF := kb.M.ConstantU32(kb.TU32, 0xFF)
	b := kb.BitAnd(kb.Shr(u16Val, shift), cFF)
	return kb.S32ToF32(kb.Select(kb.TU32, kb.UGe(b, c128), kb.ISub(b, c256), b))
}

func emitQ6KSubLane(kb *KernelBuilder, wU16, xF32, blkU16, xBlk, lane uint32) uint32 {
	c0F := kb.M.ConstantU32(kb.TU32, 0x0F)
	c15 := kb.M.ConstantU32(kb.TU32, 15)
	c32 := kb.M.ConstantU32(kb.TU32, 32)
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c96 := kb.M.ConstantU32(kb.TU32, 96)
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	c104 := kb.M.ConstantU32(kb.TU32, 104)

	half := kb.Shr(lane, kb.C4) // 0 or 1
	q := kb.BitAnd(lane, c15)   // 0..15 (2 bytes per lane)
	is := kb.Shr(q, kb.C3)      // 0 or 1

	d := kb.UnpackFP16Low(kb.LoadU16AsU32(wU16, kb.IAdd(blkU16, c104)))
	ql0 := kb.LoadU16AsU32(wU16, kb.IAdd(blkU16, kb.IAdd(kb.Shl(half, kb.C5), q)))
	ql1 := kb.LoadU16AsU32(wU16, kb.IAdd(blkU16, kb.IAdd(kb.IAdd(kb.Shl(half, kb.C5), kb.C16), q)))
	qh := kb.LoadU16AsU32(wU16, kb.IAdd(blkU16, kb.IAdd(c64, kb.IAdd(kb.Shl(half, kb.C4), q))))

	scBase := kb.IAdd(blkU16, kb.IAdd(c96, kb.Shl(half, kb.C2)))
	sc01 := kb.LoadU16AsU32(wU16, scBase)
	sc23 := kb.LoadU16AsU32(wU16, kb.IAdd(scBase, kb.C1))
	sc45 := kb.LoadU16AsU32(wU16, kb.IAdd(scBase, kb.C2))
	sc67 := kb.LoadU16AsU32(wU16, kb.IAdd(scBase, kb.C3))
	scShift := kb.Shl(is, kb.C3)
	s0 := loadSignedI8FromU16(kb, sc01, scShift)
	s1 := loadSignedI8FromU16(kb, sc23, scShift)
	s2 := loadSignedI8FromU16(kb, sc45, scShift)
	s3 := loadSignedI8FromU16(kb, sc67, scShift)

	xBase := kb.IAdd(xBlk, kb.IAdd(kb.IMul(half, c128), kb.Shl(q, kb.C1)))
	blkSum := kb.CF0
	for k := range uint32(2) {
		bSh := kb.M.ConstantU32(kb.TU32, k*8)
		ql0b := kb.Shr(ql0, bSh)
		ql1b := kb.Shr(ql1, bSh)
		qhb := kb.Shr(qh, bSh)
		q0 := kb.S32ToF32(kb.ISub(kb.BitOr(kb.BitAnd(ql0b, c0F), kb.Shl(kb.BitAnd(qhb, kb.C3), kb.C4)), c32))
		q1 := kb.S32ToF32(kb.ISub(kb.BitOr(kb.BitAnd(ql1b, c0F), kb.Shl(kb.BitAnd(kb.Shr(qhb, kb.C2), kb.C3), kb.C4)), c32))
		q2 := kb.S32ToF32(kb.ISub(kb.BitOr(kb.BitAnd(kb.Shr(ql0b, kb.C4), c0F), kb.Shl(kb.BitAnd(kb.Shr(qhb, kb.C4), kb.C3), kb.C4)), c32))
		q3 := kb.S32ToF32(kb.ISub(kb.BitOr(kb.BitAnd(kb.Shr(ql1b, kb.C4), c0F), kb.Shl(kb.BitAnd(kb.Shr(qhb, kb.C6), kb.C3), kb.C4)), c32))
		xk := kb.IAdd(xBase, kb.M.ConstantU32(kb.TU32, k))
		blkSum = kb.FMA(kb.FMul(s0, q0), kb.LoadF32(xF32, xk), blkSum)
		blkSum = kb.FMA(kb.FMul(s1, q1), kb.LoadF32(xF32, kb.IAdd(xk, c32)), blkSum)
		blkSum = kb.FMA(kb.FMul(s2, q2), kb.LoadF32(xF32, kb.IAdd(xk, c64)), blkSum)
		blkSum = kb.FMA(kb.FMul(s3, q3), kb.LoadF32(xF32, kb.IAdd(xk, c96)), blkSum)
	}
	return kb.FMul(d, blkSum)
}

// BuildMatVecQ6K computes y[row] = dot(W[row], x) for Q6_K weight matrix W [Rows, Cols].
// Uses aligned u16 loads covering both 128-element halves simultaneously per Wave32.
// Uses 4 Wave32 subgroups per workgroup (1 wave per row).
// Dispatch: gx = (Rows+3)/4, gy = 1, gz = 1, local_size_x = 128.
func BuildMatVecQ6K() []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}
	offsets := []uint32{0, 8, 16, 24, 28}
	kb := NewKernelBuilder(128, types, offsets, true)
	kb.BeginMain(128)

	wU16 := kb.U64ToBuf(kb.PtrBufU16, kb.LoadPC(0, kb.TU64))
	xF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	yF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	rows := kb.LoadPC(3, kb.TU32)
	cols := kb.LoadPC(4, kb.TU32)

	wave := kb.Shr(kb.LocalIdx(), kb.C5)
	lane := kb.SubLane()
	row := kb.IAdd(kb.Shl(kb.WGIdX(), kb.C2), wave)

	kb.If(kb.ULt(row, rows), func() {
		c105 := kb.M.ConstantU32(kb.TU32, 105) // 210 bytes / 2
		c256 := kb.M.ConstantU32(kb.TU32, 256)
		nBlocks := kb.Shr(cols, kb.C8)
		rowU16 := kb.IMul(row, kb.IMul(nBlocks, c105))
		acc := kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(acc, kb.CF0)

		kb.ForU32DontUnroll(kb.C0, nBlocks, kb.C1, func(b uint32) {
			blkU16 := kb.IAdd(rowU16, kb.IMul(b, c105))
			xBlk := kb.IMul(b, c256)
			kb.StoreLocal(acc, kb.FAdd(kb.LoadLocal(kb.TF32, acc), emitQ6KSubLane(kb, wU16, xF32, blkU16, xBlk, lane)))
		})
		sum := kb.SubgroupFAdd(kb.LoadLocal(kb.TF32, acc))
		kb.If(kb.IEq(lane, kb.C0), func() {
			kb.StoreF32(yF32, row, sum)
		})
	})
	return kb.EndMain()
}
