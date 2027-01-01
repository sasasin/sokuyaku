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

type q6kXRegs struct {
	x [2][4]uint32
}

func emitQ6KSubLaneWithX(kb *KernelBuilder, wU16, blkU16, lane uint32, xr q6kXRegs) uint32 {
	c0F := kb.M.ConstantU32(kb.TU32, 0x0F)
	c15 := kb.M.ConstantU32(kb.TU32, 15)
	c32 := kb.M.ConstantU32(kb.TU32, 32)
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c96 := kb.M.ConstantU32(kb.TU32, 96)
	c104 := kb.M.ConstantU32(kb.TU32, 104)

	half := kb.Shr(lane, kb.C4)
	q := kb.BitAnd(lane, c15)
	is := kb.Shr(q, kb.C3)

	d := kb.UnpackFP16Low(kb.LoadU16AsU32(wU16, kb.IAdd(blkU16, c104)))
	ql0 := kb.LoadU16AsU32(wU16, kb.IAdd(blkU16, kb.IAdd(kb.Shl(half, kb.C5), q)))
	ql1 := kb.LoadU16AsU32(wU16, kb.IAdd(blkU16, kb.IAdd(kb.IAdd(kb.Shl(half, kb.C5), kb.C16), q)))
	qh := kb.LoadU16AsU32(wU16, kb.IAdd(blkU16, kb.IAdd(c64, kb.IAdd(kb.Shl(half, kb.C4), q))))

	scBase := kb.IAdd(blkU16, kb.IAdd(c96, kb.Shl(half, kb.C2)))
	scShift := kb.Shl(is, kb.C3)
	s0 := loadSignedI8FromU16(kb, kb.LoadU16AsU32(wU16, scBase), scShift)
	s1 := loadSignedI8FromU16(kb, kb.LoadU16AsU32(wU16, kb.IAdd(scBase, kb.C1)), scShift)
	s2 := loadSignedI8FromU16(kb, kb.LoadU16AsU32(wU16, kb.IAdd(scBase, kb.C2)), scShift)
	s3 := loadSignedI8FromU16(kb, kb.LoadU16AsU32(wU16, kb.IAdd(scBase, kb.C3)), scShift)

	blkSum := kb.CF0
	for k := range uint32(2) {
		bSh := kb.M.ConstantU32(kb.TU32, k*8)
		ql0b, ql1b, qhb := kb.Shr(ql0, bSh), kb.Shr(ql1, bSh), kb.Shr(qh, bSh)
		q0 := kb.S32ToF32(kb.ISub(kb.BitOr(kb.BitAnd(ql0b, c0F), kb.Shl(kb.BitAnd(qhb, kb.C3), kb.C4)), c32))
		q1 := kb.S32ToF32(kb.ISub(kb.BitOr(kb.BitAnd(ql1b, c0F), kb.Shl(kb.BitAnd(kb.Shr(qhb, kb.C2), kb.C3), kb.C4)), c32))
		q2 := kb.S32ToF32(kb.ISub(kb.BitOr(kb.BitAnd(kb.Shr(ql0b, kb.C4), c0F), kb.Shl(kb.BitAnd(kb.Shr(qhb, kb.C4), kb.C3), kb.C4)), c32))
		q3 := kb.S32ToF32(kb.ISub(kb.BitOr(kb.BitAnd(kb.Shr(ql1b, kb.C4), c0F), kb.Shl(kb.BitAnd(kb.Shr(qhb, kb.C6), kb.C3), kb.C4)), c32))
		blkSum = kb.FMA(kb.FMul(s0, q0), xr.x[k][0], blkSum)
		blkSum = kb.FMA(kb.FMul(s1, q1), xr.x[k][1], blkSum)
		blkSum = kb.FMA(kb.FMul(s2, q2), xr.x[k][2], blkSum)
		blkSum = kb.FMA(kb.FMul(s3, q3), xr.x[k][3], blkSum)
	}
	return kb.FMul(d, blkSum)
}

// BuildMatVecQ6K computes y[row] = dot(W[row], x) for Q6_K weight matrix W [Rows, Cols].
// Uses 2 rows per Wave32 (8 rows/WG), aligned u16 loads covering both halves, and shared x loads.
// Dispatch: gx = (Rows+7)/8, gy = 1, gz = 1, local_size_x = 128.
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
	row0 := kb.IAdd(kb.Shl(kb.WGIdX(), kb.C3), kb.Shl(wave, kb.C1))

	kb.If(kb.ULt(row0, rows), func() {
		c15 := kb.M.ConstantU32(kb.TU32, 15)
		c32 := kb.M.ConstantU32(kb.TU32, 32)
		c64 := kb.M.ConstantU32(kb.TU32, 64)
		c96 := kb.M.ConstantU32(kb.TU32, 96)
		c105 := kb.M.ConstantU32(kb.TU32, 105)
		c128 := kb.M.ConstantU32(kb.TU32, 128)
		c256 := kb.M.ConstantU32(kb.TU32, 256)

		half := kb.Shr(lane, kb.C4)
		q := kb.BitAnd(lane, c15)
		xLaneOff := kb.IAdd(kb.IMul(half, c128), kb.Shl(q, kb.C1))

		nBlocks := kb.Shr(cols, kb.C8)
		rowStride := kb.IMul(nBlocks, c105)
		row1 := kb.IAdd(row0, kb.C1)
		hasRow1 := kb.ULt(row1, rows)
		r0U16 := kb.IMul(row0, rowStride)
		r1U16 := kb.IMul(kb.Select(kb.TU32, hasRow1, row1, row0), rowStride)

		acc0 := kb.DeclareLocal(kb.TF32)
		acc1 := kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(acc0, kb.CF0)
		kb.StoreLocal(acc1, kb.CF0)

		kb.ForU32DontUnroll(kb.C0, nBlocks, kb.C1, func(b uint32) {
			bOff := kb.IMul(b, c105)
			xBase := kb.IAdd(kb.IMul(b, c256), xLaneOff)
			var xr q6kXRegs
			for k := range uint32(2) {
				xk := kb.IAdd(xBase, kb.M.ConstantU32(kb.TU32, k))
				xr.x[k][0] = kb.LoadF32(xF32, xk)
				xr.x[k][1] = kb.LoadF32(xF32, kb.IAdd(xk, c32))
				xr.x[k][2] = kb.LoadF32(xF32, kb.IAdd(xk, c64))
				xr.x[k][3] = kb.LoadF32(xF32, kb.IAdd(xk, c96))
			}
			kb.StoreLocal(acc0, kb.FAdd(kb.LoadLocal(kb.TF32, acc0), emitQ6KSubLaneWithX(kb, wU16, kb.IAdd(r0U16, bOff), lane, xr)))
			kb.StoreLocal(acc1, kb.FAdd(kb.LoadLocal(kb.TF32, acc1), emitQ6KSubLaneWithX(kb, wU16, kb.IAdd(r1U16, bOff), lane, xr)))
		})
		sum0 := kb.SubgroupFAdd(kb.LoadLocal(kb.TF32, acc0))
		sum1 := kb.SubgroupFAdd(kb.LoadLocal(kb.TF32, acc1))
		kb.If(kb.IEq(lane, kb.C0), func() {
			kb.StoreF32(yF32, row0, sum0)
			kb.If(hasRow1, func() {
				kb.StoreF32(yF32, row1, sum1)
			})
		})
	})
	return kb.EndMain()
}
