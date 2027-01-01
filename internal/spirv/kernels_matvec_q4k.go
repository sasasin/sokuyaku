package spirv

// MatVecQ4KPC is the push-constant layout for BuildMatVecQ4K (32 bytes).
type MatVecQ4KPC struct {
	AddrW uint64
	AddrX uint64
	AddrY uint64
	Rows  uint32
	Cols  uint32
}

// BuildMatVecQ4K computes y[row] = dot(W[row], x) for Q4_K weight matrix W [Rows, Cols].
// Uses aligned u32 loads (1 coalesced 128B qs read per wave) and vec4 x loads.
// Uses 4 Wave32 subgroups per workgroup (1 wave per row).
// Dispatch: gx = (Rows+3)/4, gy = 1, gz = 1, local_size_x = 128.
func BuildMatVecQ4K() []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}
	offsets := []uint32{0, 8, 16, 24, 28}
	kb := NewKernelBuilder(128, types, offsets, true)
	kb.BeginMain(128)

	wU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(0, kb.TU64))
	xV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(1, kb.TU64))
	yF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	rows := kb.LoadPC(3, kb.TU32)
	cols := kb.LoadPC(4, kb.TU32)

	wave := kb.Shr(kb.LocalIdx(), kb.C5)
	lane := kb.SubLane()
	row := kb.IAdd(kb.Shl(kb.WGIdX(), kb.C2), wave)

	kb.If(kb.ULt(row, rows), func() {
		emitMatVecQ4KRowFast(kb, matVecQ4KArgs{wU8: wU32, xF32: xV4, yF32: yF32, row: row, cols: cols, lane: lane})
	})
	return kb.EndMain()
}

type matVecQ4KArgs struct {
	wU8, xF32, yF32, row, cols, lane uint32
}

func decodeQ4KScaleMinWords(kb *KernelBuilder, s0, s1, s2, g uint32) (d0, min0, d1, min1 uint32) {
	c0F := kb.M.ConstantU32(kb.TU32, 0x0F)
	c3F := kb.M.ConstantU32(kb.TU32, 0x3F)
	c6 := kb.M.ConstantU32(kb.TU32, 6)
	c12 := kb.M.ConstantU32(kb.TU32, 12)
	c14 := kb.M.ConstantU32(kb.TU32, 14)

	isLow := kb.ULt(g, kb.C2)
	shift := kb.Shl(kb.BitAnd(g, kb.C1), kb.C4) // 0 or 16
	lo0 := kb.Shr(s0, shift)
	lo1 := kb.Shr(s1, shift)
	lo2 := kb.Shr(s2, shift)

	sc0Lo := kb.BitAnd(lo0, c3F)
	sc1Lo := kb.BitAnd(kb.Shr(lo0, kb.C8), c3F)
	m0Lo := kb.BitAnd(lo1, c3F)
	m1Lo := kb.BitAnd(kb.Shr(lo1, kb.C8), c3F)

	sc0Hi := kb.BitOr(kb.BitAnd(lo2, c0F), kb.Shl(kb.BitAnd(kb.Shr(lo0, c6), kb.C3), kb.C4))
	sc1Hi := kb.BitOr(kb.BitAnd(kb.Shr(lo2, kb.C8), c0F), kb.Shl(kb.BitAnd(kb.Shr(lo0, c14), kb.C3), kb.C4))
	m0Hi := kb.BitOr(kb.BitAnd(kb.Shr(lo2, kb.C4), c0F), kb.Shl(kb.BitAnd(kb.Shr(lo1, c6), kb.C3), kb.C4))
	m1Hi := kb.BitOr(kb.BitAnd(kb.Shr(lo2, c12), c0F), kb.Shl(kb.BitAnd(kb.Shr(lo1, c14), kb.C3), kb.C4))

	return kb.U32ToF32(kb.Select(kb.TU32, isLow, sc0Lo, sc0Hi)),
		kb.U32ToF32(kb.Select(kb.TU32, isLow, m0Lo, m0Hi)),
		kb.U32ToF32(kb.Select(kb.TU32, isLow, sc1Lo, sc1Hi)),
		kb.U32ToF32(kb.Select(kb.TU32, isLow, m1Lo, m1Hi))
}

func unpackHalf2F32(kb *KernelBuilder, u32Bits uint32) (uint32, uint32) {
	v2 := kb.M.NewID()
	kb.M.Op(OpExtInst, kb.TVec2F32, v2, kb.GLSL, GLSLUnpackHalf2x16, u32Bits)
	return kb.Extract(kb.TF32, v2, 0), kb.Extract(kb.TF32, v2, 1)
}

func emitMatVecQ4KRowFast(kb *KernelBuilder, a matVecQ4KArgs) {
	c36 := kb.M.ConstantU32(kb.TU32, 36) // 144 bytes / 4
	c64 := kb.M.ConstantU32(kb.TU32, 64) // 256 floats / 4
	c0F := kb.M.ConstantU32(kb.TU32, 0x0F)
	c24 := kb.M.ConstantU32(kb.TU32, 24)

	nBlocks := kb.Shr(a.cols, kb.C8)
	rowU32 := kb.IMul(a.row, kb.IMul(nBlocks, c36))
	g := kb.Shr(a.lane, kb.C3)    // 0..3
	q := kb.BitAnd(a.lane, kb.C7) // 0..7
	xvOff := kb.IAdd(kb.Shl(g, kb.C4), q)

	acc := kb.DeclareLocal(kb.TF32)
	kb.StoreLocal(acc, kb.CF0)

	kb.ForU32DontUnroll(kb.C0, nBlocks, kb.C1, func(b uint32) {
		blk := kb.IAdd(rowU32, kb.IMul(b, c36))
		ddm := kb.LoadU32(a.wU8, blk)
		d, dmin := unpackHalf2F32(kb, ddm)
		s0 := kb.LoadU32(a.wU8, kb.IAdd(blk, kb.C1))
		s1 := kb.LoadU32(a.wU8, kb.IAdd(blk, kb.C2))
		s2 := kb.LoadU32(a.wU8, kb.IAdd(blk, kb.C3))
		qs := kb.LoadU32(a.wU8, kb.IAdd(kb.IAdd(blk, kb.C4), a.lane))

		sc0, m0, sc1, m1 := decodeQ4KScaleMinWords(kb, s0, s1, s2, g)
		d0, min0 := kb.FMul(d, sc0), kb.FMul(dmin, m0)
		d1, min1 := kb.FMul(d, sc1), kb.FMul(dmin, m1)

		xBase := kb.IAdd(kb.IMul(b, c64), xvOff)
		xv0 := kb.LoadVec4F32(a.xF32, xBase)
		xv1 := kb.LoadVec4F32(a.xF32, kb.IAdd(xBase, kb.C8))

		sum := kb.LoadLocal(kb.TF32, acc)
		shifts := []uint32{kb.C0, kb.C8, kb.C16, c24}
		for k := range uint32(4) {
			bVal := kb.Shr(qs, shifts[k])
			w0 := kb.FSub(kb.FMul(d0, kb.U32ToF32(kb.BitAnd(bVal, c0F))), min0)
			w1 := kb.FSub(kb.FMul(d1, kb.U32ToF32(kb.BitAnd(kb.Shr(bVal, kb.C4), c0F))), min1)
			sum = kb.FMA(w0, kb.Extract(kb.TF32, xv0, k), sum)
			sum = kb.FMA(w1, kb.Extract(kb.TF32, xv1, k), sum)
		}
		kb.StoreLocal(acc, sum)
	})
	sum := kb.SubgroupFAdd(kb.LoadLocal(kb.TF32, acc))
	kb.If(kb.IEq(a.lane, kb.C0), func() {
		kb.StoreF32(a.yF32, a.row, sum)
	})
}
