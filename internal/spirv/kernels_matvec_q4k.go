package spirv

// MatVecQ4KPC is the push-constant layout for BuildMatVecQ4K (32 bytes).
type MatVecQ4KPC struct {
	AddrW uint64
	AddrX uint64
	AddrY uint64
	Rows  uint32
	Cols  uint32
}

// BuildMatVecQ4K computes y[row] = dot(W[row], x) for SoA Q4_K weight matrix W [Rows, Cols].
// Uses 2 rows per Wave32 (8 rows/WG), 8 lanes/block (4 blocks/wave), 128-bit LoadVec4U32NT, and shared x loads.
// Dispatch: gx = (Rows+7)/8, gy = 1, gz = 1, local_size_x = 128.
func BuildMatVecQ4K() []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}
	offsets := []uint32{0, 8, 16, 24, 28}
	kb := NewKernelBuilder(128, types, offsets, true)
	kb.BeginMain(128)

	wAddr := kb.LoadPC(0, kb.TU64)
	xV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(1, kb.TU64))
	yF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	rows := kb.LoadPC(3, kb.TU32)
	cols := kb.LoadPC(4, kb.TU32)

	nBlocks := kb.Shr(cols, kb.C8)
	bufs := emitQ4KSoABufs(kb, wAddr, kb.IMul(rows, nBlocks))

	wave := kb.Shr(kb.LocalIdx(), kb.C5)
	lane := kb.SubLane()
	row0 := kb.IAdd(kb.Shl(kb.WGIdX(), kb.C3), kb.Shl(wave, kb.C1))

	kb.If(kb.ULt(row0, rows), func() {
		emitMatVecQ4KSoA2Rows(kb, matVecQ4KSoAArgs{
			bufs: bufs, xV4: xV4, yF32: yF32, row0: row0, rows: rows, nBlocks: nBlocks, lane: lane,
		})
	})
	return kb.EndMain()
}

type matVecQ4KSoAArgs struct {
	bufs                      q4kSoABufs
	xV4, yF32                 uint32
	row0, rows, nBlocks, lane uint32
}

type q4kSoARowParams struct {
	d0, min0, d1, min1 uint32
	qsV4               uint32
}

type q4kSoALoadReq struct {
	rowBlkBase, bSafe, lane8, g, bOk uint32
}

func loadQ4KSoARow(kb *KernelBuilder, bufs q4kSoABufs, req q4kSoALoadReq) q4kSoARowParams {
	blk := kb.IAdd(req.rowBlkBase, req.bSafe)
	qs := kb.LoadVec4U32NT(bufs.qsV4, kb.IAdd(kb.Shl(blk, kb.C3), req.lane8))
	hdr := kb.LoadVec4U32NT(bufs.hdrV4, blk)
	dRaw, dmRaw := unpackHalf2F32(kb, kb.Extract(kb.TU32, hdr, 0))
	d := kb.Select(kb.TF32, req.bOk, dRaw, kb.CF0)
	dm := kb.Select(kb.TF32, req.bOk, dmRaw, kb.CF0)
	s0 := kb.Extract(kb.TU32, hdr, 1)
	s1 := kb.Extract(kb.TU32, hdr, 2)
	s2 := kb.Extract(kb.TU32, hdr, 3)
	sc0, m0, sc1, m1 := decodeQ4KScaleMinWords(kb, s0, s1, s2, req.g)
	return q4kSoARowParams{
		d0: kb.FMul(d, sc0), min0: kb.FMul(dm, m0),
		d1: kb.FMul(d, sc1), min1: kb.FMul(dm, m1),
		qsV4: qs,
	}
}

type q4kSoADotCtx struct {
	shifts []uint32
	c0F    uint32
}

func dotQ4KSoAWord(kb *KernelBuilder, ctx q4kSoADotCtx, p q4kSoARowParams, wIdx uint32, xv [2]uint32, sum uint32) uint32 {
	qsW := kb.Extract(kb.TU32, p.qsV4, wIdx)
	for k := range uint32(4) {
		bVal := kb.Shr(qsW, ctx.shifts[k])
		w0 := kb.FSub(kb.FMul(p.d0, kb.U32ToF32(kb.BitAnd(bVal, ctx.c0F))), p.min0)
		w1 := kb.FSub(kb.FMul(p.d1, kb.U32ToF32(kb.BitAnd(kb.Shr(bVal, kb.C4), ctx.c0F))), p.min1)
		sum = kb.FMA(w0, kb.Extract(kb.TF32, xv[0], k), sum)
		sum = kb.FMA(w1, kb.Extract(kb.TF32, xv[1], k), sum)
	}
	return sum
}

type q4kSoA2RowReq struct {
	xV4, r0Blk, r1Blk, nBlocks, lane uint32
}

func emitQ4KSoA2RowDot(kb *KernelBuilder, bufs q4kSoABufs, req q4kSoA2RowReq) (uint32, uint32) {
	c0F := kb.M.ConstantU32(kb.TU32, 0x0F)
	c24 := kb.M.ConstantU32(kb.TU32, 24)
	dctx := q4kSoADotCtx{shifts: []uint32{kb.C0, kb.C8, kb.C16, c24}, c0F: c0F}

	bLane := kb.Shr(req.lane, kb.C3)
	lane8 := kb.BitAnd(req.lane, kb.C7)
	g := kb.Shr(lane8, kb.C1)
	half32 := kb.BitAnd(lane8, kb.C1)
	xOff := kb.IAdd(kb.Shl(g, kb.C4), kb.Shl(half32, kb.C2))

	acc0 := kb.DeclareLocal(kb.TF32)
	acc1 := kb.DeclareLocal(kb.TF32)
	kb.StoreLocal(acc0, kb.CF0)
	kb.StoreLocal(acc1, kb.CF0)

	kb.ForU32DontUnroll(kb.C0, req.nBlocks, kb.C4, func(b0 uint32) {
		b := kb.IAdd(b0, bLane)
		bOk := kb.ULt(b, req.nBlocks)
		bSafe := kb.Select(kb.TU32, bOk, b, kb.C0)
		p0 := loadQ4KSoARow(kb, bufs, q4kSoALoadReq{rowBlkBase: req.r0Blk, bSafe: bSafe, lane8: lane8, g: g, bOk: bOk})
		p1 := loadQ4KSoARow(kb, bufs, q4kSoALoadReq{rowBlkBase: req.r1Blk, bSafe: bSafe, lane8: lane8, g: g, bOk: bOk})
		xBase := kb.IAdd(kb.Shl(bSafe, kb.M.ConstantU32(kb.TU32, 6)), xOff)
		s0 := kb.LoadLocal(kb.TF32, acc0)
		s1 := kb.LoadLocal(kb.TF32, acc1)
		for w := range uint32(4) {
			cw := kb.M.ConstantU32(kb.TU32, w)
			xv := [2]uint32{
				kb.LoadVec4F32(req.xV4, kb.IAdd(xBase, cw)),
				kb.LoadVec4F32(req.xV4, kb.IAdd(kb.IAdd(xBase, kb.C8), cw)),
			}
			s0 = dotQ4KSoAWord(kb, dctx, p0, w, xv, s0)
			s1 = dotQ4KSoAWord(kb, dctx, p1, w, xv, s1)
		}
		kb.StoreLocal(acc0, s0)
		kb.StoreLocal(acc1, s1)
	})
	return kb.SubgroupFAdd(kb.LoadLocal(kb.TF32, acc0)), kb.SubgroupFAdd(kb.LoadLocal(kb.TF32, acc1))
}

func emitMatVecQ4KSoA2Rows(kb *KernelBuilder, a matVecQ4KSoAArgs) {
	row1 := kb.IAdd(a.row0, kb.C1)
	hasRow1 := kb.ULt(row1, a.rows)
	r0Blk := kb.IMul(a.row0, a.nBlocks)
	r1Blk := kb.IMul(kb.Select(kb.TU32, hasRow1, row1, a.row0), a.nBlocks)
	sum0, sum1 := emitQ4KSoA2RowDot(kb, a.bufs, q4kSoA2RowReq{xV4: a.xV4, r0Blk: r0Blk, r1Blk: r1Blk, nBlocks: a.nBlocks, lane: a.lane})
	kb.If(kb.IEq(a.lane, kb.C0), func() {
		kb.StoreF32(a.yF32, a.row0, sum0)
		kb.If(hasRow1, func() {
			kb.StoreF32(a.yF32, row1, sum1)
		})
	})
}

func decodeQ4KScaleMinWords(kb *KernelBuilder, s0, s1, s2, g uint32) (d0, min0, d1, min1 uint32) {
	c0F := kb.M.ConstantU32(kb.TU32, 0x0F)
	c3F := kb.M.ConstantU32(kb.TU32, 0x3F)
	c6 := kb.M.ConstantU32(kb.TU32, 6)
	c12 := kb.M.ConstantU32(kb.TU32, 12)
	c14 := kb.M.ConstantU32(kb.TU32, 14)

	isLow := kb.ULt(g, kb.C2)
	shift := kb.Shl(kb.BitAnd(g, kb.C1), kb.C4)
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
