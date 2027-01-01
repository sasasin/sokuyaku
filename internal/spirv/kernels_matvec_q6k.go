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

type q6kSoARowParams struct {
	qlV4, qhV4 uint32
	dsLo, dsHi uint32
}

type q6kSoALaneInfo struct {
	lane8, h, sub, q, scShift, qhShiftLo, qhShiftHi uint32
}

func decodeQ6KSoALane(kb *KernelBuilder, lane uint32) q6kSoALaneInfo {
	lane8 := kb.BitAnd(lane, kb.C7)
	h := kb.Shr(lane8, kb.C2)
	sub := kb.BitAnd(kb.Shr(lane8, kb.C1), kb.C1)
	q := kb.BitAnd(lane8, kb.C1)
	scShift := kb.IAdd(kb.Shl(sub, kb.C4), kb.Shl(q, kb.C3))
	qhShiftLo := kb.Shl(sub, kb.C1)
	qhShiftHi := kb.IAdd(kb.C4, qhShiftLo)
	return q6kSoALaneInfo{
		lane8: lane8, h: h, sub: sub, q: q,
		scShift: scShift, qhShiftLo: qhShiftLo, qhShiftHi: qhShiftHi,
	}
}

func loadQ6KSoARowUnchecked(kb *KernelBuilder, bufs q6kSoABufs, rowBlkBase, b uint32, li q6kSoALaneInfo) q6kSoARowParams {
	blk := kb.IAdd(rowBlkBase, b)
	ql := kb.LoadVec4U32NT(bufs.qlV4, kb.IAdd(kb.Shl(blk, kb.C3), li.lane8))
	qh := kb.LoadVec4U32NT(bufs.qhV4, kb.IAdd(kb.Shl(blk, kb.C2), kb.IAdd(kb.Shl(li.h, kb.C1), li.q)))
	sc := kb.LoadVec4U32NT(bufs.scV4, blk)
	isH0 := kb.IEq(li.h, kb.C0)
	scLoW := kb.Select(kb.TU32, isH0, kb.Extract(kb.TU32, sc, 0), kb.Extract(kb.TU32, sc, 2))
	scHiW := kb.Select(kb.TU32, isH0, kb.Extract(kb.TU32, sc, 1), kb.Extract(kb.TU32, sc, 3))
	sLo := loadSignedI8FromU16(kb, scLoW, li.scShift)
	sHi := loadSignedI8FromU16(kb, scHiW, li.scShift)
	d := kb.UnpackFP16Low(kb.LoadU16AsU32(bufs.dU16, blk))
	return q6kSoARowParams{
		qlV4: ql, qhV4: qh,
		dsLo: kb.FMul(d, sLo), dsHi: kb.FMul(d, sHi),
	}
}

type q6kSoADotCtx struct {
	li       q6kSoALaneInfo
	shifts   []uint32
	c0F, c32 uint32
}

func dotQ6KSoAWord(kb *KernelBuilder, ctx q6kSoADotCtx, p q6kSoARowParams, wIdx uint32, xv [2]uint32, sum uint32) uint32 {
	qlW := kb.Extract(kb.TU32, p.qlV4, wIdx)
	qhW := kb.Extract(kb.TU32, p.qhV4, wIdx)
	for k := range uint32(4) {
		qlB := kb.Shr(qlW, ctx.shifts[k])
		qhB := kb.Shr(qhW, ctx.shifts[k])
		qLo := kb.S32ToF32(kb.ISub(kb.BitOr(kb.BitAnd(qlB, ctx.c0F), kb.Shl(kb.BitAnd(kb.Shr(qhB, ctx.li.qhShiftLo), kb.C3), kb.C4)), ctx.c32))
		qHi := kb.S32ToF32(kb.ISub(kb.BitOr(kb.BitAnd(kb.Shr(qlB, kb.C4), ctx.c0F), kb.Shl(kb.BitAnd(kb.Shr(qhB, ctx.li.qhShiftHi), kb.C3), kb.C4)), ctx.c32))
		sum = kb.FMA(kb.FMul(p.dsLo, qLo), kb.Extract(kb.TF32, xv[0], k), sum)
		sum = kb.FMA(kb.FMul(p.dsHi, qHi), kb.Extract(kb.TF32, xv[1], k), sum)
	}
	return sum
}

type q6kSoA2RowReq struct {
	xV4, r0Blk, r1Blk, nBlocks, lane uint32
}

type q6kSoA2RowLane struct {
	li         q6kSoALaneInfo
	bLane      uint32
	xOff       uint32
	acc0, acc1 uint32
	nFull, rem uint32
}

func emitQ6KSoA2RowTail(kb *KernelBuilder, bufs q6kSoABufs, dctx q6kSoADotCtx, req q6kSoA2RowReq, l q6kSoA2RowLane) {
	c6 := kb.M.ConstantU32(kb.TU32, 6)
	kb.If(kb.IEq(l.rem, kb.C2), func() {
		isR1 := kb.UGe(l.bLane, kb.C2)
		bTail := kb.IAdd(l.nFull, kb.BitAnd(l.bLane, kb.C1))
		rBlk := kb.Select(kb.TU32, isR1, req.r1Blk, req.r0Blk)
		p := loadQ6KSoARowUnchecked(kb, bufs, rBlk, bTail, l.li)
		xBase := kb.IAdd(kb.Shl(bTail, c6), l.xOff)
		tSum := kb.CF0
		for w := range uint32(4) {
			cw := kb.M.ConstantU32(kb.TU32, w)
			xv := [2]uint32{
				kb.LoadVec4F32(req.xV4, kb.IAdd(xBase, cw)),
				kb.LoadVec4F32(req.xV4, kb.IAdd(kb.IAdd(xBase, kb.C16), cw)),
			}
			tSum = dotQ6KSoAWord(kb, dctx, p, w, xv, tSum)
		}
		kb.StoreLocal(l.acc0, kb.FAdd(kb.LoadLocal(kb.TF32, l.acc0), kb.Select(kb.TF32, isR1, kb.CF0, tSum)))
		kb.StoreLocal(l.acc1, kb.FAdd(kb.LoadLocal(kb.TF32, l.acc1), kb.Select(kb.TF32, isR1, tSum, kb.CF0)))
	})
	kb.If(kb.INe(l.rem, kb.C2), func() {
		b := kb.IAdd(l.nFull, l.bLane)
		kb.If(kb.ULt(b, req.nBlocks), func() {
			p0 := loadQ6KSoARowUnchecked(kb, bufs, req.r0Blk, b, l.li)
			p1 := loadQ6KSoARowUnchecked(kb, bufs, req.r1Blk, b, l.li)
			xBase := kb.IAdd(kb.Shl(b, c6), l.xOff)
			s0 := kb.LoadLocal(kb.TF32, l.acc0)
			s1 := kb.LoadLocal(kb.TF32, l.acc1)
			for w := range uint32(4) {
				cw := kb.M.ConstantU32(kb.TU32, w)
				xv := [2]uint32{
					kb.LoadVec4F32(req.xV4, kb.IAdd(xBase, cw)),
					kb.LoadVec4F32(req.xV4, kb.IAdd(kb.IAdd(xBase, kb.C16), cw)),
				}
				s0 = dotQ6KSoAWord(kb, dctx, p0, w, xv, s0)
				s1 = dotQ6KSoAWord(kb, dctx, p1, w, xv, s1)
			}
			kb.StoreLocal(l.acc0, s0)
			kb.StoreLocal(l.acc1, s1)
		})
	})
}

func emitQ6KSoA2RowDot(kb *KernelBuilder, bufs q6kSoABufs, req q6kSoA2RowReq) (uint32, uint32) {
	c0F := kb.M.ConstantU32(kb.TU32, 0x0F)
	c24 := kb.M.ConstantU32(kb.TU32, 24)
	c32 := kb.M.ConstantU32(kb.TU32, 32)
	c6 := kb.M.ConstantU32(kb.TU32, 6)
	shifts := []uint32{kb.C0, kb.C8, kb.C16, c24}

	bLane := kb.Shr(req.lane, kb.C3)
	li := decodeQ6KSoALane(kb, req.lane)
	xOff := kb.IAdd(kb.Shl(li.h, kb.C5), kb.IAdd(kb.Shl(li.sub, kb.C3), kb.Shl(li.q, kb.C2)))

	acc0 := kb.DeclareLocal(kb.TF32)
	acc1 := kb.DeclareLocal(kb.TF32)
	kb.StoreLocal(acc0, kb.CF0)
	kb.StoreLocal(acc1, kb.CF0)

	dctx := q6kSoADotCtx{li: li, shifts: shifts, c0F: c0F, c32: c32}
	nFull := kb.BitAnd(req.nBlocks, kb.M.ConstantU32(kb.TU32, ^uint32(3)))
	rem := kb.BitAnd(req.nBlocks, kb.C3)
	kb.ForU32DontUnroll(kb.C0, nFull, kb.C4, func(b0 uint32) {
		b := kb.IAdd(b0, bLane)
		p0 := loadQ6KSoARowUnchecked(kb, bufs, req.r0Blk, b, li)
		p1 := loadQ6KSoARowUnchecked(kb, bufs, req.r1Blk, b, li)
		xBase := kb.IAdd(kb.Shl(b, c6), xOff)
		s0 := kb.LoadLocal(kb.TF32, acc0)
		s1 := kb.LoadLocal(kb.TF32, acc1)
		for w := range uint32(4) {
			cw := kb.M.ConstantU32(kb.TU32, w)
			xv := [2]uint32{
				kb.LoadVec4F32(req.xV4, kb.IAdd(xBase, cw)),
				kb.LoadVec4F32(req.xV4, kb.IAdd(kb.IAdd(xBase, kb.C16), cw)),
			}
			s0 = dotQ6KSoAWord(kb, dctx, p0, w, xv, s0)
			s1 = dotQ6KSoAWord(kb, dctx, p1, w, xv, s1)
		}
		kb.StoreLocal(acc0, s0)
		kb.StoreLocal(acc1, s1)
	})
	kb.If(kb.INe(rem, kb.C0), func() {
		l := q6kSoA2RowLane{li: li, bLane: bLane, xOff: xOff, acc0: acc0, acc1: acc1, nFull: nFull, rem: rem}
		emitQ6KSoA2RowTail(kb, bufs, dctx, req, l)
	})
	return kb.SubgroupFAdd(kb.LoadLocal(kb.TF32, acc0)), kb.SubgroupFAdd(kb.LoadLocal(kb.TF32, acc1))
}

// BuildMatVecQ6K computes y[row] = dot(W[row], x) for SoA Q6_K weight matrix W [Rows, Cols].
// Uses 2 rows per Wave32 (8 rows/WG), 8 lanes/block (4 blocks/wave), 128-bit LoadVec4U32NT, and packed tail.
// Dispatch: gx = (Rows+7)/8, gy = 1, gz = 1, local_size_x = 128.
func BuildMatVecQ6K() []uint32 {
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
	bufs := emitQ6KSoABufs(kb, wAddr, kb.IMul(rows, nBlocks))

	wave := kb.Shr(kb.LocalIdx(), kb.C5)
	lane := kb.SubLane()
	row0 := kb.IAdd(kb.Shl(kb.WGIdX(), kb.C3), kb.Shl(wave, kb.C1))

	kb.If(kb.ULt(row0, rows), func() {
		row1 := kb.IAdd(row0, kb.C1)
		hasRow1 := kb.ULt(row1, rows)
		r0Blk := kb.IMul(row0, nBlocks)
		r1Blk := kb.IMul(kb.Select(kb.TU32, hasRow1, row1, row0), nBlocks)
		sum0, sum1 := emitQ6KSoA2RowDot(kb, bufs, q6kSoA2RowReq{xV4: xV4, r0Blk: r0Blk, r1Blk: r1Blk, nBlocks: nBlocks, lane: lane})
		kb.If(kb.IEq(lane, kb.C0), func() {
			kb.StoreF32(yF32, row0, sum0)
			kb.If(hasRow1, func() {
				kb.StoreF32(yF32, row1, sum1)
			})
		})
	})
	return kb.EndMain()
}
