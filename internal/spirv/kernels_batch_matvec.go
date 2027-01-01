package spirv

// MatVecQ4KBatchPC is the push-constant layout for BuildMatVecQ4KBatch (40 bytes).
type MatVecQ4KBatchPC struct {
	AddrW uint64
	AddrX uint64
	AddrY uint64
	Rows  uint32
	Cols  uint32
	Batch uint32
	Pad0  uint32
}

// MatVecQ6KBatchPC is the push-constant layout for BuildMatVecQ6KBatch (40 bytes).
type MatVecQ6KBatchPC struct {
	AddrW uint64
	AddrX uint64
	AddrY uint64
	Rows  uint32
	Cols  uint32
	Batch uint32
	Pad0  uint32
}

// GateUpSwiGLUQ4KBatchPC is the push-constant layout for BuildGateUpSwiGLUQ4KBatch (40 bytes).
type GateUpSwiGLUQ4KBatchPC struct {
	AddrW   uint64
	AddrX   uint64
	AddrOut uint64
	DFF     uint32
	Cols    uint32
	Batch   uint32
	Pad0    uint32
}

type matVecBatchArgs struct {
	xBuf, yF32, row0, row1, cols, batch, lane uint32
}

const maxKernelBatch = 8

type batchPairAccumReq struct {
	xBuf         uint32
	batch        uint32
	xRowOffs     []uint32
	xwBase       uint32
	hiOff        uint32
	aAccs, bAccs []uint32
	a0, a1       [4]uint32
	b0, b1       [4]uint32
}

func buildClampedXRowOffs(kb *KernelBuilder, batch, colsV4 uint32, nB int) []uint32 {
	bMax := kb.ISub(batch, kb.C1)
	offs := make([]uint32, nB)
	for bi := range uint32(nB) {
		clamped := kb.UMin(kb.M.ConstantU32(kb.TU32, bi), bMax)
		offs[bi] = kb.IMul(clamped, colsV4)
	}
	return offs
}

func allocBatchAccPairs(kb *KernelBuilder) (aAccs, bAccs []uint32) {
	aAccs = make([]uint32, maxKernelBatch)
	bAccs = make([]uint32, maxKernelBatch)
	for bi := range maxKernelBatch {
		aAccs[bi] = kb.DeclareLocal(kb.TF32)
		bAccs[bi] = kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(aAccs[bi], kb.CF0)
		kb.StoreLocal(bAccs[bi], kb.CF0)
	}
	return aAccs, bAccs
}

func emitBatchPairBody(kb *KernelBuilder, r batchPairAccumReq, bi int, cHi uint32) {
	xb0 := kb.IAdd(r.xRowOffs[bi], r.xwBase)
	xb1 := kb.IAdd(r.xRowOffs[bi+1], r.xwBase)
	xv00 := kb.LoadVec4F32(r.xBuf, xb0)
	xv01 := kb.LoadVec4F32(r.xBuf, kb.IAdd(xb0, cHi))
	xv10 := kb.LoadVec4F32(r.xBuf, xb1)
	xv11 := kb.LoadVec4F32(r.xBuf, kb.IAdd(xb1, cHi))

	aC0 := kb.LoadLocal(kb.TF32, r.aAccs[bi])
	bC0 := kb.LoadLocal(kb.TF32, r.bAccs[bi])
	aC1 := kb.LoadLocal(kb.TF32, r.aAccs[bi+1])
	bC1 := kb.LoadLocal(kb.TF32, r.bAccs[bi+1])
	for k := range uint32(4) {
		x00, x01 := kb.Extract(kb.TF32, xv00, k), kb.Extract(kb.TF32, xv01, k)
		x10, x11 := kb.Extract(kb.TF32, xv10, k), kb.Extract(kb.TF32, xv11, k)
		aC0 = kb.FMA(r.a0[k], x00, aC0)
		aC0 = kb.FMA(r.a1[k], x01, aC0)
		bC0 = kb.FMA(r.b0[k], x00, bC0)
		bC0 = kb.FMA(r.b1[k], x01, bC0)
		aC1 = kb.FMA(r.a0[k], x10, aC1)
		aC1 = kb.FMA(r.a1[k], x11, aC1)
		bC1 = kb.FMA(r.b0[k], x10, bC1)
		bC1 = kb.FMA(r.b1[k], x11, bC1)
	}
	kb.StoreLocal(r.aAccs[bi], aC0)
	kb.StoreLocal(r.bAccs[bi], bC0)
	kb.StoreLocal(r.aAccs[bi+1], aC1)
	kb.StoreLocal(r.bAccs[bi+1], bC1)
}

func emitBatchAccumPair(kb *KernelBuilder, r batchPairAccumReq) {
	cHi := kb.M.ConstantU32(kb.TU32, r.hiOff)
	for bi := 0; bi < len(r.xRowOffs); bi += 2 {
		if bi == 0 {
			emitBatchPairBody(kb, r, bi, cHi)
			continue
		}
		kb.If(kb.UGt(r.batch, kb.M.ConstantU32(kb.TU32, uint32(bi))), func() {
			emitBatchPairBody(kb, r, bi, cHi)
		})
	}
}

func emitBatchTailPairBody(kb *KernelBuilder, r batchPairAccumReq, bi int, cHi, isSecond uint32) {
	xb0 := kb.IAdd(r.xRowOffs[bi], r.xwBase)
	xb1 := kb.IAdd(r.xRowOffs[bi+1], r.xwBase)
	xv00 := kb.LoadVec4F32(r.xBuf, xb0)
	xv01 := kb.LoadVec4F32(r.xBuf, kb.IAdd(xb0, cHi))
	xv10 := kb.LoadVec4F32(r.xBuf, xb1)
	xv11 := kb.LoadVec4F32(r.xBuf, kb.IAdd(xb1, cHi))

	p0, p1 := kb.CF0, kb.CF0
	for k := range uint32(4) {
		p0 = kb.FMA(r.a0[k], kb.Extract(kb.TF32, xv00, k), p0)
		p0 = kb.FMA(r.a1[k], kb.Extract(kb.TF32, xv01, k), p0)
		p1 = kb.FMA(r.a0[k], kb.Extract(kb.TF32, xv10, k), p1)
		p1 = kb.FMA(r.a1[k], kb.Extract(kb.TF32, xv11, k), p1)
	}
	kb.StoreLocal(r.aAccs[bi], kb.FAdd(kb.LoadLocal(kb.TF32, r.aAccs[bi]), kb.Select(kb.TF32, isSecond, kb.CF0, p0)))
	kb.StoreLocal(r.bAccs[bi], kb.FAdd(kb.LoadLocal(kb.TF32, r.bAccs[bi]), kb.Select(kb.TF32, isSecond, p0, kb.CF0)))
	kb.StoreLocal(r.aAccs[bi+1], kb.FAdd(kb.LoadLocal(kb.TF32, r.aAccs[bi+1]), kb.Select(kb.TF32, isSecond, kb.CF0, p1)))
	kb.StoreLocal(r.bAccs[bi+1], kb.FAdd(kb.LoadLocal(kb.TF32, r.bAccs[bi+1]), kb.Select(kb.TF32, isSecond, p1, kb.CF0)))
}

func emitBatchAccumTailPair(kb *KernelBuilder, r batchPairAccumReq, isSecond uint32) {
	cHi := kb.M.ConstantU32(kb.TU32, r.hiOff)
	for bi := 0; bi < len(r.xRowOffs); bi += 2 {
		if bi == 0 {
			emitBatchTailPairBody(kb, r, bi, cHi, isSecond)
			continue
		}
		kb.If(kb.UGt(r.batch, kb.M.ConstantU32(kb.TU32, uint32(bi))), func() {
			emitBatchTailPairBody(kb, r, bi, cHi, isSecond)
		})
	}
}

func emitBatchStorePairRows(kb *KernelBuilder, a matVecBatchArgs, aAccs, bAccs []uint32, rows uint32) {
	hasR1 := kb.ULt(a.row1, rows)
	for bi := range uint32(maxKernelBatch) {
		cBi := kb.M.ConstantU32(kb.TU32, bi)
		kb.If(kb.ULt(cBi, a.batch), func() {
			s0 := kb.SubgroupFAdd(kb.LoadLocal(kb.TF32, aAccs[bi]))
			s1 := kb.SubgroupFAdd(kb.LoadLocal(kb.TF32, bAccs[bi]))
			kb.If(kb.IEq(a.lane, kb.C0), func() {
				base := kb.IMul(cBi, rows)
				kb.StoreF32(a.yF32, kb.IAdd(base, a.row0), s0)
				kb.If(hasR1, func() {
					kb.StoreF32(a.yF32, kb.IAdd(base, a.row1), s1)
				})
			})
		})
	}
}

func emitBatchStoreGateUp(kb *KernelBuilder, a matVecBatchArgs, gAccs, uAccs []uint32, dFF uint32) {
	for bi := range uint32(maxKernelBatch) {
		cBi := kb.M.ConstantU32(kb.TU32, bi)
		kb.If(kb.ULt(cBi, a.batch), func() {
			gSum := kb.SubgroupFAdd(kb.LoadLocal(kb.TF32, gAccs[bi]))
			uSum := kb.SubgroupFAdd(kb.LoadLocal(kb.TF32, uAccs[bi]))
			kb.If(kb.IEq(a.lane, kb.C0), func() {
				silu := kb.FMul(gSum, kb.Sigmoid(gSum))
				kb.StoreF32(a.yF32, kb.IAdd(kb.IMul(cBi, dFF), a.row0), kb.FMul(silu, uSum))
			})
		})
	}
}

func dequantQ4KSoAWordPair(kb *KernelBuilder, dctx q4kSoADotCtx, p q4kSoARowParams, w uint32) (w0s, w1s [4]uint32) {
	qsW := kb.Extract(kb.TU32, p.qsV4, w)
	for k := range uint32(4) {
		bVal := kb.Shr(qsW, dctx.shifts[k])
		w0s[k] = kb.FSub(kb.FMul(p.d0, kb.U32ToF32(kb.BitAnd(bVal, dctx.c0F))), p.min0)
		w1s[k] = kb.FSub(kb.FMul(p.d1, kb.U32ToF32(kb.BitAnd(kb.Shr(bVal, kb.C4), dctx.c0F))), p.min1)
	}
	return w0s, w1s
}

func dequantQ6KSoAWordPair(kb *KernelBuilder, dctx q6kSoADotCtx, p q6kSoARowParams, w uint32) (wLo, wHi [4]uint32) {
	qlW := kb.Extract(kb.TU32, p.qlV4, w)
	qhW := kb.Extract(kb.TU32, p.qhV4, w)
	for k := range uint32(4) {
		qlB := kb.Shr(qlW, dctx.shifts[k])
		qhB := kb.Shr(qhW, dctx.shifts[k])
		qLo := kb.S32ToF32(kb.ISub(kb.BitOr(kb.BitAnd(qlB, dctx.c0F), kb.Shl(kb.BitAnd(kb.Shr(qhB, dctx.li.qhShiftLo), kb.C3), kb.C4)), dctx.c32))
		qHi := kb.S32ToF32(kb.ISub(kb.BitOr(kb.BitAnd(kb.Shr(qlB, kb.C4), dctx.c0F), kb.Shl(kb.BitAnd(kb.Shr(qhB, dctx.li.qhShiftHi), kb.C3), kb.C4)), dctx.c32))
		wLo[k] = kb.FMul(p.dsLo, qLo)
		wHi[k] = kb.FMul(p.dsHi, qHi)
	}
	return wLo, wHi
}

type batchLoopDims struct {
	nBlocks, nFull, rem, colsV4, bLane, xOff, aBlk, bBlk uint32
}

type batchWordAccum struct {
	fullPair func(b uint32, xRowOffs []uint32)
	tailOne  func(b, isSecond uint32, xRowOffs []uint32)
}

func emitBatchPairLoopAndTail(kb *KernelBuilder, a matVecBatchArgs, d batchLoopDims, fn batchWordAccum) {
	xRowOffs := buildClampedXRowOffs(kb, a.batch, d.colsV4, maxKernelBatch)
	isRem2 := kb.IEq(d.rem, kb.C2)
	loopEnd := kb.Select(kb.TU32, isRem2, d.nFull, d.nBlocks)
	kb.ForU32DontUnroll(kb.C0, loopEnd, kb.C4, func(b0 uint32) {
		b := kb.IAdd(b0, d.bLane)
		kb.If(kb.ULt(b, d.nBlocks), func() {
			fn.fullPair(b, xRowOffs)
		})
	})
	kb.If(isRem2, func() {
		isSecond := kb.UGe(d.bLane, kb.C2)
		bTail := kb.IAdd(d.nFull, kb.BitAnd(d.bLane, kb.C1))
		fn.tailOne(bTail, isSecond, xRowOffs)
	})
}

func emitQ4KBatchPairBody(kb *KernelBuilder, bufs q4kSoABufs, a matVecBatchArgs, rowPairOut uint32, isGateUp bool) {
	c24 := kb.M.ConstantU32(kb.TU32, 24)
	c6 := kb.M.ConstantU32(kb.TU32, 6)
	dctx := q4kSoADotCtx{shifts: []uint32{kb.C0, kb.C8, kb.C16, c24}, c0F: kb.M.ConstantU32(kb.TU32, 0x0F)}

	nBlocks := kb.Shr(a.cols, kb.C8)
	lane8 := kb.BitAnd(a.lane, kb.C7)
	g := kb.Shr(lane8, kb.C1)
	half32 := kb.BitAnd(lane8, kb.C1)
	d := batchLoopDims{
		nBlocks: nBlocks,
		nFull:   kb.BitAnd(nBlocks, kb.M.ConstantU32(kb.TU32, ^uint32(3))),
		rem:     kb.BitAnd(nBlocks, kb.C3),
		colsV4:  kb.Shr(a.cols, kb.C2),
		bLane:   kb.Shr(a.lane, kb.C3),
		xOff:    kb.IAdd(kb.Shl(g, kb.C4), kb.Shl(half32, kb.C2)),
		aBlk:    kb.IMul(a.row0, nBlocks),
		bBlk:    kb.IMul(a.row1, nBlocks),
	}
	aAccs, bAccs := allocBatchAccPairs(kb)

	emitBatchPairLoopAndTail(kb, a, d, batchWordAccum{
		fullPair: func(b uint32, xRowOffs []uint32) {
			pa := loadQ4KSoARowUnchecked(kb, bufs, d.aBlk, b, lane8, g)
			pb := loadQ4KSoARowUnchecked(kb, bufs, d.bBlk, b, lane8, g)
			xBase := kb.IAdd(kb.Shl(b, c6), d.xOff)
			for w := range uint32(4) {
				a0, a1 := dequantQ4KSoAWordPair(kb, dctx, pa, w)
				b0, b1 := dequantQ4KSoAWordPair(kb, dctx, pb, w)
				emitBatchAccumPair(kb, batchPairAccumReq{
					xBuf: a.xBuf, batch: a.batch, xRowOffs: xRowOffs, xwBase: kb.IAdd(xBase, kb.M.ConstantU32(kb.TU32, w)), hiOff: 8,
					aAccs: aAccs, bAccs: bAccs, a0: a0, a1: a1, b0: b0, b1: b1,
				})
			}
		},
		tailOne: func(b, isSecond uint32, xRowOffs []uint32) {
			rBlk := kb.Select(kb.TU32, isSecond, d.bBlk, d.aBlk)
			p := loadQ4KSoARowUnchecked(kb, bufs, rBlk, b, lane8, g)
			xBase := kb.IAdd(kb.Shl(b, c6), d.xOff)
			for w := range uint32(4) {
				w0, w1 := dequantQ4KSoAWordPair(kb, dctx, p, w)
				emitBatchAccumTailPair(kb, batchPairAccumReq{
					xBuf: a.xBuf, batch: a.batch, xRowOffs: xRowOffs, xwBase: kb.IAdd(xBase, kb.M.ConstantU32(kb.TU32, w)), hiOff: 8,
					aAccs: aAccs, bAccs: bAccs, a0: w0, a1: w1,
				}, isSecond)
			}
		},
	})
	if isGateUp {
		emitBatchStoreGateUp(kb, a, aAccs, bAccs, rowPairOut)
	} else {
		emitBatchStorePairRows(kb, a, aAccs, bAccs, rowPairOut)
	}
}

func emitQ6KBatchPairBody(kb *KernelBuilder, bufs q6kSoABufs, a matVecBatchArgs, rows uint32) {
	c24 := kb.M.ConstantU32(kb.TU32, 24)
	c6 := kb.M.ConstantU32(kb.TU32, 6)
	li := decodeQ6KSoALane(kb, a.lane)
	dctx := q6kSoADotCtx{
		li:     li,
		shifts: []uint32{kb.C0, kb.C8, kb.C16, c24},
		c0F:    kb.M.ConstantU32(kb.TU32, 0x0F),
		c32:    kb.M.ConstantU32(kb.TU32, 32),
	}

	nBlocks := kb.Shr(a.cols, kb.C8)
	d := batchLoopDims{
		nBlocks: nBlocks,
		nFull:   kb.BitAnd(nBlocks, kb.M.ConstantU32(kb.TU32, ^uint32(3))),
		rem:     kb.BitAnd(nBlocks, kb.C3),
		colsV4:  kb.Shr(a.cols, kb.C2),
		bLane:   kb.Shr(a.lane, kb.C3),
		xOff:    kb.IAdd(kb.Shl(li.h, kb.C5), kb.IAdd(kb.Shl(li.sub, kb.C3), kb.Shl(li.q, kb.C2))),
		aBlk:    kb.IMul(a.row0, nBlocks),
		bBlk:    kb.IMul(a.row1, nBlocks),
	}
	aAccs, bAccs := allocBatchAccPairs(kb)

	emitBatchPairLoopAndTail(kb, a, d, batchWordAccum{
		fullPair: func(b uint32, xRowOffs []uint32) {
			pa := loadQ6KSoARowUnchecked(kb, bufs, d.aBlk, b, li)
			pb := loadQ6KSoARowUnchecked(kb, bufs, d.bBlk, b, li)
			xBase := kb.IAdd(kb.Shl(b, c6), d.xOff)
			for w := range uint32(4) {
				a0, a1 := dequantQ6KSoAWordPair(kb, dctx, pa, w)
				b0, b1 := dequantQ6KSoAWordPair(kb, dctx, pb, w)
				emitBatchAccumPair(kb, batchPairAccumReq{
					xBuf: a.xBuf, batch: a.batch, xRowOffs: xRowOffs, xwBase: kb.IAdd(xBase, kb.M.ConstantU32(kb.TU32, w)), hiOff: 16,
					aAccs: aAccs, bAccs: bAccs, a0: a0, a1: a1, b0: b0, b1: b1,
				})
			}
		},
		tailOne: func(b, isSecond uint32, xRowOffs []uint32) {
			rBlk := kb.Select(kb.TU32, isSecond, d.bBlk, d.aBlk)
			p := loadQ6KSoARowUnchecked(kb, bufs, rBlk, b, li)
			xBase := kb.IAdd(kb.Shl(b, c6), d.xOff)
			for w := range uint32(4) {
				w0, w1 := dequantQ6KSoAWordPair(kb, dctx, p, w)
				emitBatchAccumTailPair(kb, batchPairAccumReq{
					xBuf: a.xBuf, batch: a.batch, xRowOffs: xRowOffs, xwBase: kb.IAdd(xBase, kb.M.ConstantU32(kb.TU32, w)), hiOff: 16,
					aAccs: aAccs, bAccs: bAccs, a0: w0, a1: w1,
				}, isSecond)
			}
		},
	})
	emitBatchStorePairRows(kb, a, aAccs, bAccs, rows)
}

// BuildMatVecQ4KBatch computes y[b, row] = dot(W[row], x[b]) for SoA Q4_K weight matrix W [Rows, Cols]
// and up to 8 batch vectors using 2 rows/wave, uniform pair guards, and a packed rem==2 tail.
// Dispatch: gx = (Rows+7)/8, gy = 1, gz = 1, local_size_x = 128.
func BuildMatVecQ4KBatch() []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32}
	offsets := []uint32{0, 8, 16, 24, 28, 32, 36}
	kb := NewKernelBuilder(128, types, offsets, true)
	kb.BeginMain(128)

	wAddr := kb.LoadPC(0, kb.TU64)
	xV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(1, kb.TU64))
	yF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	rows := kb.LoadPC(3, kb.TU32)
	cols := kb.LoadPC(4, kb.TU32)
	batch := kb.LoadPC(5, kb.TU32)
	nBlocks := kb.Shr(cols, kb.C8)
	bufs := emitQ4KSoABufs(kb, wAddr, kb.IMul(rows, nBlocks))

	wave := kb.Shr(kb.LocalIdx(), kb.C5)
	lane := kb.SubLane()
	row0 := kb.IAdd(kb.Shl(kb.WGIdX(), kb.C3), kb.Shl(wave, kb.C1))
	row1 := kb.IAdd(row0, kb.C1)
	row1Eff := kb.UMin(row1, kb.ISub(rows, kb.C1))

	kb.If(kb.ULt(row0, rows), func() {
		emitQ4KBatchPairBody(kb, bufs, matVecBatchArgs{
			xBuf: xV4, yF32: yF32, row0: row0, row1: row1Eff, cols: cols, batch: batch, lane: lane,
		}, rows, false)
	})
	return kb.EndMain()
}

// BuildMatVecQ6KBatch computes y[b, row] = dot(W[row], x[b]) for SoA Q6_K weight matrix W [Rows, Cols]
// and up to 8 batch vectors using 2 rows/wave, uniform pair guards, and a packed rem==2 tail.
// Dispatch: gx = (Rows+7)/8, gy = 1, gz = 1, local_size_x = 128.
func BuildMatVecQ6KBatch() []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32}
	offsets := []uint32{0, 8, 16, 24, 28, 32, 36}
	kb := NewKernelBuilder(128, types, offsets, true)
	kb.BeginMain(128)

	wAddr := kb.LoadPC(0, kb.TU64)
	xV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(1, kb.TU64))
	yF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	rows := kb.LoadPC(3, kb.TU32)
	cols := kb.LoadPC(4, kb.TU32)
	batch := kb.LoadPC(5, kb.TU32)
	nBlocks := kb.Shr(cols, kb.C8)
	bufs := emitQ6KSoABufs(kb, wAddr, kb.IMul(rows, nBlocks))

	wave := kb.Shr(kb.LocalIdx(), kb.C5)
	lane := kb.SubLane()
	row0 := kb.IAdd(kb.Shl(kb.WGIdX(), kb.C3), kb.Shl(wave, kb.C1))
	row1 := kb.IAdd(row0, kb.C1)
	row1Eff := kb.UMin(row1, kb.ISub(rows, kb.C1))

	kb.If(kb.ULt(row0, rows), func() {
		emitQ6KBatchPairBody(kb, bufs, matVecBatchArgs{
			xBuf: xV4, yF32: yF32, row0: row0, row1: row1Eff, cols: cols, batch: batch, lane: lane,
		}, rows)
	})
	return kb.EndMain()
}

// BuildGateUpSwiGLUQ4KBatch computes out[b, r] = silu(dot(W[r], x[b])) * dot(W[r+DFF], x[b])
// for non-interleaved SoA Q4_K weight matrix W [2*DFF, Cols] and up to 8 batch vectors
// using uniform pair guards and a packed rem==2 tail.
// Dispatch: gx = (DFF+3)/4, gy = 1, gz = 1, local_size_x = 128.
func BuildGateUpSwiGLUQ4KBatch() []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32}
	offsets := []uint32{0, 8, 16, 24, 28, 32, 36}
	kb := NewKernelBuilder(128, types, offsets, true)
	kb.BeginMain(128)

	wAddr := kb.LoadPC(0, kb.TU64)
	xV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(1, kb.TU64))
	outF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	dFF := kb.LoadPC(3, kb.TU32)
	cols := kb.LoadPC(4, kb.TU32)
	batch := kb.LoadPC(5, kb.TU32)
	nBlocks := kb.Shr(cols, kb.C8)
	bufs := emitQ4KSoABufs(kb, wAddr, kb.IMul(kb.Shl(dFF, kb.C1), nBlocks))

	wave := kb.Shr(kb.LocalIdx(), kb.C5)
	lane := kb.SubLane()
	row := kb.IAdd(kb.Shl(kb.WGIdX(), kb.C2), wave)

	kb.If(kb.ULt(row, dFF), func() {
		emitQ4KBatchPairBody(kb, bufs, matVecBatchArgs{
			xBuf: xV4, yF32: outF32, row0: row, row1: kb.IAdd(row, dFF), cols: cols, batch: batch, lane: lane,
		}, dFF, true)
	})
	return kb.EndMain()
}
