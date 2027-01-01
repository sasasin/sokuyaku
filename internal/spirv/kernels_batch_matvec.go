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

type matVecBatchArgs struct {
	xBuf, yF32, row, cols, batch, lane uint32
}

const maxKernelBatch = 8

// BuildMatVecQ4KBatch computes y[b, row] = dot(W[row], x[b]) for SoA Q4_K weight matrix W [Rows, Cols]
// and up to 8 batch vectors using 8 lanes/block (4 blocks/wave) and 128-bit LoadVec4U32NT.
// Dispatch: gx = (Rows+3)/4, gy = 1, gz = 1, local_size_x = 128.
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
	row := kb.IAdd(kb.Shl(kb.WGIdX(), kb.C2), wave)

	kb.If(kb.ULt(row, rows), func() {
		emitMatVecQ4KBatchSoARow(kb, bufs, matVecBatchArgs{xBuf: xV4, yF32: yF32, row: row, cols: cols, batch: batch, lane: lane}, rows)
	})
	return kb.EndMain()
}

func emitBatchStoreRows(kb *KernelBuilder, a matVecBatchArgs, accs []uint32, rows uint32) {
	for bi := range uint32(maxKernelBatch) {
		cBi := kb.M.ConstantU32(kb.TU32, bi)
		kb.If(kb.ULt(cBi, a.batch), func() {
			sum := kb.SubgroupFAdd(kb.LoadLocal(kb.TF32, accs[bi]))
			kb.If(kb.IEq(a.lane, kb.C0), func() {
				kb.StoreF32(a.yF32, kb.IAdd(kb.IMul(cBi, rows), a.row), sum)
			})
		})
	}
}

type batchAccumReq struct {
	a      matVecBatchArgs
	accs   []uint32
	w0, w1 [4]uint32
	colsV4 uint32
	xwBase uint32
	hiOff  uint32
}

func emitBatchAccumWord(kb *KernelBuilder, r batchAccumReq) {
	cHi := kb.M.ConstantU32(kb.TU32, r.hiOff)
	for bi := range uint32(maxKernelBatch) {
		cBi := kb.M.ConstantU32(kb.TU32, bi)
		kb.If(kb.ULt(cBi, r.a.batch), func() {
			xb := kb.IAdd(kb.IMul(cBi, r.colsV4), r.xwBase)
			xv0 := kb.LoadVec4F32(r.a.xBuf, xb)
			xv1 := kb.LoadVec4F32(r.a.xBuf, kb.IAdd(xb, cHi))
			cur := kb.LoadLocal(kb.TF32, r.accs[bi])
			for k := range uint32(4) {
				cur = kb.FMA(r.w0[k], kb.Extract(kb.TF32, xv0, k), cur)
				cur = kb.FMA(r.w1[k], kb.Extract(kb.TF32, xv1, k), cur)
			}
			kb.StoreLocal(r.accs[bi], cur)
		})
	}
}

func emitMatVecQ4KBatchSoARow(kb *KernelBuilder, bufs q4kSoABufs, a matVecBatchArgs, rows uint32) {
	c0F := kb.M.ConstantU32(kb.TU32, 0x0F)
	c24 := kb.M.ConstantU32(kb.TU32, 24)
	c6 := kb.M.ConstantU32(kb.TU32, 6)
	shifts := []uint32{kb.C0, kb.C8, kb.C16, c24}

	nBlocks := kb.Shr(a.cols, kb.C8)
	colsV4 := kb.Shr(a.cols, kb.C2)
	rowBlk := kb.IMul(a.row, nBlocks)
	bLane := kb.Shr(a.lane, kb.C3)
	lane8 := kb.BitAnd(a.lane, kb.C7)
	g := kb.Shr(lane8, kb.C1)
	half32 := kb.BitAnd(lane8, kb.C1)
	xOff := kb.IAdd(kb.Shl(g, kb.C4), kb.Shl(half32, kb.C2))

	accs := make([]uint32, maxKernelBatch)
	for bi := range maxKernelBatch {
		accs[bi] = kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(accs[bi], kb.CF0)
	}

	dctx := q4kSoADotCtx{shifts: shifts, c0F: c0F}
	nFull := kb.BitAnd(nBlocks, kb.M.ConstantU32(kb.TU32, ^uint32(3)))
	rem := kb.BitAnd(nBlocks, kb.C3)
	accumBlk := func(b uint32) {
		p := loadQ4KSoARowUnchecked(kb, bufs, rowBlk, b, lane8, g)
		xBase := kb.IAdd(kb.Shl(b, c6), xOff)
		for w := range uint32(4) {
			w0s, w1s := dequantQ4KSoAWordPair(kb, dctx, p, w)
			emitBatchAccumWord(kb, batchAccumReq{
				a: a, accs: accs, w0: w0s, w1: w1s,
				colsV4: colsV4, xwBase: kb.IAdd(xBase, kb.M.ConstantU32(kb.TU32, w)), hiOff: 8,
			})
		}
	}
	kb.ForU32DontUnroll(kb.C0, nFull, kb.C4, func(b0 uint32) {
		accumBlk(kb.IAdd(b0, bLane))
	})
	kb.If(kb.INe(rem, kb.C0), func() {
		b := kb.IAdd(nFull, bLane)
		kb.If(kb.ULt(b, nBlocks), func() {
			accumBlk(b)
		})
	})
	emitBatchStoreRows(kb, a, accs, rows)
}

// BuildMatVecQ6KBatch computes y[b, row] = dot(W[row], x[b]) for SoA Q6_K weight matrix W [Rows, Cols]
// and up to 8 batch vectors using 8 lanes/block (4 blocks/wave) and 128-bit LoadVec4U32NT.
// Dispatch: gx = (Rows+3)/4, gy = 1, gz = 1, local_size_x = 128.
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
	row := kb.IAdd(kb.Shl(kb.WGIdX(), kb.C2), wave)

	kb.If(kb.ULt(row, rows), func() {
		emitMatVecQ6KBatchSoARow(kb, bufs, matVecBatchArgs{xBuf: xV4, yF32: yF32, row: row, cols: cols, batch: batch, lane: lane}, rows)
	})
	return kb.EndMain()
}

func emitMatVecQ6KBatchSoARow(kb *KernelBuilder, bufs q6kSoABufs, a matVecBatchArgs, rows uint32) {
	c0F := kb.M.ConstantU32(kb.TU32, 0x0F)
	c24 := kb.M.ConstantU32(kb.TU32, 24)
	c32 := kb.M.ConstantU32(kb.TU32, 32)
	c6 := kb.M.ConstantU32(kb.TU32, 6)
	shifts := []uint32{kb.C0, kb.C8, kb.C16, c24}

	nBlocks := kb.Shr(a.cols, kb.C8)
	colsV4 := kb.Shr(a.cols, kb.C2)
	rowBlk := kb.IMul(a.row, nBlocks)
	bLane := kb.Shr(a.lane, kb.C3)
	li := decodeQ6KSoALane(kb, a.lane)
	xOff := kb.IAdd(kb.Shl(li.h, kb.C5), kb.IAdd(kb.Shl(li.sub, kb.C3), kb.Shl(li.q, kb.C2)))

	accs := make([]uint32, maxKernelBatch)
	for bi := range maxKernelBatch {
		accs[bi] = kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(accs[bi], kb.CF0)
	}

	nFull := kb.BitAnd(nBlocks, kb.M.ConstantU32(kb.TU32, ^uint32(3)))
	rem := kb.BitAnd(nBlocks, kb.C3)
	accumBlk := func(b uint32) {
		p := loadQ6KSoARowUnchecked(kb, bufs, rowBlk, b, li)
		xBase := kb.IAdd(kb.Shl(b, c6), xOff)
		for w := range uint32(4) {
			qlW := kb.Extract(kb.TU32, p.qlV4, w)
			qhW := kb.Extract(kb.TU32, p.qhV4, w)
			var wLo, wHi [4]uint32
			for k := range uint32(4) {
				qlB := kb.Shr(qlW, shifts[k])
				qhB := kb.Shr(qhW, shifts[k])
				qLo := kb.S32ToF32(kb.ISub(kb.BitOr(kb.BitAnd(qlB, c0F), kb.Shl(kb.BitAnd(kb.Shr(qhB, li.qhShiftLo), kb.C3), kb.C4)), c32))
				qHi := kb.S32ToF32(kb.ISub(kb.BitOr(kb.BitAnd(kb.Shr(qlB, kb.C4), c0F), kb.Shl(kb.BitAnd(kb.Shr(qhB, li.qhShiftHi), kb.C3), kb.C4)), c32))
				wLo[k] = kb.FMul(p.dsLo, qLo)
				wHi[k] = kb.FMul(p.dsHi, qHi)
			}
			emitBatchAccumWord(kb, batchAccumReq{
				a: a, accs: accs, w0: wLo, w1: wHi,
				colsV4: colsV4, xwBase: kb.IAdd(xBase, kb.M.ConstantU32(kb.TU32, w)), hiOff: 16,
			})
		}
	}
	kb.ForU32DontUnroll(kb.C0, nFull, kb.C4, func(b0 uint32) {
		accumBlk(kb.IAdd(b0, bLane))
	})
	kb.If(kb.INe(rem, kb.C0), func() {
		b := kb.IAdd(nFull, bLane)
		kb.If(kb.ULt(b, nBlocks), func() {
			accumBlk(b)
		})
	})
	emitBatchStoreRows(kb, a, accs, rows)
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

type batchAccumPairReq struct {
	a            matVecBatchArgs
	gAccs, uAccs []uint32
	g0, g1       [4]uint32
	u0, u1       [4]uint32
	colsV4       uint32
	xwBase       uint32
}

func emitBatchStoreGateUp(kb *KernelBuilder, a matVecBatchArgs, gAccs, uAccs []uint32, dFF uint32) {
	for bi := range uint32(maxKernelBatch) {
		cBi := kb.M.ConstantU32(kb.TU32, bi)
		kb.If(kb.ULt(cBi, a.batch), func() {
			gSum := kb.SubgroupFAdd(kb.LoadLocal(kb.TF32, gAccs[bi]))
			uSum := kb.SubgroupFAdd(kb.LoadLocal(kb.TF32, uAccs[bi]))
			kb.If(kb.IEq(a.lane, kb.C0), func() {
				silu := kb.FMul(gSum, kb.Sigmoid(gSum))
				kb.StoreF32(a.yF32, kb.IAdd(kb.IMul(cBi, dFF), a.row), kb.FMul(silu, uSum))
			})
		})
	}
}

func emitBatchAccumPair(kb *KernelBuilder, r batchAccumPairReq) {
	for bi := range uint32(maxKernelBatch) {
		cBi := kb.M.ConstantU32(kb.TU32, bi)
		kb.If(kb.ULt(cBi, r.a.batch), func() {
			xb := kb.IAdd(kb.IMul(cBi, r.colsV4), r.xwBase)
			xv0 := kb.LoadVec4F32(r.a.xBuf, xb)
			xv1 := kb.LoadVec4F32(r.a.xBuf, kb.IAdd(xb, kb.C8))
			gCur := kb.LoadLocal(kb.TF32, r.gAccs[bi])
			uCur := kb.LoadLocal(kb.TF32, r.uAccs[bi])
			for k := range uint32(4) {
				x0 := kb.Extract(kb.TF32, xv0, k)
				x1 := kb.Extract(kb.TF32, xv1, k)
				gCur = kb.FMA(r.g0[k], x0, gCur)
				gCur = kb.FMA(r.g1[k], x1, gCur)
				uCur = kb.FMA(r.u0[k], x0, uCur)
				uCur = kb.FMA(r.u1[k], x1, uCur)
			}
			kb.StoreLocal(r.gAccs[bi], gCur)
			kb.StoreLocal(r.uAccs[bi], uCur)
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

func emitBatchAccumTailPair(kb *KernelBuilder, r batchAccumPairReq, isUp uint32) {
	for bi := range uint32(maxKernelBatch) {
		cBi := kb.M.ConstantU32(kb.TU32, bi)
		kb.If(kb.ULt(cBi, r.a.batch), func() {
			xb := kb.IAdd(kb.IMul(cBi, r.colsV4), r.xwBase)
			xv0 := kb.LoadVec4F32(r.a.xBuf, xb)
			xv1 := kb.LoadVec4F32(r.a.xBuf, kb.IAdd(xb, kb.C8))
			part := kb.CF0
			for k := range uint32(4) {
				part = kb.FMA(r.g0[k], kb.Extract(kb.TF32, xv0, k), part)
				part = kb.FMA(r.g1[k], kb.Extract(kb.TF32, xv1, k), part)
			}
			kb.StoreLocal(r.gAccs[bi], kb.FAdd(kb.LoadLocal(kb.TF32, r.gAccs[bi]), kb.Select(kb.TF32, isUp, kb.CF0, part)))
			kb.StoreLocal(r.uAccs[bi], kb.FAdd(kb.LoadLocal(kb.TF32, r.uAccs[bi]), kb.Select(kb.TF32, isUp, part, kb.CF0)))
		})
	}
}

func emitGateUpSwiGLUQ4KBatchSoARow(kb *KernelBuilder, bufs q4kSoABufs, a matVecBatchArgs, dFF uint32) {
	c24 := kb.M.ConstantU32(kb.TU32, 24)
	c6 := kb.M.ConstantU32(kb.TU32, 6)
	dctx := q4kSoADotCtx{shifts: []uint32{kb.C0, kb.C8, kb.C16, c24}, c0F: kb.M.ConstantU32(kb.TU32, 0x0F)}

	nBlocks := kb.Shr(a.cols, kb.C8)
	colsV4 := kb.Shr(a.cols, kb.C2)
	gBlk := kb.IMul(a.row, nBlocks)
	uBlk := kb.IMul(kb.IAdd(a.row, dFF), nBlocks)
	bLane := kb.Shr(a.lane, kb.C3)
	lane8 := kb.BitAnd(a.lane, kb.C7)
	g := kb.Shr(lane8, kb.C1)
	half32 := kb.BitAnd(lane8, kb.C1)
	xOff := kb.IAdd(kb.Shl(g, kb.C4), kb.Shl(half32, kb.C2))

	gAccs := make([]uint32, maxKernelBatch)
	uAccs := make([]uint32, maxKernelBatch)
	for bi := range maxKernelBatch {
		gAccs[bi] = kb.DeclareLocal(kb.TF32)
		uAccs[bi] = kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(gAccs[bi], kb.CF0)
		kb.StoreLocal(uAccs[bi], kb.CF0)
	}

	nFull := kb.BitAnd(nBlocks, kb.M.ConstantU32(kb.TU32, ^uint32(3)))
	rem := kb.BitAnd(nBlocks, kb.C3)
	accumPair := func(b uint32) {
		pg := loadQ4KSoARowUnchecked(kb, bufs, gBlk, b, lane8, g)
		pu := loadQ4KSoARowUnchecked(kb, bufs, uBlk, b, lane8, g)
		xBase := kb.IAdd(kb.Shl(b, c6), xOff)
		for w := range uint32(4) {
			g0, g1 := dequantQ4KSoAWordPair(kb, dctx, pg, w)
			u0, u1 := dequantQ4KSoAWordPair(kb, dctx, pu, w)
			emitBatchAccumPair(kb, batchAccumPairReq{
				a: a, gAccs: gAccs, uAccs: uAccs, g0: g0, g1: g1, u0: u0, u1: u1,
				colsV4: colsV4, xwBase: kb.IAdd(xBase, kb.M.ConstantU32(kb.TU32, w)),
			})
		}
	}
	kb.ForU32DontUnroll(kb.C0, nFull, kb.C4, func(b0 uint32) {
		accumPair(kb.IAdd(b0, bLane))
	})
	kb.If(kb.INe(rem, kb.C0), func() {
		kb.If(kb.IEq(rem, kb.C2), func() {
			isUp := kb.UGe(bLane, kb.C2)
			bTail := kb.IAdd(nFull, kb.BitAnd(bLane, kb.C1))
			rBlk := kb.Select(kb.TU32, isUp, uBlk, gBlk)
			p := loadQ4KSoARowUnchecked(kb, bufs, rBlk, bTail, lane8, g)
			xBase := kb.IAdd(kb.Shl(bTail, c6), xOff)
			for w := range uint32(4) {
				w0, w1 := dequantQ4KSoAWordPair(kb, dctx, p, w)
				emitBatchAccumTailPair(kb, batchAccumPairReq{
					a: a, gAccs: gAccs, uAccs: uAccs, g0: w0, g1: w1,
					colsV4: colsV4, xwBase: kb.IAdd(xBase, kb.M.ConstantU32(kb.TU32, w)),
				}, isUp)
			}
		})
		kb.If(kb.INe(rem, kb.C2), func() {
			b := kb.IAdd(nFull, bLane)
			kb.If(kb.ULt(b, nBlocks), func() {
				accumPair(b)
			})
		})
	})
	emitBatchStoreGateUp(kb, a, gAccs, uAccs, dFF)
}

// BuildGateUpSwiGLUQ4KBatch computes out[b, r] = silu(dot(W[r], x[b])) * dot(W[r+DFF], x[b])
// for non-interleaved SoA Q4_K weight matrix W [2*DFF, Cols] and up to 8 batch vectors.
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
		emitGateUpSwiGLUQ4KBatchSoARow(kb, bufs, matVecBatchArgs{
			xBuf: xV4, yF32: outF32, row: row, cols: cols, batch: batch, lane: lane,
		}, dFF)
	})
	return kb.EndMain()
}
