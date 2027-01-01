package spirv

// EmbedQ4KBatchPC is the push-constant layout for BuildEmbedLookupQ4KBatch (32 bytes).
type EmbedQ4KBatchPC struct {
	AddrW    uint64
	AddrOut  uint64
	AddrMeta uint64
	Cols     uint32
	Pad0     uint32
}

// QKNormRoPEKVBatchPC is the push-constant layout for BuildQKNormRoPEKVBatch (88 bytes).
type QKNormRoPEKVBatchPC struct {
	AddrQKV    uint64
	AddrQNorm  uint64
	AddrKNorm  uint64
	AddrCos    uint64
	AddrSin    uint64
	AddrKCache uint64
	AddrVCache uint64
	AddrMeta   uint64
	NHead      uint32
	NHeadKV    uint32
	KVCap      uint32
	SlotStride uint32
	Eps        float32
	Pad0       uint32
}

// AttentionGQABatchPC is the push-constant layout for BuildAttentionGQABatch (64 bytes).
type AttentionGQABatchPC struct {
	AddrQKV    uint64
	AddrKCache uint64
	AddrVCache uint64
	AddrOut    uint64
	AddrMeta   uint64
	NHead      uint32
	NHeadKV    uint32
	KVCap      uint32
	KVWindow   uint32
	SlotStride uint32
	AttnScale  float32
}

// BuildEmbedLookupQ4KBatch dequantizes one Q4_K row per batch element using meta[bi*4+0] as token ID.
// Dispatch: gx = Cols/256, gy = Batch, gz = 1, local_size_x = 128.
func BuildEmbedLookupQ4KBatch() []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}
	offsets := []uint32{0, 8, 16, 24, 28}
	kb := NewKernelBuilder(128, types, offsets, false)
	kb.BeginMain(128)

	wU8 := kb.U64ToBuf(kb.PtrBufU8, kb.LoadPC(0, kb.TU64))
	outF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	meta := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(2, kb.TU64))
	cols := kb.LoadPC(3, kb.TU32)

	c144 := kb.M.ConstantU32(kb.TU32, 144)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c0F := kb.M.ConstantU32(kb.TU32, 0x0F)
	c31 := kb.M.ConstantU32(kb.TU32, 31)

	bi := kb.WGIdY()
	row := kb.LoadU32(meta, kb.IMul(bi, kb.C4))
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

	outBase := kb.IAdd(kb.IMul(bi, cols), kb.IAdd(kb.IMul(blk, c256), kb.IAdd(kb.IMul(g, c64), l)))
	kb.StoreF32(outF32, outBase, kb.FSub(kb.FMul(d0, qLo), min0))
	kb.StoreF32(outF32, kb.IAdd(outBase, kb.C32), kb.FSub(kb.FMul(d1, qHi), min1))
	return kb.EndMain()
}

type normRowArgs struct {
	xF32, base, n, eps, tid uint32
}

func emitWGInvRMSOffset(kb *KernelBuilder, sm normSMEM, a normRowArgs) uint32 {
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	sumSq := kb.DeclareLocal(kb.TF32)
	kb.StoreLocal(sumSq, kb.CF0)
	kb.ForU32DontUnroll(a.tid, a.n, c256, func(i uint32) {
		v := kb.LoadF32(a.xF32, kb.IAdd(a.base, i))
		kb.StoreLocal(sumSq, kb.FMA(v, v, kb.LoadLocal(kb.TF32, sumSq)))
	})
	wSum := kb.SubgroupFAdd(kb.LoadLocal(kb.TF32, sumSq))
	wave := kb.Shr(a.tid, kb.C5)
	lane := kb.SubLane()
	kb.If(kb.IEq(lane, kb.C0), func() {
		kb.StoreSharedF32(sm.smem, sm.ptrElem, wave, wSum)
	})
	kb.WorkgroupBarrier()
	kb.If(kb.IEq(wave, kb.C0), func() {
		v := kb.Select(kb.TF32, kb.ULt(lane, kb.C8), kb.LoadSharedF32(sm.smem, sm.ptrElem, kb.UMin(lane, kb.C7)), kb.CF0)
		tot := kb.SubgroupFAdd(v)
		kb.If(kb.IEq(lane, kb.C0), func() {
			mean := kb.FDiv(tot, kb.U32ToF32(a.n))
			inv := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(mean, a.eps)))
			kb.StoreSharedF32(sm.smem, sm.ptrElem, kb.C0, inv)
		})
	})
	kb.WorkgroupBarrier()
	return kb.LoadSharedF32(sm.smem, sm.ptrElem, kb.C0)
}

// BuildRMSNormBatch computes RMSNorm across gy = Batch rows of length N.
// Dispatch: gx = 1, gy = Batch, gz = 1, local_size_x = 256.
func BuildRMSNormBatch() []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeF32}
	offsets := []uint32{0, 8, 16, 24, 28}
	kb := NewKernelBuilder(256, types, offsets, true)
	smem, ptrElem := kb.DeclareWorkgroupF32(8)
	kb.BeginMain(256)

	xF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	wF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	outF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	n := kb.LoadPC(3, kb.TU32)
	eps := kb.LoadPC(4, kb.TF32)
	tid := kb.LocalIdx()
	base := kb.IMul(kb.WGIdY(), n)
	c256 := kb.M.ConstantU32(kb.TU32, 256)

	inv := emitWGInvRMSOffset(kb, normSMEM{smem, ptrElem}, normRowArgs{xF32: xF32, base: base, n: n, eps: eps, tid: tid})
	kb.ForU32DontUnroll(tid, n, c256, func(i uint32) {
		idx := kb.IAdd(base, i)
		xv := kb.LoadF32(xF32, idx)
		wv := kb.LoadF32(wF32, i)
		kb.StoreF32(outF32, idx, kb.FMul(kb.FMul(xv, inv), wv))
	})
	return kb.EndMain()
}

// BuildPostNormAddBatch computes res[b, i] += rmsnorm(x[b])[i] * w[i].
// Dispatch: gx = 1, gy = Batch, gz = 1, local_size_x = 256.
func BuildPostNormAddBatch() []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeF32}
	offsets := []uint32{0, 8, 16, 24, 28}
	kb := NewKernelBuilder(256, types, offsets, true)
	smem, ptrElem := kb.DeclareWorkgroupF32(8)
	kb.BeginMain(256)

	resF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	xF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	wF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	n := kb.LoadPC(3, kb.TU32)
	eps := kb.LoadPC(4, kb.TF32)
	tid := kb.LocalIdx()
	base := kb.IMul(kb.WGIdY(), n)
	c256 := kb.M.ConstantU32(kb.TU32, 256)

	inv := emitWGInvRMSOffset(kb, normSMEM{smem, ptrElem}, normRowArgs{xF32: xF32, base: base, n: n, eps: eps, tid: tid})
	kb.ForU32DontUnroll(tid, n, c256, func(i uint32) {
		idx := kb.IAdd(base, i)
		rv := kb.LoadF32(resF32, idx)
		xv := kb.LoadF32(xF32, idx)
		wv := kb.LoadF32(wF32, i)
		kb.StoreF32(resF32, idx, kb.FMA(kb.FMul(xv, inv), wv, rv))
	})
	return kb.EndMain()
}

// BuildQKNormRoPEKVBatch applies per-head RMSNorm + RoPE and writes K/V into each slot's KV ring.
// Dispatch: gx = NHead + NHeadKV, gy = Batch, gz = 1, local_size_x = 32.
func BuildQKNormRoPEKVBatch() []uint32 {
	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeF32, PCTypeU32,
	}
	offsets := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 68, 72, 76, 80, 84}
	kb := NewKernelBuilder(32, types, offsets, true)
	kb.BeginMain(32)

	qkv := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	qNorm := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	kNorm := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	cosBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
	sinBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(4, kb.TU64))
	kCache := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(5, kb.TU64))
	vCache := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(6, kb.TU64))
	meta := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(7, kb.TU64))
	nHead := kb.LoadPC(8, kb.TU32)
	nHeadKV := kb.LoadPC(9, kb.TU32)
	kvCap := kb.LoadPC(10, kb.TU32)
	slotStride := kb.LoadPC(11, kb.TU32)
	eps := kb.LoadPC(12, kb.TF32)

	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c96 := kb.M.ConstantU32(kb.TU32, 96)
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	wg := kb.WGIdX()
	bi := kb.WGIdY()
	lane := kb.SubLane()

	metaBase := kb.IMul(bi, kb.C4)
	pos := kb.LoadU32(meta, kb.IAdd(metaBase, kb.C1))
	slotIdx := kb.LoadU32(meta, kb.IAdd(metaBase, kb.C2))
	kvSlot := kb.UMod(pos, kvCap)
	qDim := kb.IMul(nHead, c128)
	kvDim := kb.IMul(nHeadKV, c128)
	qkvRowBase := kb.IMul(bi, kb.IAdd(qDim, kb.Shl(kvDim, kb.C1)))

	kb.If(kb.ULt(wg, nHead), func() {
		base := kb.IAdd(qkvRowBase, kb.IMul(wg, c128))
		emitHeadNormRoPEStore(kb, qkNormArgs{
			srcBuf: qkv, wBuf: qNorm, cosBuf: cosBuf, sinBuf: sinBuf, dstBuf: qkv,
			srcBase: base, dstBase: base, pos: pos, eps: eps, lane: lane,
		})
	})
	kb.If(kb.UGe(wg, nHead), func() {
		hk := kb.ISub(wg, nHead)
		kSrc := kb.IAdd(qkvRowBase, kb.IAdd(qDim, kb.IMul(hk, c128)))
		vSrc := kb.IAdd(kSrc, kvDim)
		slotBase := kb.IMul(slotIdx, slotStride)
		dstBase := kb.IAdd(slotBase, kb.IAdd(kb.IMul(kvSlot, kvDim), kb.IMul(hk, c128)))
		emitHeadNormRoPEStore(kb, qkNormArgs{
			srcBuf: qkv, wBuf: kNorm, cosBuf: cosBuf, sinBuf: sinBuf, dstBuf: kCache,
			srcBase: kSrc, dstBase: dstBase, pos: pos, eps: eps, lane: lane,
		})
		for _, off := range []uint32{kb.C0, kb.C32, c64, c96} {
			idx := kb.IAdd(lane, off)
			kb.StoreF32(vCache, kb.IAdd(dstBase, idx), kb.LoadF32(qkv, kb.IAdd(vSrc, idx)))
		}
	})
	return kb.EndMain()
}

type attnBatchCtx struct {
	qkv, kCache, vCache, outBuf uint32
	nHead, nHeadKV, kvCap       uint32
	kvWindow, slotStride        uint32
	pos, slotIdx, bi, attnScale uint32
}

func emitAttentionGQABatchWave(kb *KernelBuilder, a attnBatchCtx) {
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c96 := kb.M.ConstantU32(kb.TU32, 96)
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	cNegInf := kb.M.ConstantF32(kb.TF32, -3.4028234e+38)

	h := kb.WGIdX()
	lane := kb.SubLane()
	hk := kb.UDiv(h, kb.UDiv(a.nHead, a.nHeadKV))
	qDim := kb.IMul(a.nHead, c128)
	kvDim := kb.IMul(a.nHeadKV, c128)
	qkvRowBase := kb.IMul(a.bi, kb.IAdd(qDim, kb.Shl(kvDim, kb.C1)))
	qBase := kb.IAdd(qkvRowBase, kb.IMul(h, c128))
	outBase := kb.IAdd(kb.IMul(a.bi, qDim), kb.IMul(h, c128))
	slotBase := kb.IAdd(kb.IMul(a.slotIdx, a.slotStride), kb.IMul(hk, c128))

	tEnd := kb.IAdd(a.pos, kb.C1)
	useWin := kb.BinOp(OpLogicalAnd, kb.TBool, kb.UGt(a.kvWindow, kb.C0), kb.UGt(tEnd, a.kvWindow))
	tStart := kb.Select(kb.TU32, useWin, kb.ISub(tEnd, a.kvWindow), kb.C0)

	i0, i1, i2, i3 := lane, kb.IAdd(lane, kb.C32), kb.IAdd(lane, c64), kb.IAdd(lane, c96)
	q0 := kb.LoadF32(a.qkv, kb.IAdd(qBase, i0))
	q1 := kb.LoadF32(a.qkv, kb.IAdd(qBase, i1))
	q2 := kb.LoadF32(a.qkv, kb.IAdd(qBase, i2))
	q3 := kb.LoadF32(a.qkv, kb.IAdd(qBase, i3))

	mVar := kb.DeclareLocal(kb.TF32)
	lVar := kb.DeclareLocal(kb.TF32)
	o0 := kb.DeclareLocal(kb.TF32)
	o1 := kb.DeclareLocal(kb.TF32)
	o2 := kb.DeclareLocal(kb.TF32)
	o3 := kb.DeclareLocal(kb.TF32)
	kb.StoreLocal(mVar, cNegInf)
	kb.StoreLocal(lVar, kb.CF0)
	kb.StoreLocal(o0, kb.CF0)
	kb.StoreLocal(o1, kb.CF0)
	kb.StoreLocal(o2, kb.CF0)
	kb.StoreLocal(o3, kb.CF0)

	kb.ForU32DontUnroll(tStart, tEnd, kb.C1, func(t uint32) {
		slot := kb.UMod(t, a.kvCap)
		kvBase := kb.IAdd(slotBase, kb.IMul(slot, kvDim))
		k0 := kb.LoadF32(a.kCache, kb.IAdd(kvBase, i0))
		k1 := kb.LoadF32(a.kCache, kb.IAdd(kvBase, i1))
		k2 := kb.LoadF32(a.kCache, kb.IAdd(kvBase, i2))
		k3 := kb.LoadF32(a.kCache, kb.IAdd(kvBase, i3))
		dot := kb.FMA(q0, k0, kb.FMA(q1, k1, kb.FMA(q2, k2, kb.FMul(q3, k3))))
		sc := kb.FMul(kb.SubgroupFAdd(dot), a.attnScale)

		mOld := kb.LoadLocal(kb.TF32, mVar)
		mNew := kb.FMax(mOld, sc)
		corr := kb.Exp(kb.FSub(mOld, mNew))
		p := kb.Exp(kb.FSub(sc, mNew))
		kb.StoreLocal(mVar, mNew)
		kb.StoreLocal(lVar, kb.FMA(kb.LoadLocal(kb.TF32, lVar), corr, p))

		v0 := kb.LoadF32(a.vCache, kb.IAdd(kvBase, i0))
		v1 := kb.LoadF32(a.vCache, kb.IAdd(kvBase, i1))
		v2 := kb.LoadF32(a.vCache, kb.IAdd(kvBase, i2))
		v3 := kb.LoadF32(a.vCache, kb.IAdd(kvBase, i3))
		kb.StoreLocal(o0, kb.FMA(kb.LoadLocal(kb.TF32, o0), corr, kb.FMul(p, v0)))
		kb.StoreLocal(o1, kb.FMA(kb.LoadLocal(kb.TF32, o1), corr, kb.FMul(p, v1)))
		kb.StoreLocal(o2, kb.FMA(kb.LoadLocal(kb.TF32, o2), corr, kb.FMul(p, v2)))
		kb.StoreLocal(o3, kb.FMA(kb.LoadLocal(kb.TF32, o3), corr, kb.FMul(p, v3)))
	})

	inv := kb.FDiv(kb.CF1, kb.LoadLocal(kb.TF32, lVar))
	kb.StoreF32(a.outBuf, kb.IAdd(outBase, i0), kb.FMul(kb.LoadLocal(kb.TF32, o0), inv))
	kb.StoreF32(a.outBuf, kb.IAdd(outBase, i1), kb.FMul(kb.LoadLocal(kb.TF32, o1), inv))
	kb.StoreF32(a.outBuf, kb.IAdd(outBase, i2), kb.FMul(kb.LoadLocal(kb.TF32, o2), inv))
	kb.StoreF32(a.outBuf, kb.IAdd(outBase, i3), kb.FMul(kb.LoadLocal(kb.TF32, o3), inv))
}

// BuildAttentionGQABatch computes GQA online-softmax attention across gy = Batch independent slots.
// Dispatch: gx = NHead, gy = Batch, gz = 1, local_size_x = 32.
func BuildAttentionGQABatch() []uint32 {
	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeF32,
	}
	offsets := []uint32{0, 8, 16, 24, 32, 40, 44, 48, 52, 56, 60}
	kb := NewKernelBuilder(32, types, offsets, true)
	kb.BeginMain(32)

	qkv := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	kCache := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	vCache := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	outBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
	meta := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(4, kb.TU64))
	nHead := kb.LoadPC(5, kb.TU32)
	nHeadKV := kb.LoadPC(6, kb.TU32)
	kvCap := kb.LoadPC(7, kb.TU32)
	kvWindow := kb.LoadPC(8, kb.TU32)
	slotStride := kb.LoadPC(9, kb.TU32)
	attnScale := kb.LoadPC(10, kb.TF32)

	bi := kb.WGIdY()
	metaBase := kb.IMul(bi, kb.C4)
	pos := kb.LoadU32(meta, kb.IAdd(metaBase, kb.C1))
	slotIdx := kb.LoadU32(meta, kb.IAdd(metaBase, kb.C2))

	emitAttentionGQABatchWave(kb, attnBatchCtx{
		qkv: qkv, kCache: kCache, vCache: vCache, outBuf: outBuf,
		nHead: nHead, nHeadKV: nHeadKV, kvCap: kvCap,
		kvWindow: kvWindow, slotStride: slotStride,
		pos: pos, slotIdx: slotIdx, bi: bi, attnScale: attnScale,
	})
	return kb.EndMain()
}

// BuildSwiGLUBatch computes out[b, i] = silu(gu[b, i]) * gu[b, i+N].
// Dispatch: gx = (N+255)/256, gy = Batch, gz = 1, local_size_x = 256.
func BuildSwiGLUBatch() []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}
	offsets := []uint32{0, 8, 16, 20}
	kb := NewKernelBuilder(256, types, offsets, false)
	kb.BeginMain(256)

	gu := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	out := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	n := kb.LoadPC(2, kb.TU32)
	gid := kb.GIdX()
	bi := kb.WGIdY()

	kb.If(kb.ULt(gid, n), func() {
		guBase := kb.IMul(bi, kb.Shl(n, kb.C1))
		outBase := kb.IMul(bi, n)
		g := kb.LoadF32(gu, kb.IAdd(guBase, gid))
		u := kb.LoadF32(gu, kb.IAdd(guBase, kb.IAdd(gid, n)))
		silu := kb.FMul(g, kb.Sigmoid(g))
		kb.StoreF32(out, kb.IAdd(outBase, gid), kb.FMul(silu, u))
	})
	return kb.EndMain()
}

// BuildArgmaxStage1Batch reduces logits[b, 0..N) across 256 workgroups per batch element.
// Dispatch: gx = 256, gy = Batch, gz = 1, local_size_x = 256.
func BuildArgmaxStage1Batch() []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}
	offsets := []uint32{0, 8, 16, 24, 28}
	kb := NewKernelBuilder(256, types, offsets, true)
	smemV, ptrV := kb.DeclareWorkgroupF32(8)
	smemI, ptrI := kb.DeclareWorkgroupU32(8)
	kb.BeginMain(256)

	logits := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	vals := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	idxs := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(2, kb.TU64))
	n := kb.LoadPC(3, kb.TU32)

	cNegInf := kb.M.ConstantF32(kb.TF32, -3.4028234e+38)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	cStride := kb.M.ConstantU32(kb.TU32, 256*256)
	tid := kb.LocalIdx()
	wg := kb.WGIdX()
	gid := kb.GIdX()
	bi := kb.WGIdY()
	logBase := kb.IMul(bi, n)
	outBase := kb.IMul(bi, c256)

	bestV := kb.DeclareLocal(kb.TF32)
	bestI := kb.DeclareLocal(kb.TU32)
	kb.StoreLocal(bestV, cNegInf)
	kb.StoreLocal(bestI, kb.C0)

	kb.ForU32DontUnroll(gid, n, cStride, func(i uint32) {
		v := kb.LoadF32(logits, kb.IAdd(logBase, i))
		curV := kb.LoadLocal(kb.TF32, bestV)
		better := kb.FGt(v, curV)
		kb.StoreLocal(bestV, kb.Select(kb.TF32, better, v, curV))
		kb.StoreLocal(bestI, kb.Select(kb.TU32, better, i, kb.LoadLocal(kb.TU32, bestI)))
	})
	gMax, gIdx := emitWGArgmaxReduce(kb, argmaxSMEM{smemV, ptrV, smemI, ptrI}, kb.LoadLocal(kb.TF32, bestV), kb.LoadLocal(kb.TU32, bestI), tid)
	kb.If(kb.IEq(tid, kb.C0), func() {
		slot := kb.IAdd(outBase, wg)
		kb.StoreF32(vals, slot, gMax)
		kb.StoreU32(idxs, slot, gIdx)
	})
	return kb.EndMain()
}

// BuildArgmaxStage2Batch reduces 256 candidates per batch element into out[bi].
// Dispatch: gx = 1, gy = Batch, gz = 1, local_size_x = 256.
func BuildArgmaxStage2Batch() []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}
	offsets := []uint32{0, 8, 16, 24, 28}
	kb := NewKernelBuilder(256, types, offsets, true)
	smemV, ptrV := kb.DeclareWorkgroupF32(8)
	smemI, ptrI := kb.DeclareWorkgroupU32(8)
	kb.BeginMain(256)

	vals := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	idxs := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(1, kb.TU64))
	out := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(2, kb.TU64))
	count := kb.LoadPC(3, kb.TU32)

	cNegInf := kb.M.ConstantF32(kb.TF32, -3.4028234e+38)
	cMaxU32 := kb.M.ConstantU32(kb.TU32, 0xFFFFFFFF)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	tid := kb.LocalIdx()
	bi := kb.WGIdY()
	inBase := kb.IMul(bi, c256)

	inRange := kb.ULt(tid, count)
	slot := kb.IAdd(inBase, kb.UMin(tid, kb.ISub(count, kb.C1)))
	lv := kb.Select(kb.TF32, inRange, kb.LoadF32(vals, slot), cNegInf)
	li := kb.Select(kb.TU32, inRange, kb.LoadU32(idxs, slot), cMaxU32)

	_, gIdx := emitWGArgmaxReduce(kb, argmaxSMEM{smemV, ptrV, smemI, ptrI}, lv, li, tid)
	kb.If(kb.IEq(tid, kb.C0), func() {
		kb.StoreU32(out, bi, gIdx)
	})
	return kb.EndMain()
}
