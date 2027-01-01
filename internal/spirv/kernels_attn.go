package spirv

// QKNormRoPEKVPC is the push-constant layout for BuildQKNormRoPEKV (80 bytes).
type QKNormRoPEKVPC struct {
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
	Eps        float32
}

// AttentionGQAPC is the push-constant layout for BuildAttentionGQA (64 bytes).
type AttentionGQAPC struct {
	AddrQKV    uint64
	AddrKCache uint64
	AddrVCache uint64
	AddrOut    uint64
	AddrMeta   uint64
	NHead      uint32
	NHeadKV    uint32
	KVCap      uint32
	KVWindow   uint32
	AttnScale  float32
	Pad0       uint32
}

type qkNormArgs struct {
	srcBuf, wBuf, cosBuf, sinBuf, dstBuf uint32
	srcBase, dstBase, pos, eps, lane     uint32
	dstF16                               bool
}

func emitHeadNormRoPEStore(kb *KernelBuilder, a qkNormArgs) {
	c64 := kb.M.ConstantU32(kb.TU32, 64)

	idx0 := kb.Shl(a.lane, kb.C1)
	idx1 := kb.IAdd(idx0, kb.C1)
	idx2 := kb.IAdd(idx0, c64)
	idx3 := kb.IAdd(idx1, c64)

	x0 := kb.LoadF32(a.srcBuf, kb.IAdd(a.srcBase, idx0))
	x1 := kb.LoadF32(a.srcBuf, kb.IAdd(a.srcBase, idx1))
	x2 := kb.LoadF32(a.srcBuf, kb.IAdd(a.srcBase, idx2))
	x3 := kb.LoadF32(a.srcBuf, kb.IAdd(a.srcBase, idx3))

	c128 := kb.M.ConstantU32(kb.TU32, 128)
	ss := kb.FMA(x0, x0, kb.FMA(x1, x1, kb.FMA(x2, x2, kb.FMul(x3, x3))))
	tot := kb.SubgroupFAdd(ss)
	inv := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FDiv(tot, kb.U32ToF32(c128)), a.eps)))

	n0 := kb.FMul(kb.FMul(x0, inv), kb.LoadF32(a.wBuf, idx0))
	n1 := kb.FMul(kb.FMul(x1, inv), kb.LoadF32(a.wBuf, idx1))
	n2 := kb.FMul(kb.FMul(x2, inv), kb.LoadF32(a.wBuf, idx2))
	n3 := kb.FMul(kb.FMul(x3, inv), kb.LoadF32(a.wBuf, idx3))

	csBase := kb.IMul(a.pos, c64)
	c0 := kb.LoadF32(a.cosBuf, kb.IAdd(csBase, idx0))
	s0 := kb.LoadF32(a.sinBuf, kb.IAdd(csBase, idx0))
	c1 := kb.LoadF32(a.cosBuf, kb.IAdd(csBase, idx1))
	s1 := kb.LoadF32(a.sinBuf, kb.IAdd(csBase, idx1))

	r0 := kb.FSub(kb.FMul(n0, c0), kb.FMul(n2, s0))
	r2 := kb.FMA(n2, c0, kb.FMul(n0, s0))
	r1 := kb.FSub(kb.FMul(n1, c1), kb.FMul(n3, s1))
	r3 := kb.FMA(n3, c1, kb.FMul(n1, s1))

	if a.dstF16 {
		kb.StoreU32(a.dstBuf, kb.IAdd(a.dstBase, a.lane), kb.PackHalf2x16(r0, r1))
		kb.StoreU32(a.dstBuf, kb.IAdd(a.dstBase, kb.IAdd(kb.C32, a.lane)), kb.PackHalf2x16(r2, r3))
		return
	}
	kb.StoreF32(a.dstBuf, kb.IAdd(a.dstBase, idx0), r0)
	kb.StoreF32(a.dstBuf, kb.IAdd(a.dstBase, idx1), r1)
	kb.StoreF32(a.dstBuf, kb.IAdd(a.dstBase, idx2), r2)
	kb.StoreF32(a.dstBuf, kb.IAdd(a.dstBase, idx3), r3)
}

func emitStoreVCacheF16(kb *KernelBuilder, qkvF32, vCacheU32, vSrc, dstU32, lane uint32) {
	base := kb.IAdd(vSrc, kb.Shl(lane, kb.C2))
	v0 := kb.LoadF32(qkvF32, base)
	v1 := kb.LoadF32(qkvF32, kb.IAdd(base, kb.C1))
	v2 := kb.LoadF32(qkvF32, kb.IAdd(base, kb.C2))
	v3 := kb.LoadF32(qkvF32, kb.IAdd(base, kb.C3))
	out := kb.IAdd(dstU32, kb.Shl(lane, kb.C1))
	kb.StoreU32(vCacheU32, out, kb.PackHalf2x16(v0, v1))
	kb.StoreU32(vCacheU32, kb.IAdd(out, kb.C1), kb.PackHalf2x16(v2, v3))
}

// BuildQKNormRoPEKV applies per-head RMSNorm (head_dim=128) and NeoX RoPE to Q and K,
// reading pos from meta[1], writing rotated FP32 Q in-place and storing FP16 K/V at pos % KVCap.
// Dispatch: gx = NHead + NHeadKV, gy = 1, gz = 1, local_size_x = 32.
func BuildQKNormRoPEKV() []uint32 {
	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeF32,
	}
	offsets := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 68, 72, 76}
	kb := NewKernelBuilder(32, types, offsets, true)
	kb.BeginMain(32)

	qkv := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	qNorm := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	kNorm := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	cosBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
	sinBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(4, kb.TU64))
	kCacheU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(5, kb.TU64))
	vCacheU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(6, kb.TU64))
	meta := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(7, kb.TU64))
	nHead := kb.LoadPC(8, kb.TU32)
	nHeadKV := kb.LoadPC(9, kb.TU32)
	kvCap := kb.LoadPC(10, kb.TU32)
	eps := kb.LoadPC(11, kb.TF32)
	pos := kb.LoadU32(meta, kb.C1)
	kvSlot := kb.UMod(pos, kvCap)

	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	wg := kb.WGIdX()
	lane := kb.SubLane()

	kb.If(kb.ULt(wg, nHead), func() {
		base := kb.IMul(wg, c128)
		emitHeadNormRoPEStore(kb, qkNormArgs{
			srcBuf: qkv, wBuf: qNorm, cosBuf: cosBuf, sinBuf: sinBuf, dstBuf: qkv,
			srcBase: base, dstBase: base, pos: pos, eps: eps, lane: lane,
		})
	})
	kb.If(kb.UGe(wg, nHead), func() {
		hk := kb.ISub(wg, nHead)
		qDim := kb.IMul(nHead, c128)
		kvDim := kb.IMul(nHeadKV, c128)
		kvU32Dim := kb.IMul(nHeadKV, c64)
		kSrc := kb.IAdd(qDim, kb.IMul(hk, c128))
		vSrc := kb.IAdd(kSrc, kvDim)
		dstU32 := kb.IAdd(kb.IMul(kvSlot, kvU32Dim), kb.IMul(hk, c64))
		emitHeadNormRoPEStore(kb, qkNormArgs{
			srcBuf: qkv, wBuf: kNorm, cosBuf: cosBuf, sinBuf: sinBuf, dstBuf: kCacheU32,
			srcBase: kSrc, dstBase: dstU32, pos: pos, eps: eps, lane: lane, dstF16: true,
		})
		emitStoreVCacheF16(kb, qkv, vCacheU32, vSrc, dstU32, lane)
	})
	return kb.EndMain()
}

// BuildAttentionGQA computes single-query GQA online-softmax attention (head_dim=128)
// reading pos from meta[1] and using 32 Wave32 subgroups (Flash-Decoding) over 64-bit FP16 KV loads.
// Dispatch: gx = NHead, gy = 1, gz = 1, local_size_x = 1024.
func BuildAttentionGQA() []uint32 {
	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeF32, PCTypeU32,
	}
	offsets := []uint32{0, 8, 16, 24, 32, 40, 44, 48, 52, 56, 60}
	kb := NewKernelBuilder(1024, types, offsets, true)
	smM, pM := kb.DeclareWorkgroupF32(32)
	smL, pL := kb.DeclareWorkgroupF32(32)
	smO, pO := kb.DeclareWorkgroupF32(32 * 128)
	kb.BeginMain(1024)

	qkv := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(0, kb.TU64))
	kCacheU64 := kb.U64ToBuf(kb.PtrBufU64, kb.LoadPC(1, kb.TU64))
	vCacheU64 := kb.U64ToBuf(kb.PtrBufU64, kb.LoadPC(2, kb.TU64))
	outBuf := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(3, kb.TU64))
	meta := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(4, kb.TU64))
	nHead := kb.LoadPC(5, kb.TU32)
	nHeadKV := kb.LoadPC(6, kb.TU32)
	kvCap := kb.LoadPC(7, kb.TU32)
	kvWindow := kb.LoadPC(8, kb.TU32)
	attnScale := kb.LoadPC(9, kb.TF32)
	pos := kb.LoadU32(meta, kb.C1)
	tEnd := kb.IAdd(pos, kb.C1)
	useWin := kb.BinOp(OpLogicalAnd, kb.TBool, kb.UGt(kvWindow, kb.C0), kb.UGt(tEnd, kvWindow))
	tStart := kb.Select(kb.TU32, useWin, kb.ISub(tEnd, kvWindow), kb.C0)

	emitAttentionGQAFast(kb, attnSMEM{smM, pM, smL, pL, smO, pO}, attnCtx{
		qkv: qkv, kCache: kCacheU64, vCache: vCacheU64, outBuf: outBuf,
		nHead: nHead, nHeadKV: nHeadKV, pos: pos, kvCap: kvCap,
		tStart: tStart, attnScale: attnScale,
	})
	return kb.EndMain()
}

type attnSMEM struct {
	smM, pM, smL, pL, smO, pO uint32
}

type attnCtx struct {
	qkv, kCache, vCache, outBuf uint32
	nHead, nHeadKV, pos, kvCap  uint32
	tStart, attnScale           uint32
}

func emitAttnMergeWavesN(kb *KernelBuilder, sm attnSMEM, outBuf, outV4Base, lane uint32, nWaves uint32) {
	cNegInf := kb.M.ConstantF32(kb.TF32, -3.4028234e+38)
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	o0 := kb.DeclareLocal(kb.TF32)
	o1 := kb.DeclareLocal(kb.TF32)
	o2 := kb.DeclareLocal(kb.TF32)
	o3 := kb.DeclareLocal(kb.TF32)
	lSum := kb.DeclareLocal(kb.TF32)
	mMax := kb.DeclareLocal(kb.TF32)
	kb.StoreLocal(mMax, cNegInf)
	for w := range nWaves {
		cw := kb.M.ConstantU32(kb.TU32, w)
		lw := kb.LoadSharedF32(sm.smL, sm.pL, cw)
		mw := kb.LoadSharedF32(sm.smM, sm.pM, cw)
		curM := kb.LoadLocal(kb.TF32, mMax)
		kb.StoreLocal(mMax, kb.Select(kb.TF32, kb.FGt(lw, kb.CF0), kb.FMax(curM, mw), curM))
	}
	gm := kb.LoadLocal(kb.TF32, mMax)
	kb.StoreLocal(lSum, kb.CF0)
	kb.StoreLocal(o0, kb.CF0)
	kb.StoreLocal(o1, kb.CF0)
	kb.StoreLocal(o2, kb.CF0)
	kb.StoreLocal(o3, kb.CF0)
	lBase := kb.Shl(lane, kb.C2)
	for w := range nWaves {
		cw := kb.M.ConstantU32(kb.TU32, w)
		lw := kb.LoadSharedF32(sm.smL, sm.pL, cw)
		mw := kb.LoadSharedF32(sm.smM, sm.pM, cw)
		kb.If(kb.FGt(lw, kb.CF0), func() {
			sc := kb.Exp(kb.FSub(mw, gm))
			kb.StoreLocal(lSum, kb.FMA(lw, sc, kb.LoadLocal(kb.TF32, lSum)))
			wb := kb.IAdd(kb.IMul(cw, c128), lBase)
			kb.StoreLocal(o0, kb.FMA(kb.LoadSharedF32(sm.smO, sm.pO, wb), sc, kb.LoadLocal(kb.TF32, o0)))
			kb.StoreLocal(o1, kb.FMA(kb.LoadSharedF32(sm.smO, sm.pO, kb.IAdd(wb, kb.C1)), sc, kb.LoadLocal(kb.TF32, o1)))
			kb.StoreLocal(o2, kb.FMA(kb.LoadSharedF32(sm.smO, sm.pO, kb.IAdd(wb, kb.C2)), sc, kb.LoadLocal(kb.TF32, o2)))
			kb.StoreLocal(o3, kb.FMA(kb.LoadSharedF32(sm.smO, sm.pO, kb.IAdd(wb, kb.C3)), sc, kb.LoadLocal(kb.TF32, o3)))
		})
	}
	inv := kb.FDiv(kb.CF1, kb.LoadLocal(kb.TF32, lSum))
	vOut := kb.M.NewID()
	kb.M.Op(OpCompositeConstruct, kb.TVec4F32, vOut,
		kb.FMul(kb.LoadLocal(kb.TF32, o0), inv),
		kb.FMul(kb.LoadLocal(kb.TF32, o1), inv),
		kb.FMul(kb.LoadLocal(kb.TF32, o2), inv),
		kb.FMul(kb.LoadLocal(kb.TF32, o3), inv))
	kb.StoreVec4F32(outBuf, kb.IAdd(outV4Base, lane), vOut)
}

type attnLoopRange struct {
	qV4Base, hkV4Off, kvV4Dim, tEnd uint32
}

func emitAttnFlashDecodeLoopN(kb *KernelBuilder, sm attnSMEM, a attnCtx, r attnLoopRange, nWaves uint32) {
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	cNegInf := kb.M.ConstantF32(kb.TF32, -3.4028234e+38)
	tid := kb.LocalIdx()
	wave := kb.Shr(tid, kb.C5)
	lane := kb.SubLane()

	qv := kb.LoadVec4F32(a.qkv, kb.IAdd(r.qV4Base, lane))
	q0 := kb.Extract(kb.TF32, qv, 0)
	q1 := kb.Extract(kb.TF32, qv, 1)
	q2 := kb.Extract(kb.TF32, qv, 2)
	q3 := kb.Extract(kb.TF32, qv, 3)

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

	c32U64 := kb.M.ConstantU64(kb.TU64, 32)
	cStep := kb.M.ConstantU32(kb.TU32, nWaves)
	wStart := kb.IAdd(a.tStart, wave)
	kb.ForU32DontUnroll(wStart, r.tEnd, cStep, func(t uint32) {
		slot := kb.UMod(t, a.kvCap)
		kvIdx := kb.IAdd(kb.IAdd(kb.IMul(slot, r.kvV4Dim), r.hkV4Off), lane)
		k64 := kb.LoadU64(a.kCache, kvIdx)
		k0, k1 := unpackHalf2F32(kb, kb.U64ToU32(k64))
		k2, k3 := unpackHalf2F32(kb, kb.U64ToU32(kb.ShrU64(k64, c32U64)))
		dot := kb.FMA(q0, k0, kb.FMA(q1, k1, kb.FMA(q2, k2, kb.FMul(q3, k3))))
		sc := kb.FMul(kb.SubgroupFAdd(dot), a.attnScale)

		mOld := kb.LoadLocal(kb.TF32, mVar)
		mNew := kb.FMax(mOld, sc)
		corr := kb.Exp(kb.FSub(mOld, mNew))
		p := kb.Exp(kb.FSub(sc, mNew))
		kb.StoreLocal(mVar, mNew)
		kb.StoreLocal(lVar, kb.FMA(kb.LoadLocal(kb.TF32, lVar), corr, p))

		v64 := kb.LoadU64(a.vCache, kvIdx)
		v0, v1 := unpackHalf2F32(kb, kb.U64ToU32(v64))
		v2, v3 := unpackHalf2F32(kb, kb.U64ToU32(kb.ShrU64(v64, c32U64)))
		kb.StoreLocal(o0, kb.FMA(kb.LoadLocal(kb.TF32, o0), corr, kb.FMul(p, v0)))
		kb.StoreLocal(o1, kb.FMA(kb.LoadLocal(kb.TF32, o1), corr, kb.FMul(p, v1)))
		kb.StoreLocal(o2, kb.FMA(kb.LoadLocal(kb.TF32, o2), corr, kb.FMul(p, v2)))
		kb.StoreLocal(o3, kb.FMA(kb.LoadLocal(kb.TF32, o3), corr, kb.FMul(p, v3)))
	})

	kb.If(kb.IEq(lane, kb.C0), func() {
		kb.StoreSharedF32(sm.smM, sm.pM, wave, kb.LoadLocal(kb.TF32, mVar))
		kb.StoreSharedF32(sm.smL, sm.pL, wave, kb.LoadLocal(kb.TF32, lVar))
	})
	wb := kb.IAdd(kb.IMul(wave, c128), kb.Shl(lane, kb.C2))
	kb.StoreSharedF32(sm.smO, sm.pO, wb, kb.LoadLocal(kb.TF32, o0))
	kb.StoreSharedF32(sm.smO, sm.pO, kb.IAdd(wb, kb.C1), kb.LoadLocal(kb.TF32, o1))
	kb.StoreSharedF32(sm.smO, sm.pO, kb.IAdd(wb, kb.C2), kb.LoadLocal(kb.TF32, o2))
	kb.StoreSharedF32(sm.smO, sm.pO, kb.IAdd(wb, kb.C3), kb.LoadLocal(kb.TF32, o3))
	kb.WorkgroupBarrier()
}

func emitAttentionGQAFast(kb *KernelBuilder, sm attnSMEM, a attnCtx) {
	h := kb.WGIdX()
	lane := kb.SubLane()
	wave := kb.Shr(kb.LocalIdx(), kb.C5)
	hk := kb.UDiv(h, kb.UDiv(a.nHead, a.nHeadKV))
	kvU64Dim := kb.IMul(a.nHeadKV, kb.C32)
	qV4Base := kb.IMul(h, kb.C32)
	hkU64Off := kb.IMul(hk, kb.C32)
	tEnd := kb.IAdd(a.pos, kb.C1)

	emitAttnFlashDecodeLoopN(kb, sm, a, attnLoopRange{qV4Base: qV4Base, hkV4Off: hkU64Off, kvV4Dim: kvU64Dim, tEnd: tEnd}, 32)
	kb.If(kb.IEq(wave, kb.C0), func() {
		emitAttnMergeWavesN(kb, sm, a.outBuf, qV4Base, lane, 32)
	})
}
