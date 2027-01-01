package spirv

// QKNormRoPEKVPC is the push-constant layout for BuildQKNormRoPEKV (64 bytes).
type QKNormRoPEKVPC struct {
	AddrQKV    uint64
	AddrQNorm  uint64
	AddrKNorm  uint64
	AddrCos    uint64
	AddrSin    uint64
	AddrKCache uint64
	AddrVCache uint64
	NHead      uint32
	NHeadKV    uint32
	Pos        uint32
	KVSlot     uint32
	Eps        float32
}

// AttentionGQAPC is the push-constant layout for BuildAttentionGQA (48 bytes).
type AttentionGQAPC struct {
	AddrQKV    uint64
	AddrKCache uint64
	AddrVCache uint64
	AddrOut    uint64
	NHead      uint32
	NHeadKV    uint32
	Pos        uint32
	KVCap      uint32
	TStart     uint32
	AttnScale  float32
}

type qkNormArgs struct {
	srcBuf, wBuf, cosBuf, sinBuf, dstBuf uint32
	srcBase, dstBase, pos, eps, lane     uint32
}

func emitHeadNormRoPEStore(kb *KernelBuilder, a qkNormArgs) {
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c96 := kb.M.ConstantU32(kb.TU32, 96)
	c128 := kb.M.ConstantU32(kb.TU32, 128)

	idx0 := a.lane
	idx1 := kb.IAdd(a.lane, kb.C32)
	idx2 := kb.IAdd(a.lane, c64)
	idx3 := kb.IAdd(a.lane, c96)

	x0 := kb.LoadF32(a.srcBuf, kb.IAdd(a.srcBase, idx0))
	x1 := kb.LoadF32(a.srcBuf, kb.IAdd(a.srcBase, idx1))
	x2 := kb.LoadF32(a.srcBuf, kb.IAdd(a.srcBase, idx2))
	x3 := kb.LoadF32(a.srcBuf, kb.IAdd(a.srcBase, idx3))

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

	kb.StoreF32(a.dstBuf, kb.IAdd(a.dstBase, idx0), r0)
	kb.StoreF32(a.dstBuf, kb.IAdd(a.dstBase, idx1), r1)
	kb.StoreF32(a.dstBuf, kb.IAdd(a.dstBase, idx2), r2)
	kb.StoreF32(a.dstBuf, kb.IAdd(a.dstBase, idx3), r3)
}

// BuildQKNormRoPEKV applies per-head RMSNorm (head_dim=128) and NeoX RoPE to Q and K,
// writing rotated Q in-place and storing K/V into the layer KV ring cache at KVSlot.
// Dispatch: gx = NHead + NHeadKV, gy = 1, gz = 1, local_size_x = 32.
func BuildQKNormRoPEKV() []uint32 {
	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeF32,
	}
	offsets := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 60, 64, 68, 72}
	kb := NewKernelBuilder(32, types, offsets, true)
	kb.BeginMain(32)

	qkv := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	qNorm := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	kNorm := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	cosBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
	sinBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(4, kb.TU64))
	kCache := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(5, kb.TU64))
	vCache := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(6, kb.TU64))
	nHead := kb.LoadPC(7, kb.TU32)
	nHeadKV := kb.LoadPC(8, kb.TU32)
	pos := kb.LoadPC(9, kb.TU32)
	kvSlot := kb.LoadPC(10, kb.TU32)
	eps := kb.LoadPC(11, kb.TF32)

	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c96 := kb.M.ConstantU32(kb.TU32, 96)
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
		kSrc := kb.IAdd(qDim, kb.IMul(hk, c128))
		vSrc := kb.IAdd(kb.IAdd(qDim, kvDim), kb.IMul(hk, c128))
		dstBase := kb.IAdd(kb.IMul(kvSlot, kvDim), kb.IMul(hk, c128))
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

// BuildAttentionGQA computes single-query GQA online-softmax attention (head_dim=128) over [TStart..Pos]
// using 8 Wave32 subgroups (Flash-Decoding) and coalesced vec4 loads.
// Dispatch: gx = NHead, gy = 1, gz = 1, local_size_x = 256.
func BuildAttentionGQA() []uint32 {
	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeF32,
	}
	offsets := []uint32{0, 8, 16, 24, 32, 36, 40, 44, 48, 52}
	kb := NewKernelBuilder(256, types, offsets, true)
	smM, pM := kb.DeclareWorkgroupF32(8)
	smL, pL := kb.DeclareWorkgroupF32(8)
	smO, pO := kb.DeclareWorkgroupF32(8 * 128)
	kb.BeginMain(256)

	qkv := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(0, kb.TU64))
	kCache := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(1, kb.TU64))
	vCache := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(2, kb.TU64))
	outBuf := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(3, kb.TU64))
	nHead := kb.LoadPC(4, kb.TU32)
	nHeadKV := kb.LoadPC(5, kb.TU32)
	pos := kb.LoadPC(6, kb.TU32)
	kvCap := kb.LoadPC(7, kb.TU32)
	tStart := kb.LoadPC(8, kb.TU32)
	attnScale := kb.LoadPC(9, kb.TF32)

	emitAttentionGQAFast(kb, attnSMEM{smM, pM, smL, pL, smO, pO}, attnCtx{
		qkv: qkv, kCache: kCache, vCache: vCache, outBuf: outBuf,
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

func emitAttnMergeWaves(kb *KernelBuilder, sm attnSMEM, outBuf, outV4Base, lane uint32) {
	cNegInf := kb.M.ConstantF32(kb.TF32, -3.4028234e+38)
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	o0 := kb.DeclareLocal(kb.TF32)
	o1 := kb.DeclareLocal(kb.TF32)
	o2 := kb.DeclareLocal(kb.TF32)
	o3 := kb.DeclareLocal(kb.TF32)
	lSum := kb.DeclareLocal(kb.TF32)
	mMax := kb.DeclareLocal(kb.TF32)
	kb.StoreLocal(mMax, cNegInf)
	for w := range uint32(8) {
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
	for w := range uint32(8) {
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

func emitAttnFlashDecodeLoop(kb *KernelBuilder, sm attnSMEM, a attnCtx, r attnLoopRange) {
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

	wStart := kb.IAdd(a.tStart, wave)
	kb.ForU32DontUnroll(wStart, r.tEnd, kb.C8, func(t uint32) {
		slot := kb.UMod(t, a.kvCap)
		kvIdx := kb.IAdd(kb.IAdd(kb.IMul(slot, r.kvV4Dim), r.hkV4Off), lane)
		kv := kb.LoadVec4F32(a.kCache, kvIdx)
		dot := kb.FMA(q0, kb.Extract(kb.TF32, kv, 0),
			kb.FMA(q1, kb.Extract(kb.TF32, kv, 1),
				kb.FMA(q2, kb.Extract(kb.TF32, kv, 2),
					kb.FMul(q3, kb.Extract(kb.TF32, kv, 3)))))
		sc := kb.FMul(kb.SubgroupFAdd(dot), a.attnScale)

		mOld := kb.LoadLocal(kb.TF32, mVar)
		mNew := kb.FMax(mOld, sc)
		corr := kb.Exp(kb.FSub(mOld, mNew))
		p := kb.Exp(kb.FSub(sc, mNew))
		kb.StoreLocal(mVar, mNew)
		kb.StoreLocal(lVar, kb.FMA(kb.LoadLocal(kb.TF32, lVar), corr, p))

		vv := kb.LoadVec4F32(a.vCache, kvIdx)
		kb.StoreLocal(o0, kb.FMA(kb.LoadLocal(kb.TF32, o0), corr, kb.FMul(p, kb.Extract(kb.TF32, vv, 0))))
		kb.StoreLocal(o1, kb.FMA(kb.LoadLocal(kb.TF32, o1), corr, kb.FMul(p, kb.Extract(kb.TF32, vv, 1))))
		kb.StoreLocal(o2, kb.FMA(kb.LoadLocal(kb.TF32, o2), corr, kb.FMul(p, kb.Extract(kb.TF32, vv, 2))))
		kb.StoreLocal(o3, kb.FMA(kb.LoadLocal(kb.TF32, o3), corr, kb.FMul(p, kb.Extract(kb.TF32, vv, 3))))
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
	kvV4Dim := kb.IMul(a.nHeadKV, kb.C32)
	qV4Base := kb.IMul(h, kb.C32)
	hkV4Off := kb.IMul(hk, kb.C32)
	tEnd := kb.IAdd(a.pos, kb.C1)

	emitAttnFlashDecodeLoop(kb, sm, a, attnLoopRange{qV4Base: qV4Base, hkV4Off: hkV4Off, kvV4Dim: kvV4Dim, tEnd: tEnd})
	kb.If(kb.IEq(wave, kb.C0), func() {
		emitAttnMergeWaves(kb, sm, a.outBuf, qV4Base, lane)
	})
}
