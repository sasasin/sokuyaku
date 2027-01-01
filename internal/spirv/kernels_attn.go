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

// BuildAttentionGQA computes single-query GQA online-softmax attention (head_dim=128) over [TStart..Pos].
// Dispatch: gx = NHead, gy = 1, gz = 1, local_size_x = 32.
func BuildAttentionGQA() []uint32 {
	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeF32,
	}
	offsets := []uint32{0, 8, 16, 24, 32, 36, 40, 44, 48, 52}
	kb := NewKernelBuilder(32, types, offsets, true)
	kb.BeginMain(32)

	qkv := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	kCache := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	vCache := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	outBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
	nHead := kb.LoadPC(4, kb.TU32)
	nHeadKV := kb.LoadPC(5, kb.TU32)
	pos := kb.LoadPC(6, kb.TU32)
	kvCap := kb.LoadPC(7, kb.TU32)
	tStart := kb.LoadPC(8, kb.TU32)
	attnScale := kb.LoadPC(9, kb.TF32)

	emitAttentionGQAWave(kb, attnCtx{
		qkv: qkv, kCache: kCache, vCache: vCache, outBuf: outBuf,
		nHead: nHead, nHeadKV: nHeadKV, pos: pos, kvCap: kvCap,
		tStart: tStart, attnScale: attnScale,
	})
	return kb.EndMain()
}

type attnCtx struct {
	qkv, kCache, vCache, outBuf uint32
	nHead, nHeadKV, pos, kvCap  uint32
	tStart, attnScale           uint32
}

func emitAttentionGQAWave(kb *KernelBuilder, a attnCtx) {
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c96 := kb.M.ConstantU32(kb.TU32, 96)
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	cNegInf := kb.M.ConstantF32(kb.TF32, -3.4028234e+38)

	h := kb.WGIdX()
	lane := kb.SubLane()
	hk := kb.UDiv(h, kb.UDiv(a.nHead, a.nHeadKV))
	kvDim := kb.IMul(a.nHeadKV, c128)
	qBase := kb.IMul(h, c128)
	hkOff := kb.IMul(hk, c128)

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

	tEnd := kb.IAdd(a.pos, kb.C1)
	kb.ForU32DontUnroll(a.tStart, tEnd, kb.C1, func(t uint32) {
		slot := kb.UMod(t, a.kvCap)
		kvBase := kb.IAdd(kb.IMul(slot, kvDim), hkOff)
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
	kb.StoreF32(a.outBuf, kb.IAdd(qBase, i0), kb.FMul(kb.LoadLocal(kb.TF32, o0), inv))
	kb.StoreF32(a.outBuf, kb.IAdd(qBase, i1), kb.FMul(kb.LoadLocal(kb.TF32, o1), inv))
	kb.StoreF32(a.outBuf, kb.IAdd(qBase, i2), kb.FMul(kb.LoadLocal(kb.TF32, o2), inv))
	kb.StoreF32(a.outBuf, kb.IAdd(qBase, i3), kb.FMul(kb.LoadLocal(kb.TF32, o3), inv))
}
