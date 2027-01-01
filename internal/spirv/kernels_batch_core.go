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

// BuildRMSNormBatch computes RMSNorm across gy = Batch rows of length N using 128-bit vec4 register caching.
// Dispatch: gx = 1, gy = Batch, gz = 1, local_size_x = 256.
func BuildRMSNormBatch() []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeF32}
	offsets := []uint32{0, 8, 16, 24, 28}
	kb := NewKernelBuilder(256, types, offsets, true)
	smem, ptrElem := kb.DeclareWorkgroupF32(8)
	kb.BeginMain(256)

	n := kb.LoadPC(3, kb.TU32)
	emitRMSNormVec4(kb, normSMEM{smem, ptrElem, 8}, rmsNormVec4Args{
		xV4:    kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(0, kb.TU64)),
		wV4:    kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(1, kb.TU64)),
		outV4:  kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(2, kb.TU64)),
		baseV4: kb.IMul(kb.WGIdY(), kb.Shr(n, kb.C2)),
		n:      n,
		eps:    kb.LoadPC(4, kb.TF32),
		tid:    kb.LocalIdx(),
	})
	return kb.EndMain()
}

// BuildPostNormAddRMSNormBatch fuses res[b] += rmsnorm(x[b])*wPost with out[b] = rmsnorm(res[b])*wNorm using vec4 register caching.
// Dispatch: gx = 1, gy = Batch, gz = 1, local_size_x = 256.
func BuildPostNormAddRMSNormBatch() []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeF32}
	offsets := []uint32{0, 8, 16, 24, 32, 40, 44}
	kb := NewKernelBuilder(256, types, offsets, true)
	smem, ptrElem := kb.DeclareWorkgroupF32(8)
	kb.BeginMain(256)

	n := kb.LoadPC(5, kb.TU32)
	emitPostNormAddRMSNorm(kb, normSMEM{smem, ptrElem, 8}, fusedNormArgs{
		resF32: kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(0, kb.TU64)),
		xF32:   kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(1, kb.TU64)),
		wPost:  kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(2, kb.TU64)),
		wNorm:  kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(3, kb.TU64)),
		outF32: kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(4, kb.TU64)),
		baseV4: kb.IMul(kb.WGIdY(), kb.Shr(n, kb.C2)),
		n:      n,
		eps:    kb.LoadPC(6, kb.TF32),
		tid:    kb.LocalIdx(),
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

	qkvAddr := kb.LoadPC(0, kb.TU64)
	qkvV2 := kb.U64ToBuf(kb.PtrBufVec2F32, qkvAddr)
	qkvV4 := kb.U64ToBuf(kb.PtrBufVec4F32, qkvAddr)
	qNormV2 := kb.U64ToBuf(kb.PtrBufVec2F32, kb.LoadPC(1, kb.TU64))
	kNormV2 := kb.U64ToBuf(kb.PtrBufVec2F32, kb.LoadPC(2, kb.TU64))
	cosV2 := kb.U64ToBuf(kb.PtrBufVec2F32, kb.LoadPC(3, kb.TU64))
	sinV2 := kb.U64ToBuf(kb.PtrBufVec2F32, kb.LoadPC(4, kb.TU64))
	kCacheU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(5, kb.TU64))
	vCacheU64 := kb.U64ToBuf(kb.PtrBufU64, kb.LoadPC(6, kb.TU64))
	meta := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(7, kb.TU64))
	nHead := kb.LoadPC(8, kb.TU32)
	nHeadKV := kb.LoadPC(9, kb.TU32)
	kvCap := kb.LoadPC(10, kb.TU32)
	slotStride := kb.LoadPC(11, kb.TU32)
	eps := kb.LoadPC(12, kb.TF32)

	c64 := kb.M.ConstantU32(kb.TU32, 64)
	wg := kb.WGIdX()
	bi := kb.WGIdY()
	lane := kb.SubLane()

	metaBase := kb.IMul(bi, kb.C4)
	pos := kb.LoadU32(meta, kb.IAdd(metaBase, kb.C1))
	slotIdx := kb.LoadU32(meta, kb.IAdd(metaBase, kb.C2))
	kvSlot := kb.UMod(pos, kvCap)
	qV2Dim := kb.IMul(nHead, c64)
	kvV2Dim := kb.IMul(nHeadKV, c64)
	qkvRowV2 := kb.IMul(bi, kb.IAdd(qV2Dim, kb.Shl(kvV2Dim, kb.C1)))

	kb.If(kb.ULt(wg, nHead), func() {
		baseV2 := kb.IAdd(qkvRowV2, kb.IMul(wg, c64))
		emitHeadNormRoPEStore(kb, qkNormArgs{
			srcBuf: qkvV2, wBuf: qNormV2, cosBuf: cosV2, sinBuf: sinV2, dstBuf: qkvV2,
			srcBase: baseV2, dstBase: baseV2, pos: pos, eps: eps, lane: lane,
		})
	})
	kb.If(kb.UGe(wg, nHead), func() {
		hk := kb.ISub(wg, nHead)
		kSrcV2 := kb.IAdd(qkvRowV2, kb.IAdd(qV2Dim, kb.IMul(hk, c64)))
		vSrcV4 := kb.Shr(kb.IAdd(kSrcV2, kvV2Dim), kb.C1)
		slotBase := kb.IMul(slotIdx, slotStride)
		dstU32 := kb.IAdd(slotBase, kb.IAdd(kb.IMul(kvSlot, kvV2Dim), kb.IMul(hk, c64)))
		emitHeadNormRoPEStore(kb, qkNormArgs{
			srcBuf: qkvV2, wBuf: kNormV2, cosBuf: cosV2, sinBuf: sinV2, dstBuf: kCacheU32,
			srcBase: kSrcV2, dstBase: dstU32, pos: pos, eps: eps, lane: lane, dstF16: true,
		})
		emitStoreVCacheF16(kb, qkvV4, vCacheU64, vSrcV4, kb.Shr(dstU32, kb.C1), lane)
	})
	return kb.EndMain()
}

const gqaTile = 4

type attnGroupedArgs struct {
	sm       attnSMEM
	qkv      uint32
	kCache   uint32
	vCache   uint32
	outBuf   uint32
	qkvRowV4 uint32
	outRowV4 uint32
	hBase    uint32
	hEnd     uint32
	hkU64Off uint32
	kvV4Dim  uint32
	kvCap    uint32
	tStart   uint32
	tEnd     uint32
	scale    uint32
}

type attnGroupedState struct {
	q [gqaTile][4]uint32
	m [gqaTile]uint32
	l [gqaTile]uint32
	o [gqaTile][4]uint32
}

func emitAttnGroupedInit(kb *KernelBuilder, a attnGroupedArgs, lane uint32) attnGroupedState {
	cNegInf := kb.M.ConstantF32(kb.TF32, -3.4028234e+38)
	hLast := kb.ISub(a.hEnd, kb.C1)
	var st attnGroupedState
	for g := range gqaTile {
		hg := kb.UMin(kb.IAdd(a.hBase, kb.M.ConstantU32(kb.TU32, uint32(g))), hLast)
		qv := kb.LoadVec4F32(a.qkv, kb.IAdd(a.qkvRowV4, kb.IAdd(kb.IMul(hg, kb.C32), lane)))
		for k := range uint32(4) {
			st.q[g][k] = kb.Extract(kb.TF32, qv, k)
			st.o[g][k] = kb.DeclareLocal(kb.TF32)
			kb.StoreLocal(st.o[g][k], kb.CF0)
		}
		st.m[g] = kb.DeclareLocal(kb.TF32)
		st.l[g] = kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(st.m[g], cNegInf)
		kb.StoreLocal(st.l[g], kb.CF0)
	}
	return st
}

func emitAttnGroupedStep(kb *KernelBuilder, a attnGroupedArgs, st *attnGroupedState, t, lane uint32) {
	c32U64 := kb.M.ConstantU64(kb.TU64, 32)
	slot := kb.UMod(t, a.kvCap)
	kvIdx := kb.IAdd(kb.IAdd(kb.IMul(slot, a.kvV4Dim), a.hkU64Off), lane)
	k64 := kb.LoadU64(a.kCache, kvIdx)
	v64 := kb.LoadU64(a.vCache, kvIdx)
	k0, k1 := unpackHalf2F32(kb, kb.U64ToU32(k64))
	k2, k3 := unpackHalf2F32(kb, kb.U64ToU32(kb.ShrU64(k64, c32U64)))

	var corr [gqaTile]uint32
	var prob [gqaTile]uint32
	for g := range gqaTile {
		q := st.q[g]
		dot := kb.FMA(q[0], k0, kb.FMA(q[1], k1, kb.FMA(q[2], k2, kb.FMul(q[3], k3))))
		sc := kb.FMul(kb.SubgroupFAdd(dot), a.scale)
		mOld := kb.LoadLocal(kb.TF32, st.m[g])
		mNew := kb.FMax(mOld, sc)
		corr[g] = kb.Exp(kb.FSub(mOld, mNew))
		prob[g] = kb.Exp(kb.FSub(sc, mNew))
		kb.StoreLocal(st.m[g], mNew)
		kb.StoreLocal(st.l[g], kb.FMA(kb.LoadLocal(kb.TF32, st.l[g]), corr[g], prob[g]))
	}

	v0, v1 := unpackHalf2F32(kb, kb.U64ToU32(v64))
	v2, v3 := unpackHalf2F32(kb, kb.U64ToU32(kb.ShrU64(v64, c32U64)))
	vs := [4]uint32{v0, v1, v2, v3}
	for g := range gqaTile {
		for k := range 4 {
			kb.StoreLocal(st.o[g][k], kb.FMA(kb.LoadLocal(kb.TF32, st.o[g][k]), corr[g], kb.FMul(prob[g], vs[k])))
		}
	}
}

func emitAttnGroupedStore(kb *KernelBuilder, sm attnSMEM, st *attnGroupedState, wave, lane uint32) {
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	lBase := kb.Shl(lane, kb.C2)
	for g := range gqaTile {
		gSlot := kb.IAdd(kb.M.ConstantU32(kb.TU32, uint32(g*8)), wave)
		kb.If(kb.IEq(lane, kb.C0), func() {
			kb.StoreSharedF32(sm.smM, sm.pM, gSlot, kb.LoadLocal(kb.TF32, st.m[g]))
			kb.StoreSharedF32(sm.smL, sm.pL, gSlot, kb.LoadLocal(kb.TF32, st.l[g]))
		})
		wb := kb.IAdd(kb.IMul(gSlot, c128), lBase)
		for k := range uint32(4) {
			kb.StoreSharedF32(sm.smO, sm.pO, kb.IAdd(wb, kb.M.ConstantU32(kb.TU32, k)), kb.LoadLocal(kb.TF32, st.o[g][k]))
		}
	}
	kb.WorkgroupBarrier()
}

func emitAttnGroupedMerge4(kb *KernelBuilder, a attnGroupedArgs, wave, lane uint32) {
	cNegInf := kb.M.ConstantF32(kb.TF32, -3.4028234e+38)
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	kb.If(kb.ULt(wave, kb.C4), func() {
		h := kb.IAdd(a.hBase, wave)
		kb.If(kb.ULt(h, a.hEnd), func() {
			gBase := kb.Shl(wave, kb.C3)
			isAct := kb.ULt(lane, kb.C8)
			laneSafe := kb.Select(kb.TU32, isAct, lane, kb.C0)
			lMine := kb.Select(kb.TF32, isAct, kb.LoadSharedF32(a.sm.smL, a.sm.pL, kb.IAdd(gBase, laneSafe)), kb.CF0)
			mMine := kb.Select(kb.TF32, isAct, kb.LoadSharedF32(a.sm.smM, a.sm.pM, kb.IAdd(gBase, laneSafe)), cNegInf)
			hasVal := kb.FGt(lMine, kb.CF0)
			mMax := kb.SubgroupFMax(kb.Select(kb.TF32, hasVal, mMine, cNegInf))
			scMine := kb.Select(kb.TF32, hasVal, kb.Exp(kb.FSub(mMine, mMax)), kb.CF0)
			lSum := kb.SubgroupFAdd(kb.FMul(lMine, scMine))
			kb.If(isAct, func() {
				kb.StoreSharedF32(a.sm.smL, a.sm.pL, kb.IAdd(gBase, lane), scMine)
			})
			kb.SubgroupBarrier()

			var o [4]uint32
			for k := range 4 {
				o[k] = kb.DeclareLocal(kb.TF32)
				kb.StoreLocal(o[k], kb.CF0)
			}
			lBase := kb.Shl(lane, kb.C2)
			for w := range uint32(8) {
				gSlot := kb.IAdd(gBase, kb.M.ConstantU32(kb.TU32, w))
				sc := kb.LoadSharedF32(a.sm.smL, a.sm.pL, gSlot)
				wb := kb.IAdd(kb.IMul(gSlot, c128), lBase)
				for k := range uint32(4) {
					kb.StoreLocal(o[k], kb.FMA(kb.LoadSharedF32(a.sm.smO, a.sm.pO, kb.IAdd(wb, kb.M.ConstantU32(kb.TU32, k))), sc, kb.LoadLocal(kb.TF32, o[k])))
				}
			}
			inv := kb.FDiv(kb.CF1, lSum)
			vOut := kb.M.NewID()
			kb.M.Op(OpCompositeConstruct, kb.TVec4F32, vOut,
				kb.FMul(kb.LoadLocal(kb.TF32, o[0]), inv),
				kb.FMul(kb.LoadLocal(kb.TF32, o[1]), inv),
				kb.FMul(kb.LoadLocal(kb.TF32, o[2]), inv),
				kb.FMul(kb.LoadLocal(kb.TF32, o[3]), inv))
			kb.StoreVec4F32(a.outBuf, kb.IAdd(a.outRowV4, kb.IAdd(kb.IMul(h, kb.C32), lane)), vOut)
		})
	})
}

// BuildAttentionGQABatch computes GQA online-softmax attention across gy = Batch independent slots,
// grouping up to 4 query heads per workgroup sharing one KV head to cut KV cache reads 3-4x.
// Dispatch: gx = NHeadKV * ((NHead/NHeadKV + 3) / 4), gy = Batch, gz = 1, local_size_x = 256.
func BuildAttentionGQABatch() []uint32 {
	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeF32,
	}
	offsets := []uint32{0, 8, 16, 24, 32, 40, 44, 48, 52, 56, 60}
	kb := NewKernelBuilder(256, types, offsets, true)
	smM, pM := kb.DeclareWorkgroupF32(gqaTile * 8)
	smL, pL := kb.DeclareWorkgroupF32(gqaTile * 8)
	smO, pO := kb.DeclareWorkgroupF32(gqaTile * 8 * 128)
	kb.BeginMain(256)

	qkv := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(0, kb.TU64))
	kCacheU64 := kb.U64ToBuf(kb.PtrBufU64, kb.LoadPC(1, kb.TU64))
	vCacheU64 := kb.U64ToBuf(kb.PtrBufU64, kb.LoadPC(2, kb.TU64))
	outBuf := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(3, kb.TU64))
	meta := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(4, kb.TU64))
	nHead := kb.LoadPC(5, kb.TU32)
	nHeadKV := kb.LoadPC(6, kb.TU32)
	kvCap := kb.LoadPC(7, kb.TU32)
	kvWindow := kb.LoadPC(8, kb.TU32)
	slotStride := kb.LoadPC(9, kb.TU32)
	attnScale := kb.LoadPC(10, kb.TF32)

	bi := kb.WGIdY()
	wgX := kb.WGIdX()
	lane := kb.SubLane()
	wave := kb.Shr(kb.LocalIdx(), kb.C5)
	metaBase := kb.IMul(bi, kb.C4)
	pos := kb.LoadU32(meta, kb.IAdd(metaBase, kb.C1))
	slotIdx := kb.LoadU32(meta, kb.IAdd(metaBase, kb.C2))

	groupSize := kb.UDiv(nHead, nHeadKV)
	subGroups := kb.Shr(kb.IAdd(groupSize, kb.C3), kb.C2)
	hk := kb.UDiv(wgX, subGroups)
	subIdx := kb.ISub(wgX, kb.IMul(hk, subGroups))
	grpStart := kb.IMul(hk, groupSize)
	grpEnd := kb.IAdd(grpStart, groupSize)
	hBase := kb.IAdd(grpStart, kb.Shl(subIdx, kb.C2))
	hEnd := kb.UMin(kb.IAdd(hBase, kb.C4), grpEnd)

	qV4Dim := kb.IMul(nHead, kb.C32)
	kvV4Dim := kb.IMul(nHeadKV, kb.C32)
	qkvRowV4 := kb.IMul(bi, kb.IAdd(qV4Dim, kb.Shl(kvV4Dim, kb.C1)))
	outRowV4 := kb.IMul(bi, qV4Dim)
	hkU64Off := kb.IAdd(kb.IMul(slotIdx, kb.Shr(slotStride, kb.C1)), kb.IMul(hk, kb.C32))

	tEnd := kb.IAdd(pos, kb.C1)
	useWin := kb.BinOp(OpLogicalAnd, kb.TBool, kb.UGt(kvWindow, kb.C0), kb.UGt(tEnd, kvWindow))
	tStart := kb.Select(kb.TU32, useWin, kb.ISub(tEnd, kvWindow), kb.C0)

	args := attnGroupedArgs{
		sm: attnSMEM{smM, pM, smL, pL, smO, pO}, qkv: qkv, kCache: kCacheU64, vCache: vCacheU64, outBuf: outBuf,
		qkvRowV4: qkvRowV4, outRowV4: outRowV4, hBase: hBase, hEnd: hEnd, hkU64Off: hkU64Off,
		kvV4Dim: kvV4Dim, kvCap: kvCap, tStart: tStart, tEnd: tEnd, scale: attnScale,
	}
	st := emitAttnGroupedInit(kb, args, lane)
	kb.ForU32DontUnroll(kb.IAdd(tStart, wave), tEnd, kb.C8, func(t uint32) {
		emitAttnGroupedStep(kb, args, &st, t, lane)
	})
	emitAttnGroupedStore(kb, args.sm, &st, wave, lane)
	emitAttnGroupedMerge4(kb, args, wave, lane)
	return kb.EndMain()
}

// BuildSwiGLUBatch computes out[b, i] = silu(gu[b, i]) * gu[b, i+N] using vec4 loads/stores (N must be a multiple of 4).
// Dispatch: gx = (N+1023)/1024, gy = Batch, gz = 1, local_size_x = 256.
func BuildSwiGLUBatch() []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}
	offsets := []uint32{0, 8, 16, 20}
	kb := NewKernelBuilder(256, types, offsets, false)
	kb.BeginMain(256)

	guV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(0, kb.TU64))
	outV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(1, kb.TU64))
	nV4 := kb.Shr(kb.LoadPC(2, kb.TU32), kb.C2)
	gid := kb.GIdX()
	bi := kb.WGIdY()

	kb.If(kb.ULt(gid, nV4), func() {
		guBase := kb.IMul(bi, kb.Shl(nV4, kb.C1))
		outBase := kb.IMul(bi, nV4)
		gv := kb.LoadVec4F32(guV4, kb.IAdd(guBase, gid))
		uv := kb.LoadVec4F32(guV4, kb.IAdd(guBase, kb.IAdd(gid, nV4)))
		var res [4]uint32
		for k := range uint32(4) {
			g := kb.Extract(kb.TF32, gv, k)
			u := kb.Extract(kb.TF32, uv, k)
			res[k] = kb.FMul(kb.FMul(g, kb.Sigmoid(g)), u)
		}
		kb.StoreVec4F32(outV4, kb.IAdd(outBase, gid), makeVec4(kb, res[0], res[1], res[2], res[3]))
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
