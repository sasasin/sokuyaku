package spirv

// FlashAttnPrefillPC is the push-constant layout for BuildFlashAttnPrefill (72 bytes).
type FlashAttnPrefillPC struct {
	AddrQKV    uint64
	AddrKCache uint64
	AddrVCache uint64
	AddrOut    uint64
	NHead      uint32
	NHeadKV    uint32
	StartPos   uint32
	BatchT     uint32
	KVCap      uint32
	KVWindow   uint32
	SlotStride uint32
	SlotIdx    uint32
	AttnScale  float32
	RowOff     uint32
}

const (
	faStrideU  = 68 // 64 u32 (128 fp16) + 4 u32 pad (bank-conflict free, 16-byte aligned)
	faLocalX   = 128
	faHeadTile = 8 // 8 * 16 = 128 head_dim
)

type flashAttnState struct {
	kb                  *KernelBuilder
	c68, c128, c256     uint32
	cNegInf, cNegHuge   uint32
	cRowMajor, cColMaj  uint32
	tMatA, tMatB, tMatC uint32
	cNullC              uint32
	smQ, ptrQ           uint32
	smK, ptrK           uint32
	smV, ptrV           uint32
	smS, ptrS           uint32
	smP, ptrP           uint32
	rowM, ptrRM         uint32
	rowL, ptrRL         uint32
	vO                  [faHeadTile]uint32
	qkvV4, outV4        uint32
	kCacheU64           uint32
	vCacheU64           uint32
	nHead, nHeadKV      uint32
	startPos, batchT    uint32
	kvCap, kvWindow     uint32
	slotStride, slotIdx uint32
	attnScale           uint32
	rowOff              uint32
	lid, wave, lane     uint32
	h, wgQ0             uint32
	hkU64Off, kvU64Dim  uint32
	kEnd                uint32
	rLoc, cHalf, rmIdx  uint32
	qRow, qPos          uint32
	sWaveOff, pWaveOff  uint32
	ptrSWave, ptrPWave  uint32
}

func newFlashAttnState() *flashAttnState {
	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
		PCTypeF32, PCTypeU32,
	}
	offsets := []uint32{0, 8, 16, 24, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68}
	kb := NewKernelBuilder(faLocalX, types, offsets, true)
	kb.M.Capability(CapFloat16)
	kb.M.Capability(CapCooperativeMatrixKHR)
	kb.M.Extension("SPV_KHR_cooperative_matrix")

	tF16 := kb.M.TypeFloat(16)
	cUseA := kb.M.ConstantU32(kb.TU32, CoopUseMatrixA)
	cUseB := kb.M.ConstantU32(kb.TU32, CoopUseMatrixB)
	cUseC := kb.M.ConstantU32(kb.TU32, CoopUseAccumulator)
	tMatA := kb.M.TypeCoopMatrix(tF16, kb.CScopeSub, kb.C16, kb.C16, cUseA)
	tMatB := kb.M.TypeCoopMatrix(tF16, kb.CScopeSub, kb.C16, kb.C16, cUseB)
	tMatC := kb.M.TypeCoopMatrix(kb.TF32, kb.CScopeSub, kb.C16, kb.C16, cUseC)

	st := &flashAttnState{
		kb:        kb,
		c68:       kb.M.ConstantU32(kb.TU32, faStrideU),
		c128:      kb.M.ConstantU32(kb.TU32, 128),
		c256:      kb.M.ConstantU32(kb.TU32, 256),
		cNegInf:   kb.M.ConstantF32(kb.TF32, -3.4028234e+38),
		cNegHuge:  kb.M.ConstantF32(kb.TF32, -1e30),
		cRowMajor: kb.M.ConstantU32(kb.TU32, CoopLayoutRowMajor),
		cColMaj:   kb.M.ConstantU32(kb.TU32, CoopLayoutColMajor),
		tMatA:     tMatA,
		tMatB:     tMatB,
		tMatC:     tMatC,
		cNullC:    kb.M.ConstantNull(tMatC),
	}
	// Total LDS = 32,768 B (fits 2 WGs/CU on R9700).
	st.smQ, st.ptrQ = kb.DeclareWorkgroupU32(64 * faStrideU)
	st.smK, st.ptrK = kb.DeclareWorkgroupU32(16 * faStrideU)
	st.smV, st.ptrV = kb.DeclareWorkgroupU32(16 * faStrideU)
	st.smS, st.ptrS = kb.DeclareWorkgroupF32(4 * 256)
	st.smP, st.ptrP = kb.DeclareWorkgroupU32(4 * 16 * 8)
	st.rowM, st.ptrRM = kb.DeclareWorkgroupF32(64)
	st.rowL, st.ptrRL = kb.DeclareWorkgroupF32(64)

	kb.BeginMain(faLocalX)
	tPtrFnMatC := kb.M.TypePointer(StorageFunction, tMatC)
	for d := range faHeadTile {
		st.vO[d] = kb.DeclareFunctionVar(tPtrFnMatC)
		kb.M.Op(OpStore, st.vO[d], st.cNullC)
	}
	st.initCoords()
	return st
}

func (st *flashAttnState) acPtr(ptrT, arr, idx uint32) uint32 {
	id := st.kb.M.NewID()
	st.kb.M.Op(OpAccessChain, ptrT, id, arr, idx)
	return id
}

func (st *flashAttnState) initCoords() {
	kb := st.kb
	st.qkvV4 = kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(0, kb.TU64))
	st.kCacheU64 = kb.U64ToBuf(kb.PtrBufU64, kb.LoadPC(1, kb.TU64))
	st.vCacheU64 = kb.U64ToBuf(kb.PtrBufU64, kb.LoadPC(2, kb.TU64))
	st.outV4 = kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(3, kb.TU64))
	st.nHead = kb.LoadPC(4, kb.TU32)
	st.nHeadKV = kb.LoadPC(5, kb.TU32)
	st.startPos = kb.LoadPC(6, kb.TU32)
	st.batchT = kb.LoadPC(7, kb.TU32)
	st.kvCap = kb.LoadPC(8, kb.TU32)
	st.kvWindow = kb.LoadPC(9, kb.TU32)
	st.slotStride = kb.LoadPC(10, kb.TU32)
	st.slotIdx = kb.LoadPC(11, kb.TU32)
	st.attnScale = kb.LoadPC(12, kb.TF32)
	st.rowOff = kb.LoadPC(13, kb.TU32)

	st.lid = kb.LocalIdx()
	st.wave = kb.Shr(st.lid, kb.C5)
	st.lane = kb.SubLane()
	st.h = kb.WGIdY()
	st.wgQ0 = kb.Shl(kb.WGIdX(), kb.C6)

	hk := kb.UDiv(st.h, kb.UDiv(st.nHead, st.nHeadKV))
	st.kvU64Dim = kb.IMul(st.nHeadKV, kb.C32)
	st.hkU64Off = kb.IAdd(kb.IMul(st.slotIdx, kb.Shr(st.slotStride, kb.C1)), kb.IMul(hk, kb.C32))

	c15 := kb.M.ConstantU32(kb.TU32, 15)
	st.rLoc = kb.BitAnd(st.lane, c15)
	st.cHalf = kb.Shl(kb.Shr(st.lane, kb.C4), kb.C3)
	st.rmIdx = kb.IAdd(kb.Shl(st.wave, kb.C4), st.rLoc)
	st.qRow = kb.IAdd(st.wgQ0, st.rmIdx)
	st.qPos = kb.IAdd(st.startPos, st.qRow)

	st.sWaveOff = kb.IMul(st.wave, st.c256)
	st.pWaveOff = kb.IMul(st.wave, st.c128)
	st.ptrSWave = st.acPtr(st.ptrS, st.smS, st.sWaveOff)
	st.ptrPWave = st.acPtr(st.ptrP, st.smP, st.pWaveOff)
}

func (st *flashAttnState) emitPrologue() uint32 {
	kb := st.kb
	qV4Dim := kb.IMul(st.nHead, kb.C32)
	qkvRowV4 := kb.IAdd(qV4Dim, kb.Shl(st.kvU64Dim, kb.C1))
	hV4Off := kb.IMul(st.h, kb.C32)
	c2048 := kb.M.ConstantU32(kb.TU32, 64*32)
	c31 := kb.M.ConstantU32(kb.TU32, 31)

	kb.ForU32DontUnroll(st.lid, c2048, st.c128, func(i uint32) {
		r := kb.Shr(i, kb.C5)
		v4 := kb.BitAnd(i, c31)
		qRow := kb.IAdd(st.wgQ0, r)
		p0 := kb.DeclareLocal(kb.TU32)
		p1 := kb.DeclareLocal(kb.TU32)
		kb.StoreLocal(p0, kb.C0)
		kb.StoreLocal(p1, kb.C0)
		kb.If(kb.ULt(qRow, st.batchT), func() {
			idx := kb.IAdd(kb.IMul(kb.IAdd(st.rowOff, qRow), qkvRowV4), kb.IAdd(hV4Off, v4))
			qv := kb.LoadVec4F32(st.qkvV4, idx)
			q0 := kb.FMul(kb.Extract(kb.TF32, qv, 0), st.attnScale)
			q1 := kb.FMul(kb.Extract(kb.TF32, qv, 1), st.attnScale)
			q2 := kb.FMul(kb.Extract(kb.TF32, qv, 2), st.attnScale)
			q3 := kb.FMul(kb.Extract(kb.TF32, qv, 3), st.attnScale)
			kb.StoreLocal(p0, kb.PackHalf2x16(q0, q1))
			kb.StoreLocal(p1, kb.PackHalf2x16(q2, q3))
		})
		dst := kb.IAdd(kb.IMul(r, st.c68), kb.Shl(v4, kb.C1))
		kb.StoreSharedU32(st.smQ, st.ptrQ, dst, kb.LoadLocal(kb.TU32, p0))
		kb.StoreSharedU32(st.smQ, st.ptrQ, kb.IAdd(dst, kb.C1), kb.LoadLocal(kb.TU32, p1))
	})

	kb.If(kb.ULt(st.lid, kb.M.ConstantU32(kb.TU32, 64)), func() {
		kb.StoreSharedF32(st.rowM, st.ptrRM, st.lid, st.cNegInf)
		kb.StoreSharedF32(st.rowL, st.ptrRL, st.lid, kb.CF0)
	})
	kb.WorkgroupBarrier()

	c63 := kb.M.ConstantU32(kb.TU32, 63)
	cNot15 := kb.M.ConstantU32(kb.TU32, ^uint32(15))
	wgMaxQRow := kb.UMin(kb.IAdd(st.wgQ0, c63), kb.ISub(st.batchT, kb.C1))
	st.kEnd = kb.IAdd(kb.IAdd(st.startPos, wgMaxQRow), kb.C1)
	wgMinQEnd := kb.IAdd(kb.IAdd(st.startPos, st.wgQ0), kb.C1)
	useWin := kb.LogAnd(kb.UGt(st.kvWindow, kb.C0), kb.UGt(wgMinQEnd, st.kvWindow))
	return kb.Select(kb.TU32, useWin, kb.BitAnd(kb.ISub(wgMinQEnd, st.kvWindow), cNot15), kb.C0)
}

func (st *flashAttnState) emitKVLoad(k0 uint32) {
	kb := st.kb
	dU64 := kb.SubLane()
	c32U64 := kb.M.ConstantU64(kb.TU64, 32)
	for rStep := range uint32(4) {
		kLoc := kb.IAdd(st.wave, kb.M.ConstantU32(kb.TU32, rStep*4))
		kPos := kb.IAdd(k0, kLoc)
		kLo := kb.DeclareLocal(kb.TU32)
		kHi := kb.DeclareLocal(kb.TU32)
		vLo := kb.DeclareLocal(kb.TU32)
		vHi := kb.DeclareLocal(kb.TU32)
		kb.StoreLocal(kLo, kb.C0)
		kb.StoreLocal(kHi, kb.C0)
		kb.StoreLocal(vLo, kb.C0)
		kb.StoreLocal(vHi, kb.C0)
		kb.If(kb.ULt(kPos, st.kEnd), func() {
			slot := kb.UMod(kPos, st.kvCap)
			kvIdx := kb.IAdd(kb.IAdd(kb.IMul(slot, st.kvU64Dim), st.hkU64Off), dU64)
			k64 := kb.LoadU64(st.kCacheU64, kvIdx)
			v64 := kb.LoadU64(st.vCacheU64, kvIdx)
			kb.StoreLocal(kLo, kb.U64ToU32(k64))
			kb.StoreLocal(kHi, kb.U64ToU32(kb.ShrU64(k64, c32U64)))
			kb.StoreLocal(vLo, kb.U64ToU32(v64))
			kb.StoreLocal(vHi, kb.U64ToU32(kb.ShrU64(v64, c32U64)))
		})
		dst := kb.IAdd(kb.IMul(kLoc, st.c68), kb.Shl(dU64, kb.C1))
		kb.StoreSharedU32(st.smK, st.ptrK, dst, kb.LoadLocal(kb.TU32, kLo))
		kb.StoreSharedU32(st.smK, st.ptrK, kb.IAdd(dst, kb.C1), kb.LoadLocal(kb.TU32, kHi))
		kb.StoreSharedU32(st.smV, st.ptrV, dst, kb.LoadLocal(kb.TU32, vLo))
		kb.StoreSharedU32(st.smV, st.ptrV, kb.IAdd(dst, kb.C1), kb.LoadLocal(kb.TU32, vHi))
	}
	kb.WorkgroupBarrier()
}

func (st *flashAttnState) emitScoresAndSoftmax(k0 uint32) {
	kb := st.kb
	sAcc := st.cNullC
	qWaveRowOff := kb.IMul(kb.Shl(st.wave, kb.C4), st.c68)
	for d := range uint32(faHeadTile) {
		kOff := kb.M.ConstantU32(kb.TU32, d*8)
		pq := st.acPtr(st.ptrQ, st.smQ, kb.IAdd(qWaveRowOff, kOff))
		pk := st.acPtr(st.ptrK, st.smK, kOff)
		qMat := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixLoadKHR, st.tMatA, qMat, pq, st.cRowMajor, st.c68, MemAccessNonPrivatePointer)
		kMat := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixLoadKHR, st.tMatB, kMat, pk, st.cColMaj, st.c68, MemAccessNonPrivatePointer)
		nxt := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixMulAddKHR, st.tMatC, nxt, qMat, kMat, sAcc)
		sAcc = nxt
	}
	kb.M.Op(OpCooperativeMatrixStoreKHR, st.ptrSWave, sAcc, st.cRowMajor, kb.C16, MemAccessNonPrivatePointer)
	kb.SubgroupBarrier()

	noWin := kb.IEq(st.kvWindow, kb.C0)
	rowOk := kb.ULt(st.qRow, st.batchT)
	sRowBase := kb.IAdd(st.sWaveOff, kb.Shl(st.rLoc, kb.C4))

	var sv [8]uint32
	var valid [8]uint32
	lMax := st.cNegInf
	for j := range uint32(8) {
		col := kb.IAdd(st.cHalf, kb.M.ConstantU32(kb.TU32, j))
		kPos := kb.IAdd(k0, col)
		causal := kb.LogNot(kb.UGt(kPos, st.qPos))
		inWin := kb.LogOr(noWin, kb.UGt(kb.IAdd(kPos, st.kvWindow), st.qPos))
		ok := kb.LogAnd(rowOk, kb.LogAnd(causal, inWin))
		valid[j] = ok
		v := kb.Select(kb.TF32, ok, kb.LoadSharedF32(st.smS, st.ptrS, kb.IAdd(sRowBase, col)), st.cNegInf)
		sv[j] = v
		lMax = kb.FMax(lMax, v)
	}
	mTile := kb.FMax(lMax, kb.SubgroupShuffleXorF32(lMax, kb.C16))
	mOld := kb.LoadSharedF32(st.rowM, st.ptrRM, st.rmIdx)
	mNew := kb.FMax(mOld, mTile)
	hasValid := kb.FGt(mNew, st.cNegHuge)
	oldValid := kb.FGt(mOld, st.cNegHuge)
	alpha := kb.Select(kb.TF32, kb.LogAnd(oldValid, hasValid), kb.Exp(kb.FSub(mOld, mNew)), kb.CF0)

	var pv [8]uint32
	lSum := kb.CF0
	for j := range uint32(8) {
		ev := kb.Select(kb.TF32, kb.LogAnd(valid[j], hasValid), kb.Exp(kb.FSub(sv[j], mNew)), kb.CF0)
		pv[j] = ev
		lSum = kb.FAdd(lSum, ev)
	}
	tileSum := kb.FAdd(lSum, kb.SubgroupShuffleXorF32(lSum, kb.C16))
	lNew := kb.FMA(kb.LoadSharedF32(st.rowL, st.ptrRL, st.rmIdx), alpha, tileSum)
	kb.If(kb.IEq(kb.Shr(st.lane, kb.C4), kb.C0), func() {
		kb.StoreSharedF32(st.rowM, st.ptrRM, st.rmIdx, mNew)
		kb.StoreSharedF32(st.rowL, st.ptrRL, st.rmIdx, lNew)
	})
	pRowBase := kb.IAdd(st.pWaveOff, kb.IAdd(kb.Shl(st.rLoc, kb.C3), kb.Shr(st.cHalf, kb.C1)))
	for j := range uint32(4) {
		kb.StoreSharedU32(st.smP, st.ptrP, kb.IAdd(pRowBase, kb.M.ConstantU32(kb.TU32, j)), kb.PackHalf2x16(pv[j*2], pv[j*2+1]))
	}
	kb.SubgroupBarrier()

	diff := kb.Select(kb.TF32, oldValid, kb.FAbs(kb.FSub(alpha, kb.CF1)), kb.CF0)
	needRescale := kb.FGt(kb.SubgroupFMax(diff), kb.CF0)
	kb.If(needRescale, func() {
		for d := range faHeadTile {
			oCur := kb.M.NewID()
			kb.M.Op(OpLoad, st.tMatC, oCur, st.vO[d])
			kb.M.Op(OpCooperativeMatrixStoreKHR, st.ptrSWave, oCur, st.cRowMajor, kb.C16, MemAccessNonPrivatePointer)
			kb.SubgroupBarrier()
			for j := range uint32(8) {
				oi := kb.IAdd(sRowBase, kb.IAdd(st.cHalf, kb.M.ConstantU32(kb.TU32, j)))
				kb.StoreSharedF32(st.smS, st.ptrS, oi, kb.FMul(kb.LoadSharedF32(st.smS, st.ptrS, oi), alpha))
			}
			kb.SubgroupBarrier()
			oScaled := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, st.tMatC, oScaled, st.ptrSWave, st.cRowMajor, kb.C16, MemAccessNonPrivatePointer)
			kb.M.Op(OpStore, st.vO[d], oScaled)
		}
	})
}

func (st *flashAttnState) emitAccumPV() {
	kb := st.kb
	pMat := kb.M.NewID()
	kb.M.Op(OpCooperativeMatrixLoadKHR, st.tMatA, pMat, st.ptrPWave, st.cRowMajor, kb.C8, MemAccessNonPrivatePointer)
	for d := range faHeadTile {
		pv := st.acPtr(st.ptrV, st.smV, kb.M.ConstantU32(kb.TU32, uint32(d*8)))
		vMat := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixLoadKHR, st.tMatB, vMat, pv, st.cRowMajor, st.c68, MemAccessNonPrivatePointer)
		oCur := kb.M.NewID()
		kb.M.Op(OpLoad, st.tMatC, oCur, st.vO[d])
		oNew := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixMulAddKHR, st.tMatC, oNew, pMat, vMat, oCur)
		kb.M.Op(OpStore, st.vO[d], oNew)
	}
	kb.WorkgroupBarrier()
}

func (st *flashAttnState) emitEpilogue() {
	kb := st.kb
	lVal := kb.LoadSharedF32(st.rowL, st.ptrRL, st.rmIdx)
	invL := kb.Select(kb.TF32, kb.FGt(lVal, kb.CF0), kb.FDiv(kb.CF1, lVal), kb.CF0)
	sRowBase := kb.IAdd(st.sWaveOff, kb.Shl(st.rLoc, kb.C4))
	outRowBase := kb.IAdd(kb.IMul(kb.IAdd(kb.IMul(kb.IAdd(st.rowOff, st.qRow), st.nHead), st.h), kb.C32), kb.Shr(st.cHalf, kb.C2))
	rowOk := kb.ULt(st.qRow, st.batchT)

	for d := range faHeadTile {
		oCur := kb.M.NewID()
		kb.M.Op(OpLoad, st.tMatC, oCur, st.vO[d])
		kb.M.Op(OpCooperativeMatrixStoreKHR, st.ptrSWave, oCur, st.cRowMajor, kb.C16, MemAccessNonPrivatePointer)
		kb.SubgroupBarrier()
		kb.If(rowOk, func() {
			sBase := kb.IAdd(sRowBase, st.cHalf)
			oBase := kb.IAdd(outRowBase, kb.M.ConstantU32(kb.TU32, uint32(d*4)))
			for v := range uint32(2) {
				sb := kb.IAdd(sBase, kb.M.ConstantU32(kb.TU32, v*4))
				vec := makeVec4(kb,
					kb.FMul(kb.LoadSharedF32(st.smS, st.ptrS, sb), invL),
					kb.FMul(kb.LoadSharedF32(st.smS, st.ptrS, kb.IAdd(sb, kb.C1)), invL),
					kb.FMul(kb.LoadSharedF32(st.smS, st.ptrS, kb.IAdd(sb, kb.C2)), invL),
					kb.FMul(kb.LoadSharedF32(st.smS, st.ptrS, kb.IAdd(sb, kb.C3)), invL),
				)
				kb.StoreVec4F32(st.outV4, kb.IAdd(oBase, kb.M.ConstantU32(kb.TU32, v)), vec)
			}
		})
		kb.SubgroupBarrier()
	}
}

// BuildFlashAttnPrefill computes causal + SWA tiled GQA FlashAttention (head_dim=128)
// using 16x16x16 FP16->FP32 Cooperative Matrix WMMA over the FP16 KV cache.
// Dispatch: gx = (BatchT+63)/64, gy = NHead, gz = 1, local_size_x = 128.
func BuildFlashAttnPrefill() []uint32 {
	st := newFlashAttnState()
	kStart := st.emitPrologue()
	st.kb.ForU32DontUnroll(kStart, st.kEnd, st.kb.C16, func(k0 uint32) {
		st.emitKVLoad(k0)
		st.emitScoresAndSoftmax(k0)
		st.emitAccumPV()
	})
	st.emitEpilogue()
	return st.kb.EndMain()
}
