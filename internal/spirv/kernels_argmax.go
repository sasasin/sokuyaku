package spirv

// ArgmaxStage1PC is the push-constant layout for BuildArgmaxStage1 (32 bytes).
type ArgmaxStage1PC struct {
	AddrLogits uint64
	AddrVals   uint64
	AddrIdxs   uint64
	N          uint32
	Pad0       uint32
}

// ArgmaxStage2PC is the push-constant layout for BuildArgmaxStage2 (32 bytes).
type ArgmaxStage2PC struct {
	AddrVals uint64
	AddrIdxs uint64
	AddrOut  uint64
	Count    uint32
	Pad0     uint32
}

type argmaxSMEM struct {
	smemV, ptrV, smemI, ptrI uint32
}

func emitWGArgmaxReduce(kb *KernelBuilder, sm argmaxSMEM, bestV, bestI, tid uint32) (val, idx uint32) {
	cMaxU32 := kb.M.ConstantU32(kb.TU32, 0xFFFFFFFF)
	wave := kb.Shr(tid, kb.C5)
	lane := kb.SubLane()

	wMax := kb.SubgroupFMax(bestV)
	candI := kb.Select(kb.TU32, kb.FEq(bestV, wMax), bestI, cMaxU32)
	wIdx := kb.SubgroupUMin(candI)
	kb.If(kb.IEq(lane, kb.C0), func() {
		kb.StoreSharedF32(sm.smemV, sm.ptrV, wave, wMax)
		kb.StoreSharedU32(sm.smemI, sm.ptrI, wave, wIdx)
	})
	kb.WorkgroupBarrier()

	outV := kb.DeclareLocal(kb.TF32)
	outI := kb.DeclareLocal(kb.TU32)
	kb.If(kb.IEq(wave, kb.C0), func() {
		cNegInf := kb.M.ConstantF32(kb.TF32, -3.4028234e+38)
		inRange := kb.ULt(lane, kb.C8)
		slot := kb.UMin(lane, kb.C7)
		lv := kb.Select(kb.TF32, inRange, kb.LoadSharedF32(sm.smemV, sm.ptrV, slot), cNegInf)
		li := kb.Select(kb.TU32, inRange, kb.LoadSharedU32(sm.smemI, sm.ptrI, slot), cMaxU32)
		gMax := kb.SubgroupFMax(lv)
		gCand := kb.Select(kb.TU32, kb.FEq(lv, gMax), li, cMaxU32)
		gIdx := kb.SubgroupUMin(gCand)
		kb.StoreLocal(outV, gMax)
		kb.StoreLocal(outI, gIdx)
	})
	return kb.LoadLocal(kb.TF32, outV), kb.LoadLocal(kb.TU32, outI)
}

// BuildArgmaxStage1 reduces N logits across 256 workgroups into 256 (val, idx) candidates.
// Dispatch: gx = 256, gy = 1, gz = 1, local_size_x = 256.
func BuildArgmaxStage1() []uint32 {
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
	cStride := kb.M.ConstantU32(kb.TU32, 256*256)
	tid := kb.LocalIdx()
	wg := kb.WGIdX()
	gid := kb.GIdX()

	bestV := kb.DeclareLocal(kb.TF32)
	bestI := kb.DeclareLocal(kb.TU32)
	kb.StoreLocal(bestV, cNegInf)
	kb.StoreLocal(bestI, kb.C0)

	kb.ForU32DontUnroll(gid, n, cStride, func(i uint32) {
		v := kb.LoadF32(logits, i)
		curV := kb.LoadLocal(kb.TF32, bestV)
		better := kb.FGt(v, curV)
		kb.StoreLocal(bestV, kb.Select(kb.TF32, better, v, curV))
		kb.StoreLocal(bestI, kb.Select(kb.TU32, better, i, kb.LoadLocal(kb.TU32, bestI)))
	})
	gMax, gIdx := emitWGArgmaxReduce(kb, argmaxSMEM{smemV, ptrV, smemI, ptrI}, kb.LoadLocal(kb.TF32, bestV), kb.LoadLocal(kb.TU32, bestI), tid)
	kb.If(kb.IEq(tid, kb.C0), func() {
		kb.StoreF32(vals, wg, gMax)
		kb.StoreU32(idxs, wg, gIdx)
	})
	return kb.EndMain()
}

// BuildArgmaxStage2 reduces up to 256 (val, idx) candidates into a single winning token ID.
// Dispatch: gx = 1, gy = 1, gz = 1, local_size_x = 256.
func BuildArgmaxStage2() []uint32 {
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
	tid := kb.LocalIdx()
	inRange := kb.ULt(tid, count)
	slot := kb.UMin(tid, kb.ISub(count, kb.C1))
	lv := kb.Select(kb.TF32, inRange, kb.LoadF32(vals, slot), cNegInf)
	li := kb.Select(kb.TU32, inRange, kb.LoadU32(idxs, slot), cMaxU32)

	_, gIdx := emitWGArgmaxReduce(kb, argmaxSMEM{smemV, ptrV, smemI, ptrI}, lv, li, tid)
	kb.If(kb.IEq(tid, kb.C0), func() {
		kb.StoreU32(out, kb.C0, gIdx)
	})
	return kb.EndMain()
}
