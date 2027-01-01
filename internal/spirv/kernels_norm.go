package spirv

// RMSNormPC is the push-constant layout for BuildRMSNorm (32 bytes).
type RMSNormPC struct {
	AddrX   uint64
	AddrW   uint64
	AddrOut uint64
	N       uint32
	Eps     float32
}

// PostNormAddPC is the push-constant layout for BuildPostNormAdd (32 bytes).
type PostNormAddPC struct {
	AddrRes uint64
	AddrX   uint64
	AddrW   uint64
	N       uint32
	Eps     float32
}

type normSMEM struct {
	smem, ptrElem uint32
}

func emitWGInvRMS(kb *KernelBuilder, sm normSMEM, xF32, n, eps, tid uint32) uint32 {
	c256 := kb.M.ConstantU32(kb.TU32, 256)

	sumSq := kb.DeclareLocal(kb.TF32)
	kb.StoreLocal(sumSq, kb.CF0)
	kb.ForU32DontUnroll(tid, n, c256, func(i uint32) {
		v := kb.LoadF32(xF32, i)
		kb.StoreLocal(sumSq, kb.FMA(v, v, kb.LoadLocal(kb.TF32, sumSq)))
	})
	wSum := kb.SubgroupFAdd(kb.LoadLocal(kb.TF32, sumSq))
	wave := kb.Shr(tid, kb.C5)
	lane := kb.SubLane()
	kb.If(kb.IEq(lane, kb.C0), func() {
		kb.StoreSharedF32(sm.smem, sm.ptrElem, wave, wSum)
	})
	kb.WorkgroupBarrier()
	kb.If(kb.IEq(wave, kb.C0), func() {
		v := kb.Select(kb.TF32, kb.ULt(lane, kb.C8), kb.LoadSharedF32(sm.smem, sm.ptrElem, kb.UMin(lane, kb.C7)), kb.CF0)
		tot := kb.SubgroupFAdd(v)
		kb.If(kb.IEq(lane, kb.C0), func() {
			mean := kb.FDiv(tot, kb.U32ToF32(n))
			inv := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(mean, eps)))
			kb.StoreSharedF32(sm.smem, sm.ptrElem, kb.C0, inv)
		})
	})
	kb.WorkgroupBarrier()
	return kb.LoadSharedF32(sm.smem, sm.ptrElem, kb.C0)
}

// BuildRMSNorm computes out[i] = x[i] * rsqrt(mean(x^2)+eps) * w[i].
// Dispatch: gx = 1, gy = 1, gz = 1, local_size_x = 256.
func BuildRMSNorm() []uint32 {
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
	c256 := kb.M.ConstantU32(kb.TU32, 256)

	inv := emitWGInvRMS(kb, normSMEM{smem, ptrElem}, xF32, n, eps, tid)
	kb.ForU32DontUnroll(tid, n, c256, func(i uint32) {
		xv := kb.LoadF32(xF32, i)
		wv := kb.LoadF32(wF32, i)
		kb.StoreF32(outF32, i, kb.FMul(kb.FMul(xv, inv), wv))
	})
	return kb.EndMain()
}

// BuildPostNormAdd computes res[i] += x[i] * rsqrt(mean(x^2)+eps) * w[i].
// Dispatch: gx = 1, gy = 1, gz = 1, local_size_x = 256.
func BuildPostNormAdd() []uint32 {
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
	c256 := kb.M.ConstantU32(kb.TU32, 256)

	inv := emitWGInvRMS(kb, normSMEM{smem, ptrElem}, xF32, n, eps, tid)
	kb.ForU32DontUnroll(tid, n, c256, func(i uint32) {
		rv := kb.LoadF32(resF32, i)
		xv := kb.LoadF32(xF32, i)
		wv := kb.LoadF32(wF32, i)
		kb.StoreF32(resF32, i, kb.FMA(kb.FMul(xv, inv), wv, rv))
	})
	return kb.EndMain()
}
