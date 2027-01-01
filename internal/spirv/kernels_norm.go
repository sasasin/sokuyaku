package spirv

// RMSNormPC is the push-constant layout for BuildRMSNorm (32 bytes).
type RMSNormPC struct {
	AddrX   uint64
	AddrW   uint64
	AddrOut uint64
	N       uint32
	Eps     float32
}

// PostNormAddRMSNormPC is the push-constant layout for BuildPostNormAddRMSNorm and BuildPostNormAddRMSNormBatch (48 bytes).
type PostNormAddRMSNormPC struct {
	AddrRes   uint64
	AddrX     uint64
	AddrWPost uint64
	AddrWNorm uint64
	AddrOut   uint64
	N         uint32
	Eps       float32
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

type fusedNormArgs struct {
	resF32, xF32, wPost, wNorm, outF32 uint32
	base, n, eps, tid                  uint32
}

func emitPostNormAddRMSNorm(kb *KernelBuilder, sm normSMEM, a fusedNormArgs) {
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	invPost := emitWGInvRMSOffset(kb, sm, normRowArgs{xF32: a.xF32, base: a.base, n: a.n, eps: a.eps, tid: a.tid})

	sumSq := kb.DeclareLocal(kb.TF32)
	kb.StoreLocal(sumSq, kb.CF0)
	kb.ForU32DontUnroll(a.tid, a.n, c256, func(i uint32) {
		idx := kb.IAdd(a.base, i)
		r := kb.FMA(kb.FMul(kb.LoadF32(a.xF32, idx), invPost), kb.LoadF32(a.wPost, i), kb.LoadF32(a.resF32, idx))
		kb.StoreF32(a.resF32, idx, r)
		kb.StoreLocal(sumSq, kb.FMA(r, r, kb.LoadLocal(kb.TF32, sumSq)))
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
	invNext := kb.LoadSharedF32(sm.smem, sm.ptrElem, kb.C0)

	kb.ForU32DontUnroll(a.tid, a.n, c256, func(i uint32) {
		idx := kb.IAdd(a.base, i)
		r := kb.LoadF32(a.resF32, idx)
		kb.StoreF32(a.outF32, idx, kb.FMul(kb.FMul(r, invNext), kb.LoadF32(a.wNorm, i)))
	})
}

// BuildPostNormAddRMSNorm fuses res[i] += rmsnorm(x)[i]*wPost[i] with the following out[i] = rmsnorm(res)[i]*wNorm[i].
// Dispatch: gx = 1, gy = 1, gz = 1, local_size_x = 256.
func BuildPostNormAddRMSNorm() []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeF32}
	offsets := []uint32{0, 8, 16, 24, 32, 40, 44}
	kb := NewKernelBuilder(256, types, offsets, true)
	smem, ptrElem := kb.DeclareWorkgroupF32(8)
	kb.BeginMain(256)

	emitPostNormAddRMSNorm(kb, normSMEM{smem, ptrElem}, fusedNormArgs{
		resF32: kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64)),
		xF32:   kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64)),
		wPost:  kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64)),
		wNorm:  kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64)),
		outF32: kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(4, kb.TU64)),
		base:   kb.C0,
		n:      kb.LoadPC(5, kb.TU32),
		eps:    kb.LoadPC(6, kb.TF32),
		tid:    kb.LocalIdx(),
	})
	return kb.EndMain()
}
