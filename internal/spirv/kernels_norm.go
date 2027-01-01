package spirv

// RMSNormPC is the push-constant layout for BuildRMSNorm and BuildRMSNormBatch (32 bytes).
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
	smemX, ptrX   uint32
}

const normCacheMaxF32 = 4096

func emitWGReduceSumSq(kb *KernelBuilder, sm normSMEM, sumSq, n, eps, tid uint32) uint32 {
	wSum := kb.SubgroupFAdd(sumSq)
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

func emitStoreSMEMVec4(kb *KernelBuilder, sm normSMEM, idx, v uint32) {
	kb.StoreSharedF32(sm.smemX, sm.ptrX, idx, kb.Extract(kb.TF32, v, 0))
	kb.StoreSharedF32(sm.smemX, sm.ptrX, kb.IAdd(idx, kb.C1), kb.Extract(kb.TF32, v, 1))
	kb.StoreSharedF32(sm.smemX, sm.ptrX, kb.IAdd(idx, kb.C2), kb.Extract(kb.TF32, v, 2))
	kb.StoreSharedF32(sm.smemX, sm.ptrX, kb.IAdd(idx, kb.C3), kb.Extract(kb.TF32, v, 3))
}

func emitLoadSMEMVec4(kb *KernelBuilder, sm normSMEM, idx uint32) uint32 {
	v := kb.M.NewID()
	kb.M.Op(OpCompositeConstruct, kb.TVec4F32, v,
		kb.LoadSharedF32(sm.smemX, sm.ptrX, idx),
		kb.LoadSharedF32(sm.smemX, sm.ptrX, kb.IAdd(idx, kb.C1)),
		kb.LoadSharedF32(sm.smemX, sm.ptrX, kb.IAdd(idx, kb.C2)),
		kb.LoadSharedF32(sm.smemX, sm.ptrX, kb.IAdd(idx, kb.C3)))
	return v
}

func makeVec4(kb *KernelBuilder, a, b, c, d uint32) uint32 {
	v := kb.M.NewID()
	kb.M.Op(OpCompositeConstruct, kb.TVec4F32, v, a, b, c, d)
	return v
}

type rmsNormVec4Args struct {
	xV4, wV4, outV4 uint32
	baseV4, n, eps  uint32
	tid             uint32
}

func emitRMSNormVec4(kb *KernelBuilder, sm normSMEM, a rmsNormVec4Args) {
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	nV4 := kb.Shr(a.n, kb.C2)
	sumSq := kb.DeclareLocal(kb.TF32)
	kb.StoreLocal(sumSq, kb.CF0)

	kb.ForU32DontUnroll(a.tid, nV4, c256, func(i4 uint32) {
		v := kb.LoadVec4F32(a.xV4, kb.IAdd(a.baseV4, i4))
		emitStoreSMEMVec4(kb, sm, kb.Shl(i4, kb.C2), v)
		s := kb.LoadLocal(kb.TF32, sumSq)
		for k := range uint32(4) {
			c := kb.Extract(kb.TF32, v, k)
			s = kb.FMA(c, c, s)
		}
		kb.StoreLocal(sumSq, s)
	})
	inv := emitWGReduceSumSq(kb, sm, kb.LoadLocal(kb.TF32, sumSq), a.n, a.eps, a.tid)

	kb.ForU32DontUnroll(a.tid, nV4, c256, func(i4 uint32) {
		xv := emitLoadSMEMVec4(kb, sm, kb.Shl(i4, kb.C2))
		wv := kb.LoadVec4F32(a.wV4, i4)
		var out [4]uint32
		for k := range uint32(4) {
			out[k] = kb.FMul(kb.FMul(kb.Extract(kb.TF32, xv, k), inv), kb.Extract(kb.TF32, wv, k))
		}
		kb.StoreVec4F32(a.outV4, kb.IAdd(a.baseV4, i4), makeVec4(kb, out[0], out[1], out[2], out[3]))
	})
}

// BuildRMSNorm computes out[i] = x[i] * rsqrt(mean(x^2)+eps) * w[i] using 128-bit vec4 loads and LDS caching.
// Dispatch: gx = 1, gy = 1, gz = 1, local_size_x = 256.
func BuildRMSNorm() []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeF32}
	offsets := []uint32{0, 8, 16, 24, 28}
	kb := NewKernelBuilder(256, types, offsets, true)
	smem, ptrElem := kb.DeclareWorkgroupF32(8)
	smemX, ptrX := kb.DeclareWorkgroupF32(normCacheMaxF32)
	kb.BeginMain(256)

	emitRMSNormVec4(kb, normSMEM{smem, ptrElem, smemX, ptrX}, rmsNormVec4Args{
		xV4:    kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(0, kb.TU64)),
		wV4:    kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(1, kb.TU64)),
		outV4:  kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(2, kb.TU64)),
		baseV4: kb.C0,
		n:      kb.LoadPC(3, kb.TU32),
		eps:    kb.LoadPC(4, kb.TF32),
		tid:    kb.LocalIdx(),
	})
	return kb.EndMain()
}

type fusedNormArgs struct {
	resF32, xF32, wPost, wNorm, outF32 uint32
	baseV4, n, eps, tid                uint32
}

func emitPostNormAddRMSNorm(kb *KernelBuilder, sm normSMEM, a fusedNormArgs) {
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	nV4 := kb.Shr(a.n, kb.C2)

	sumSq0 := kb.DeclareLocal(kb.TF32)
	kb.StoreLocal(sumSq0, kb.CF0)
	kb.ForU32DontUnroll(a.tid, nV4, c256, func(i4 uint32) {
		xv := kb.LoadVec4F32(a.xF32, kb.IAdd(a.baseV4, i4))
		emitStoreSMEMVec4(kb, sm, kb.Shl(i4, kb.C2), xv)
		s := kb.LoadLocal(kb.TF32, sumSq0)
		for k := range uint32(4) {
			c := kb.Extract(kb.TF32, xv, k)
			s = kb.FMA(c, c, s)
		}
		kb.StoreLocal(sumSq0, s)
	})
	invPost := emitWGReduceSumSq(kb, sm, kb.LoadLocal(kb.TF32, sumSq0), a.n, a.eps, a.tid)

	sumSq1 := kb.DeclareLocal(kb.TF32)
	kb.StoreLocal(sumSq1, kb.CF0)
	kb.ForU32DontUnroll(a.tid, nV4, c256, func(i4 uint32) {
		idxV4 := kb.IAdd(a.baseV4, i4)
		sIdx := kb.Shl(i4, kb.C2)
		xv := emitLoadSMEMVec4(kb, sm, sIdx)
		wp := kb.LoadVec4F32(a.wPost, i4)
		rv := kb.LoadVec4F32(a.resF32, idxV4)
		var r [4]uint32
		s := kb.LoadLocal(kb.TF32, sumSq1)
		for k := range uint32(4) {
			r[k] = kb.FMA(kb.FMul(kb.Extract(kb.TF32, xv, k), invPost), kb.Extract(kb.TF32, wp, k), kb.Extract(kb.TF32, rv, k))
			s = kb.FMA(r[k], r[k], s)
		}
		rVec := makeVec4(kb, r[0], r[1], r[2], r[3])
		kb.StoreVec4F32(a.resF32, idxV4, rVec)
		emitStoreSMEMVec4(kb, sm, sIdx, rVec)
		kb.StoreLocal(sumSq1, s)
	})
	invNext := emitWGReduceSumSq(kb, sm, kb.LoadLocal(kb.TF32, sumSq1), a.n, a.eps, a.tid)

	kb.ForU32DontUnroll(a.tid, nV4, c256, func(i4 uint32) {
		rv := emitLoadSMEMVec4(kb, sm, kb.Shl(i4, kb.C2))
		wn := kb.LoadVec4F32(a.wNorm, i4)
		var out [4]uint32
		for k := range uint32(4) {
			out[k] = kb.FMul(kb.FMul(kb.Extract(kb.TF32, rv, k), invNext), kb.Extract(kb.TF32, wn, k))
		}
		kb.StoreVec4F32(a.outF32, kb.IAdd(a.baseV4, i4), makeVec4(kb, out[0], out[1], out[2], out[3]))
	})
}

// BuildPostNormAddRMSNorm fuses res += rmsnorm(x)*wPost with out = rmsnorm(res)*wNorm using vec4 loads and LDS caching.
// Dispatch: gx = 1, gy = 1, gz = 1, local_size_x = 256.
func BuildPostNormAddRMSNorm() []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeF32}
	offsets := []uint32{0, 8, 16, 24, 32, 40, 44}
	kb := NewKernelBuilder(256, types, offsets, true)
	smem, ptrElem := kb.DeclareWorkgroupF32(8)
	smemX, ptrX := kb.DeclareWorkgroupF32(normCacheMaxF32)
	kb.BeginMain(256)

	emitPostNormAddRMSNorm(kb, normSMEM{smem, ptrElem, smemX, ptrX}, fusedNormArgs{
		resF32: kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(0, kb.TU64)),
		xF32:   kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(1, kb.TU64)),
		wPost:  kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(2, kb.TU64)),
		wNorm:  kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(3, kb.TU64)),
		outF32: kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(4, kb.TU64)),
		baseV4: kb.C0,
		n:      kb.LoadPC(5, kb.TU32),
		eps:    kb.LoadPC(6, kb.TF32),
		tid:    kb.LocalIdx(),
	})
	return kb.EndMain()
}
