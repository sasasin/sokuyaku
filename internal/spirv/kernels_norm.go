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
	nWaves        uint32
}

const normRegChunks = 4

func emitWGReduceSumSq(kb *KernelBuilder, sm normSMEM, sumSq, n, eps, tid uint32) uint32 {
	wSum := kb.SubgroupFAdd(sumSq)
	wave := kb.Shr(tid, kb.C5)
	lane := kb.SubLane()
	kb.If(kb.IEq(lane, kb.C0), func() {
		kb.StoreSharedF32(sm.smem, sm.ptrElem, wave, wSum)
	})
	kb.WorkgroupBarrier()
	kb.If(kb.IEq(wave, kb.C0), func() {
		cNW := kb.M.ConstantU32(kb.TU32, sm.nWaves)
		cMax := kb.M.ConstantU32(kb.TU32, sm.nWaves-1)
		v := kb.Select(kb.TF32, kb.ULt(lane, cNW), kb.LoadSharedF32(sm.smem, sm.ptrElem, kb.UMin(lane, cMax)), kb.CF0)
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
	nV4 := kb.Shr(a.n, kb.C2)
	var cache [normRegChunks]uint32
	for k := range normRegChunks {
		cache[k] = kb.DeclareLocal(kb.TVec4F32)
	}
	sumSq := kb.DeclareLocal(kb.TF32)
	kb.StoreLocal(sumSq, kb.CF0)

	for k := range normRegChunks {
		i4 := kb.IAdd(a.tid, kb.M.ConstantU32(kb.TU32, uint32(k*256)))
		kb.If(kb.ULt(i4, nV4), func() {
			v := kb.LoadVec4F32(a.xV4, kb.IAdd(a.baseV4, i4))
			kb.StoreLocal(cache[k], v)
			s := kb.LoadLocal(kb.TF32, sumSq)
			for c := range uint32(4) {
				cv := kb.Extract(kb.TF32, v, c)
				s = kb.FMA(cv, cv, s)
			}
			kb.StoreLocal(sumSq, s)
		})
	}
	inv := emitWGReduceSumSq(kb, sm, kb.LoadLocal(kb.TF32, sumSq), a.n, a.eps, a.tid)

	for k := range normRegChunks {
		i4 := kb.IAdd(a.tid, kb.M.ConstantU32(kb.TU32, uint32(k*256)))
		kb.If(kb.ULt(i4, nV4), func() {
			xv := kb.LoadLocal(kb.TVec4F32, cache[k])
			wv := kb.LoadVec4F32(a.wV4, i4)
			var out [4]uint32
			for c := range uint32(4) {
				out[c] = kb.FMul(kb.FMul(kb.Extract(kb.TF32, xv, c), inv), kb.Extract(kb.TF32, wv, c))
			}
			kb.StoreVec4F32(a.outV4, kb.IAdd(a.baseV4, i4), makeVec4(kb, out[0], out[1], out[2], out[3]))
		})
	}
}

// BuildRMSNorm computes out[i] = x[i] * rsqrt(mean(x^2)+eps) * w[i] using 128-bit vec4 register caching.
// Dispatch: gx = 1, gy = 1, gz = 1, local_size_x = 256.
func BuildRMSNorm() []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeF32}
	offsets := []uint32{0, 8, 16, 24, 28}
	kb := NewKernelBuilder(256, types, offsets, true)
	smem, ptrElem := kb.DeclareWorkgroupF32(8)
	kb.BeginMain(256)

	emitRMSNormVec4(kb, normSMEM{smem, ptrElem, 8}, rmsNormVec4Args{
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
	nV4 := kb.Shr(a.n, kb.C2)
	localX := sm.nWaves * 32
	chunks := int(1024 / localX)
	cache := make([]uint32, chunks)
	for k := range chunks {
		cache[k] = kb.DeclareLocal(kb.TVec4F32)
	}

	sumSq0 := kb.DeclareLocal(kb.TF32)
	kb.StoreLocal(sumSq0, kb.CF0)
	for k := range chunks {
		i4 := kb.IAdd(a.tid, kb.M.ConstantU32(kb.TU32, uint32(k)*localX))
		kb.If(kb.ULt(i4, nV4), func() {
			xv := kb.LoadVec4F32(a.xF32, kb.IAdd(a.baseV4, i4))
			kb.StoreLocal(cache[k], xv)
			s := kb.LoadLocal(kb.TF32, sumSq0)
			for c := range uint32(4) {
				cv := kb.Extract(kb.TF32, xv, c)
				s = kb.FMA(cv, cv, s)
			}
			kb.StoreLocal(sumSq0, s)
		})
	}
	invPost := emitWGReduceSumSq(kb, sm, kb.LoadLocal(kb.TF32, sumSq0), a.n, a.eps, a.tid)

	sumSq1 := kb.DeclareLocal(kb.TF32)
	kb.StoreLocal(sumSq1, kb.CF0)
	for k := range chunks {
		i4 := kb.IAdd(a.tid, kb.M.ConstantU32(kb.TU32, uint32(k)*localX))
		kb.If(kb.ULt(i4, nV4), func() {
			idxV4 := kb.IAdd(a.baseV4, i4)
			xv := kb.LoadLocal(kb.TVec4F32, cache[k])
			wp := kb.LoadVec4F32(a.wPost, i4)
			rv := kb.LoadVec4F32(a.resF32, idxV4)
			var r [4]uint32
			s := kb.LoadLocal(kb.TF32, sumSq1)
			for c := range uint32(4) {
				r[c] = kb.FMA(kb.FMul(kb.Extract(kb.TF32, xv, c), invPost), kb.Extract(kb.TF32, wp, c), kb.Extract(kb.TF32, rv, c))
				s = kb.FMA(r[c], r[c], s)
			}
			rVec := makeVec4(kb, r[0], r[1], r[2], r[3])
			kb.StoreVec4F32(a.resF32, idxV4, rVec)
			kb.StoreLocal(cache[k], rVec)
			kb.StoreLocal(sumSq1, s)
		})
	}
	invNext := emitWGReduceSumSq(kb, sm, kb.LoadLocal(kb.TF32, sumSq1), a.n, a.eps, a.tid)

	for k := range chunks {
		i4 := kb.IAdd(a.tid, kb.M.ConstantU32(kb.TU32, uint32(k)*localX))
		kb.If(kb.ULt(i4, nV4), func() {
			rv := kb.LoadLocal(kb.TVec4F32, cache[k])
			wn := kb.LoadVec4F32(a.wNorm, i4)
			var out [4]uint32
			for c := range uint32(4) {
				out[c] = kb.FMul(kb.FMul(kb.Extract(kb.TF32, rv, c), invNext), kb.Extract(kb.TF32, wn, c))
			}
			kb.StoreVec4F32(a.outF32, kb.IAdd(a.baseV4, i4), makeVec4(kb, out[0], out[1], out[2], out[3]))
		})
	}
}

// BuildPostNormAddRMSNorm fuses res += rmsnorm(x)*wPost with out = rmsnorm(res)*wNorm using 128-bit vec4 register caching.
// Dispatch: gx = 1, gy = 1, gz = 1, local_size_x = 512.
func BuildPostNormAddRMSNorm() []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeF32}
	offsets := []uint32{0, 8, 16, 24, 32, 40, 44}
	kb := NewKernelBuilder(512, types, offsets, true)
	smem, ptrElem := kb.DeclareWorkgroupF32(16)
	kb.BeginMain(512)

	emitPostNormAddRMSNorm(kb, normSMEM{smem, ptrElem, 16}, fusedNormArgs{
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
