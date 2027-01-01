package spirv

// SwiGLUPC is the push-constant layout for BuildSwiGLU (24 bytes).
type SwiGLUPC struct {
	AddrGU  uint64
	AddrOut uint64
	N       uint32
	Pad0    uint32
}

// BuildSwiGLU computes out[i] = silu(gu[i]) * gu[i + N] for i in [0, N).
// Dispatch: gx = (N+255)/256, gy = 1, gz = 1, local_size_x = 256.
func BuildSwiGLU() []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}
	offsets := []uint32{0, 8, 16, 20}
	kb := NewKernelBuilder(256, types, offsets, false)
	kb.BeginMain(256)

	gu := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	out := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	n := kb.LoadPC(2, kb.TU32)
	gid := kb.GIdX()

	kb.If(kb.ULt(gid, n), func() {
		g := kb.LoadF32(gu, gid)
		u := kb.LoadF32(gu, kb.IAdd(gid, n))
		silu := kb.FMul(g, kb.Sigmoid(g))
		kb.StoreF32(out, gid, kb.FMul(silu, u))
	})
	return kb.EndMain()
}
