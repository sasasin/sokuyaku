package spirv

// SwiGLUPC is the push-constant layout for BuildSwiGLU (24 bytes).
type SwiGLUPC struct {
	AddrGU  uint64
	AddrOut uint64
	N       uint32
	Pad0    uint32
}

// GateUpSwiGLUQ4KPC is the push-constant layout for BuildGateUpSwiGLUQ4K (32 bytes).
type GateUpSwiGLUQ4KPC struct {
	AddrW   uint64
	AddrX   uint64
	AddrOut uint64
	DFF     uint32
	Cols    uint32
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

// BuildGateUpSwiGLUQ4K computes out[r] = silu(dot(W[r], x)) * dot(W[r + DFF], x) for SoA Q4_K weight matrix W [2*DFF, Cols].
// Uses 8 lanes/block (4 blocks/wave) with 128-bit LoadVec4U32NT and shared x loads across gate and up rows.
// Dispatch: gx = (DFF+3)/4, gy = 1, gz = 1, local_size_x = 128.
func BuildGateUpSwiGLUQ4K() []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}
	offsets := []uint32{0, 8, 16, 24, 28}
	kb := NewKernelBuilder(128, types, offsets, true)
	kb.BeginMain(128)

	wAddr := kb.LoadPC(0, kb.TU64)
	xV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(1, kb.TU64))
	outF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	dFF := kb.LoadPC(3, kb.TU32)
	cols := kb.LoadPC(4, kb.TU32)

	nBlocks := kb.Shr(cols, kb.C8)
	bufs := emitQ4KSoABufs(kb, wAddr, kb.IMul(kb.Shl(dFF, kb.C1), nBlocks))

	wave := kb.Shr(kb.LocalIdx(), kb.C5)
	lane := kb.SubLane()
	row := kb.IAdd(kb.Shl(kb.WGIdX(), kb.C2), wave)

	kb.If(kb.ULt(row, dFF), func() {
		gBlk := kb.IMul(row, nBlocks)
		uBlk := kb.IMul(kb.IAdd(row, dFF), nBlocks)
		gVal, uVal := emitQ4KSoA2RowDot(kb, bufs, q4kSoA2RowReq{xV4: xV4, r0Blk: gBlk, r1Blk: uBlk, nBlocks: nBlocks, lane: lane})
		kb.If(kb.IEq(lane, kb.C0), func() {
			silu := kb.FMul(gVal, kb.Sigmoid(gVal))
			kb.StoreF32(outF32, row, kb.FMul(silu, uVal))
		})
	})
	return kb.EndMain()
}
