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

// BuildGateUpSwiGLUQ4K computes out[r] = silu(dot(W[r], x)) * dot(W[r + DFF], x) for Q4_K weight matrix W [2*DFF, Cols].
// Reads x once per superblock across both gate and up rows, eliminating ffnGU traffic and the separate SwiGLU dispatch.
// Dispatch: gx = (DFF+3)/4, gy = 1, gz = 1, local_size_x = 128.
func BuildGateUpSwiGLUQ4K() []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}
	offsets := []uint32{0, 8, 16, 24, 28}
	kb := NewKernelBuilder(128, types, offsets, true)
	kb.BeginMain(128)

	wU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(0, kb.TU64))
	xV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(1, kb.TU64))
	outF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	dFF := kb.LoadPC(3, kb.TU32)
	cols := kb.LoadPC(4, kb.TU32)

	wave := kb.Shr(kb.LocalIdx(), kb.C5)
	lane := kb.SubLane()
	row := kb.IAdd(kb.Shl(kb.WGIdX(), kb.C2), wave)

	kb.If(kb.ULt(row, dFF), func() {
		c36 := kb.M.ConstantU32(kb.TU32, 36)
		c64 := kb.M.ConstantU32(kb.TU32, 64)
		c0F := kb.M.ConstantU32(kb.TU32, 0x0F)
		c24 := kb.M.ConstantU32(kb.TU32, 24)
		shifts := []uint32{kb.C0, kb.C8, kb.C16, c24}

		nBlocks := kb.Shr(cols, kb.C8)
		rowStride := kb.IMul(nBlocks, c36)
		gRowU32 := kb.IMul(row, rowStride)
		uRowU32 := kb.IMul(kb.IAdd(row, dFF), rowStride)
		g := kb.Shr(lane, kb.C3)
		q := kb.BitAnd(lane, kb.C7)
		xvOff := kb.IAdd(kb.Shl(g, kb.C4), q)

		accG := kb.DeclareLocal(kb.TF32)
		accU := kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(accG, kb.CF0)
		kb.StoreLocal(accU, kb.CF0)

		kb.ForU32DontUnroll(kb.C0, nBlocks, kb.C1, func(b uint32) {
			bOff := kb.IMul(b, c36)
			xBase := kb.IAdd(kb.IMul(b, c64), xvOff)
			xv0 := kb.LoadVec4F32(xV4, xBase)
			xv1 := kb.LoadVec4F32(xV4, kb.IAdd(xBase, kb.C8))
			sumG := q4kBlockDotX(kb, q4kRowBlock{wU32: wU32, blk: kb.IAdd(gRowU32, bOff), lane: lane, g: g, c0F: c0F, shifts: shifts}, xv0, xv1, kb.LoadLocal(kb.TF32, accG))
			sumU := q4kBlockDotX(kb, q4kRowBlock{wU32: wU32, blk: kb.IAdd(uRowU32, bOff), lane: lane, g: g, c0F: c0F, shifts: shifts}, xv0, xv1, kb.LoadLocal(kb.TF32, accU))
			kb.StoreLocal(accG, sumG)
			kb.StoreLocal(accU, sumU)
		})
		gVal := kb.SubgroupFAdd(kb.LoadLocal(kb.TF32, accG))
		uVal := kb.SubgroupFAdd(kb.LoadLocal(kb.TF32, accU))
		kb.If(kb.IEq(lane, kb.C0), func() {
			silu := kb.FMul(gVal, kb.Sigmoid(gVal))
			kb.StoreF32(outF32, row, kb.FMul(silu, uVal))
		})
	})
	return kb.EndMain()
}
