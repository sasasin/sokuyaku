package spirv

// RepackSoAPC is the push-constant layout for BuildRepackQ4KSoA and BuildRepackQ6KSoA (24 bytes).
type RepackSoAPC struct {
	AddrSrc uint64
	AddrDst uint64
	NSB     uint32
	Pad0    uint32
}

type q4kSoABufs struct {
	qsV4   uint32
	qsU32  uint32
	hdrV4  uint32
	hdrU32 uint32
}

type q6kSoABufs struct {
	qlV4  uint32
	qlU16 uint32
	qhV4  uint32
	qhU16 uint32
	scV4  uint32
	scU16 uint32
	dU16  uint32
}

func align256SPIRV(kb *KernelBuilder, n uint32) uint32 {
	c255 := kb.M.ConstantU32(kb.TU32, 255)
	cNot255 := kb.M.ConstantU32(kb.TU32, ^uint32(255))
	return kb.BitAnd(kb.IAdd(n, c255), cNot255)
}

func emitQ4KSoABufs(kb *KernelBuilder, wAddrU64, nsb uint32) q4kSoABufs {
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	qsBytes := align256SPIRV(kb, kb.IMul(nsb, c128))
	hdrAddr := kb.IAddU64(wAddrU64, kb.U32ToU64(qsBytes))
	return q4kSoABufs{
		qsV4:   kb.U64ToBuf(kb.PtrBufVec4U32, wAddrU64),
		qsU32:  kb.U64ToBuf(kb.PtrBufU32, wAddrU64),
		hdrV4:  kb.U64ToBuf(kb.PtrBufVec4U32, hdrAddr),
		hdrU32: kb.U64ToBuf(kb.PtrBufU32, hdrAddr),
	}
}

func emitQ6KSoABufs(kb *KernelBuilder, wAddrU64, nsb uint32) q6kSoABufs {
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	qhOff := align256SPIRV(kb, kb.IMul(nsb, c128))
	scOff := kb.IAdd(qhOff, align256SPIRV(kb, kb.IMul(nsb, c64)))
	dOff := kb.IAdd(scOff, align256SPIRV(kb, kb.Shl(nsb, kb.C4)))
	qhAddr := kb.IAddU64(wAddrU64, kb.U32ToU64(qhOff))
	scAddr := kb.IAddU64(wAddrU64, kb.U32ToU64(scOff))
	dAddr := kb.IAddU64(wAddrU64, kb.U32ToU64(dOff))
	return q6kSoABufs{
		qlV4:  kb.U64ToBuf(kb.PtrBufVec4U32, wAddrU64),
		qlU16: kb.U64ToBuf(kb.PtrBufU16, wAddrU64),
		qhV4:  kb.U64ToBuf(kb.PtrBufVec4U32, qhAddr),
		qhU16: kb.U64ToBuf(kb.PtrBufU16, qhAddr),
		scV4:  kb.U64ToBuf(kb.PtrBufVec4U32, scAddr),
		scU16: kb.U64ToBuf(kb.PtrBufU16, scAddr),
		dU16:  kb.U64ToBuf(kb.PtrBufU16, dAddr),
	}
}

// BuildRepackQ4KSoA repacks AoS Q4_K superblocks (144 B each) into aligned SoA (qs[128B], hdr[16B]).
// Dispatch: gx = (NSB+3)/4, gy = 1, gz = 1, local_size_x = 128.
func BuildRepackQ4KSoA() []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}
	offsets := []uint32{0, 8, 16, 20}
	kb := NewKernelBuilder(128, types, offsets, true)
	kb.BeginMain(128)

	srcU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(0, kb.TU64))
	dstAddr := kb.LoadPC(1, kb.TU64)
	nsb := kb.LoadPC(2, kb.TU32)
	bufs := emitQ4KSoABufs(kb, dstAddr, nsb)

	wave := kb.Shr(kb.LocalIdx(), kb.C5)
	lane := kb.SubLane()
	sb := kb.IAdd(kb.Shl(kb.WGIdX(), kb.C2), wave)

	kb.If(kb.ULt(sb, nsb), func() {
		c36 := kb.M.ConstantU32(kb.TU32, 36)
		srcBase := kb.IMul(sb, c36)
		kb.StoreU32(bufs.qsU32, kb.IAdd(kb.Shl(sb, kb.C5), lane), kb.LoadU32(srcU32, kb.IAdd(kb.IAdd(srcBase, kb.C4), lane)))
		kb.If(kb.ULt(lane, kb.C4), func() {
			kb.StoreU32(bufs.hdrU32, kb.IAdd(kb.Shl(sb, kb.C2), lane), kb.LoadU32(srcU32, kb.IAdd(srcBase, lane)))
		})
	})
	return kb.EndMain()
}

// BuildRepackQ6KSoA repacks AoS Q6_K superblocks (210 B each) into aligned SoA (ql[128B], qh[64B], sc[16B], d[2B]).
// Dispatch: gx = (NSB+3)/4, gy = 1, gz = 1, local_size_x = 128.
func BuildRepackQ6KSoA() []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}
	offsets := []uint32{0, 8, 16, 20}
	kb := NewKernelBuilder(128, types, offsets, true)
	kb.BeginMain(128)

	srcU16 := kb.U64ToBuf(kb.PtrBufU16, kb.LoadPC(0, kb.TU64))
	dstAddr := kb.LoadPC(1, kb.TU64)
	nsb := kb.LoadPC(2, kb.TU32)
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c96 := kb.M.ConstantU32(kb.TU32, 96)
	c104 := kb.M.ConstantU32(kb.TU32, 104)
	c105 := kb.M.ConstantU32(kb.TU32, 105)
	qhOff := align256SPIRV(kb, kb.IMul(nsb, c128))
	scOff := kb.IAdd(qhOff, align256SPIRV(kb, kb.IMul(nsb, c64)))
	dOff := kb.IAdd(scOff, align256SPIRV(kb, kb.Shl(nsb, kb.C4)))
	qlU32 := kb.U64ToBuf(kb.PtrBufU32, dstAddr)
	qhU32 := kb.U64ToBuf(kb.PtrBufU32, kb.IAddU64(dstAddr, kb.U32ToU64(qhOff)))
	scU32 := kb.U64ToBuf(kb.PtrBufU32, kb.IAddU64(dstAddr, kb.U32ToU64(scOff)))
	dU16 := kb.U64ToBuf(kb.PtrBufU16, kb.IAddU64(dstAddr, kb.U32ToU64(dOff)))

	wave := kb.Shr(kb.LocalIdx(), kb.C5)
	lane := kb.SubLane()
	sb := kb.IAdd(kb.Shl(kb.WGIdX(), kb.C2), wave)

	kb.If(kb.ULt(sb, nsb), func() {
		srcBase := kb.IMul(sb, c105)
		pack2 := func(off uint32) uint32 {
			lo := kb.LoadU16AsU32(srcU16, kb.IAdd(srcBase, off))
			hi := kb.LoadU16AsU32(srcU16, kb.IAdd(srcBase, kb.IAdd(off, kb.C1)))
			return kb.BitOr(lo, kb.Shl(hi, kb.C16))
		}
		lane2 := kb.Shl(lane, kb.C1)
		kb.StoreU32(qlU32, kb.IAdd(kb.Shl(sb, kb.C5), lane), pack2(lane2))
		kb.If(kb.ULt(lane, kb.C16), func() {
			kb.StoreU32(qhU32, kb.IAdd(kb.Shl(sb, kb.C4), lane), pack2(kb.IAdd(c64, lane2)))
		})
		kb.If(kb.ULt(lane, kb.C4), func() {
			kb.StoreU32(scU32, kb.IAdd(kb.Shl(sb, kb.C2), lane), pack2(kb.IAdd(c96, lane2)))
		})
		kb.If(kb.IEq(lane, kb.C0), func() {
			kb.StoreU16FromU32(dU16, sb, kb.LoadU16AsU32(srcU16, kb.IAdd(srcBase, c104)))
		})
	})
	return kb.EndMain()
}
