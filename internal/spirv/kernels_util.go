package spirv

// CopyF32PC is the push-constant layout for BuildCopyF32 (24 bytes).
type CopyF32PC struct {
	AddrSrc uint64
	AddrDst uint64
	N       uint32
	Pad0    uint32
}

// BuildCopyF32 generates a 1D FP32 buffer copy kernel via Buffer Device Address.
// Dispatch: gx = (N+255)/256, gy = 1, gz = 1, local_size_x = 256.
func BuildCopyF32() []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}
	offsets := []uint32{0, 8, 16, 20}
	kb := NewKernelBuilder(256, types, offsets, false)
	kb.BeginMain(256)

	srcBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	dstBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	n := kb.LoadPC(2, kb.TU32)
	gid := kb.GIdX()

	kb.If(kb.ULt(gid, n), func() {
		v := kb.LoadF32(srcBuf, gid)
		kb.StoreF32(dstBuf, gid, v)
	})
	return kb.EndMain()
}
