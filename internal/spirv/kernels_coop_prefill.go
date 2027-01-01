package spirv

// CoopMatMulPC is the push-constant layout for BuildCoopMatMulQ4K and BuildCoopMatMulQ6K (40 bytes).
// Computes Y[t, row] = dot(W[row], X[t]) for t in [0, BatchT), row in [0, Rows).
type CoopMatMulPC struct {
	AddrW  uint64
	AddrX  uint64
	AddrY  uint64
	Rows   uint32
	Cols   uint32
	BatchT uint32
	Pad0   uint32
}

type coopMat64Ctx struct {
	kb        *KernelBuilder
	tF16      uint32
	tMatA     uint32
	tMatB     uint32
	tMatC     uint32
	cNullC    uint32
	cRowMajor uint32
	cColMajor uint32
	smemX     uint32 // [64][36] u32 (64 fp16 + 8 fp16 pad, bank-conflict free)
	ptrSX     uint32
	smemW     uint32 // [64][36] u32 (64 fp16 + 8 fp16 pad, bank-conflict free)
	ptrSW     uint32
	smemC     uint32 // [4][256] f32 epilogue scratch
	ptrSC     uint32
	smemHdr   uint32 // [64][hdrStride] u32 hoisted block headers (4 for Q4_K, 5 for Q6_K)
	ptrSH     uint32
	hdrStride uint32
}

const (
	cmTileM   = 64
	cmTileN   = 64
	cmTileK   = 64
	cmStrideU = 36 // 32 u32 (64 fp16) + 4 u32 (8 fp16) pad to eliminate power-of-2 LDS bank conflicts
	cmLocal   = 128
)

func newCoopMat64Ctx(hdrStride uint32) *coopMat64Ctx {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32}
	offsets := []uint32{0, 8, 16, 24, 28, 32, 36}
	kb := NewKernelBuilder(cmLocal, types, offsets, true)
	kb.M.Capability(CapFloat16)
	kb.M.Capability(CapCooperativeMatrixKHR)
	kb.M.Extension("SPV_KHR_cooperative_matrix")

	tF16 := kb.M.TypeFloat(16)
	cUseA := kb.M.ConstantU32(kb.TU32, CoopUseMatrixA)
	cUseB := kb.M.ConstantU32(kb.TU32, CoopUseMatrixB)
	cUseC := kb.M.ConstantU32(kb.TU32, CoopUseAccumulator)
	cRowMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutRowMajor)
	cColMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutColMajor)
	tMatA := kb.M.TypeCoopMatrix(tF16, kb.CScopeSub, kb.C16, kb.C16, cUseA)
	tMatB := kb.M.TypeCoopMatrix(tF16, kb.CScopeSub, kb.C16, kb.C16, cUseB)
	tMatC := kb.M.TypeCoopMatrix(kb.TF32, kb.CScopeSub, kb.C16, kb.C16, cUseC)

	smemX, ptrSX := kb.DeclareWorkgroupU32(cmTileM * cmStrideU) // 9,216 B
	smemW, ptrSW := kb.DeclareWorkgroupU32(cmTileN * cmStrideU) // 9,216 B
	smemC, ptrSC := kb.DeclareWorkgroupF32(4 * 256)             // 4,096 B
	smemHdr, ptrSH := kb.DeclareWorkgroupU32(64 * hdrStride)    // 1,024 B or 1,280 B

	return &coopMat64Ctx{
		kb: kb, tF16: tF16, tMatA: tMatA, tMatB: tMatB, tMatC: tMatC,
		cNullC: kb.M.ConstantNull(tMatC), cRowMajor: cRowMajor, cColMajor: cColMajor,
		smemX: smemX, ptrSX: ptrSX, smemW: smemW, ptrSW: ptrSW, smemC: smemC, ptrSC: ptrSC,
		smemHdr: smemHdr, ptrSH: ptrSH, hdrStride: hdrStride,
	}
}

func (c *coopMat64Ctx) initAccVars() [2][2]uint32 {
	var acc [2][2]uint32
	for ni := range 2 {
		for mi := range 2 {
			v := c.kb.DeclareLocal(c.tMatC)
			c.kb.M.Op(OpStore, v, c.cNullC)
			acc[ni][mi] = v
		}
	}
	return acc
}

func (c *coopMat64Ctx) loadXTileVec4(xV4, kBase, cols, mBase, batchT uint32) {
	kb := c.kb
	lid := kb.LocalIdx()
	colsV4 := kb.Shr(cols, kb.C2)
	kV4 := kb.Shr(kBase, kb.C2)
	c128 := kb.M.ConstantU32(kb.TU32, cmLocal)
	c1024 := kb.M.ConstantU32(kb.TU32, cmTileM*(cmTileK/4))
	cStride := kb.M.ConstantU32(kb.TU32, cmStrideU)

	kb.ForU32DontUnroll(lid, c1024, c128, func(i uint32) {
		tOff := kb.Shr(i, kb.C4)
		kv := kb.BitAnd(i, kb.M.ConstantU32(kb.TU32, 15))
		t := kb.IAdd(mBase, tOff)
		dst := kb.IAdd(kb.IMul(tOff, cStride), kb.Shl(kv, kb.C1))
		p0 := kb.DeclareLocal(kb.TU32)
		p1 := kb.DeclareLocal(kb.TU32)
		kb.StoreLocal(p0, kb.C0)
		kb.StoreLocal(p1, kb.C0)
		kb.If(kb.ULt(t, batchT), func() {
			xv := kb.LoadVec4F32(xV4, kb.IAdd(kb.IMul(t, colsV4), kb.IAdd(kV4, kv)))
			kb.StoreLocal(p0, kb.PackHalf2x16(kb.Extract(kb.TF32, xv, 0), kb.Extract(kb.TF32, xv, 1)))
			kb.StoreLocal(p1, kb.PackHalf2x16(kb.Extract(kb.TF32, xv, 2), kb.Extract(kb.TF32, xv, 3)))
		})
		kb.StoreSharedU32(c.smemX, c.ptrSX, dst, kb.LoadLocal(kb.TU32, p0))
		kb.StoreSharedU32(c.smemX, c.ptrSX, kb.IAdd(dst, kb.C1), kb.LoadLocal(kb.TU32, p1))
	})
}

func (c *coopMat64Ctx) emitWMMA2x2(vAcc [2][2]uint32, subRowOff, subTokOff uint32) {
	kb := c.kb
	cStride := kb.M.ConstantU32(kb.TU32, cmStrideU)

	var acc [2][2]uint32
	for ni := range 2 {
		for mi := range 2 {
			id := kb.M.NewID()
			kb.M.Op(OpLoad, c.tMatC, id, vAcc[ni][mi])
			acc[ni][mi] = id
		}
	}
	for ks := range uint32(cmTileK / 16) {
		kOffU := kb.M.ConstantU32(kb.TU32, ks*8)
		var matA [2]uint32
		for ni := range uint32(2) {
			rOff := kb.IAdd(subRowOff, kb.M.ConstantU32(kb.TU32, ni*16))
			pA := kb.M.NewID()
			kb.M.Op(OpAccessChain, c.ptrSW, pA, c.smemW, kb.IAdd(kb.IMul(rOff, cStride), kOffU))
			id := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, c.tMatA, id, pA, c.cRowMajor, cStride)
			matA[ni] = id
		}
		var matB [2]uint32
		for mi := range uint32(2) {
			tOff := kb.IAdd(subTokOff, kb.M.ConstantU32(kb.TU32, mi*16))
			pB := kb.M.NewID()
			kb.M.Op(OpAccessChain, c.ptrSX, pB, c.smemX, kb.IAdd(kb.IMul(tOff, cStride), kOffU))
			id := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, c.tMatB, id, pB, c.cColMajor, cStride)
			matB[mi] = id
		}
		for ni := range 2 {
			for mi := range 2 {
				nxt := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixMulAddKHR, c.tMatC, nxt, matA[ni], matB[mi], acc[ni][mi])
				acc[ni][mi] = nxt
			}
		}
	}
	for ni := range 2 {
		for mi := range 2 {
			kb.M.Op(OpStore, vAcc[ni][mi], acc[ni][mi])
		}
	}
}

func (c *coopMat64Ctx) storeEpilogue2x2(yF32 uint32, vAcc [2][2]uint32, subRowBase, rows, subTokBase, batchT uint32) {
	kb := c.kb
	subID := kb.Shr(kb.LocalIdx(), kb.C5)
	lane := kb.SubLane()
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c15 := kb.M.ConstantU32(kb.TU32, 15)
	subCBase := kb.IMul(subID, c256)
	ptrC := kb.M.NewID()
	kb.M.Op(OpAccessChain, c.ptrSC, ptrC, c.smemC, subCBase)

	for ni := range uint32(2) {
		rBase := kb.IAdd(subRowBase, kb.M.ConstantU32(kb.TU32, ni*16))
		for mi := range uint32(2) {
			tBase := kb.IAdd(subTokBase, kb.M.ConstantU32(kb.TU32, mi*16))
			finalC := kb.M.NewID()
			kb.M.Op(OpLoad, c.tMatC, finalC, vAcc[ni][mi])
			kb.M.Op(OpCooperativeMatrixStoreKHR, ptrC, finalC, c.cRowMajor, kb.C16)
			kb.SubgroupBarrier()
			for k := range uint32(8) {
				idx := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, k*32))
				row := kb.IAdd(rBase, kb.Shr(idx, kb.C4))
				t := kb.IAdd(tBase, kb.BitAnd(idx, c15))
				kb.If(kb.LogAnd(kb.ULt(row, rows), kb.ULt(t, batchT)), func() {
					val := kb.LoadSharedF32(c.smemC, c.ptrSC, kb.IAdd(subCBase, idx))
					kb.StoreF32(yF32, kb.IAdd(kb.IMul(t, rows), row), val)
				})
			}
			kb.SubgroupBarrier()
		}
	}
}

func (c *coopMat64Ctx) loadQ4KBlockHeadersLDS(bufs q4kSoABufs, wgRowBase, rows, nBlocks, blkIdx uint32) {
	kb := c.kb
	lid := kb.LocalIdx()
	kb.If(kb.ULt(lid, kb.M.ConstantU32(kb.TU32, 64)), func() {
		row := kb.IAdd(wgRowBase, lid)
		kb.If(kb.ULt(row, rows), func() {
			hdr := kb.LoadVec4U32(bufs.hdrV4, kb.IAdd(kb.IMul(row, nBlocks), blkIdx))
			base := kb.Shl(lid, kb.C2)
			for k := range uint32(4) {
				kb.StoreSharedU32(c.smemHdr, c.ptrSH, kb.IAdd(base, kb.M.ConstantU32(kb.TU32, k)), kb.Extract(kb.TU32, hdr, k))
			}
		})
	})
}

func (c *coopMat64Ctx) loadQ6KBlockHeadersLDS(bufs q6kSoABufs, wgRowBase, rows, nBlocks, blkIdx uint32) {
	kb := c.kb
	lid := kb.LocalIdx()
	c5 := kb.M.ConstantU32(kb.TU32, 5)
	kb.If(kb.ULt(lid, kb.M.ConstantU32(kb.TU32, 64)), func() {
		row := kb.IAdd(wgRowBase, lid)
		kb.If(kb.ULt(row, rows), func() {
			blk := kb.IAdd(kb.IMul(row, nBlocks), blkIdx)
			sc := kb.LoadVec4U32(bufs.scV4, blk)
			d16 := kb.LoadU16AsU32(bufs.dU16, blk)
			base := kb.IMul(lid, c5)
			for k := range uint32(4) {
				kb.StoreSharedU32(c.smemHdr, c.ptrSH, kb.IAdd(base, kb.M.ConstantU32(kb.TU32, k)), kb.Extract(kb.TU32, sc, k))
			}
			kb.StoreSharedU32(c.smemHdr, c.ptrSH, kb.IAdd(base, kb.C4), d16)
		})
	})
}

type coopQ4KPartArgs struct {
	bufs                                   q4kSoABufs
	wgRowBase, rows, nBlocks, blkIdx, part uint32
}

func (c *coopMat64Ctx) loadQ4KTileW64SoA(a coopQ4KPartArgs) {
	kb := c.kb
	lid := kb.LocalIdx()
	rLocal := kb.Shr(lid, kb.C1)
	half32 := kb.BitAnd(lid, kb.C1)
	row := kb.IAdd(a.wgRowBase, rLocal)
	cStride := kb.M.ConstantU32(kb.TU32, cmStrideU)
	c0F := kb.M.ConstantU32(kb.TU32, 0x0F)
	c24 := kb.M.ConstantU32(kb.TU32, 24)
	shifts := []uint32{kb.C0, kb.C8, kb.C16, c24}

	kb.If(kb.ULt(row, a.rows), func() {
		blk := kb.IAdd(kb.IMul(row, a.nBlocks), a.blkIdx)
		hBase := kb.Shl(rLocal, kb.C2)
		d, dm := unpackHalf2F32(kb, kb.LoadSharedU32(c.smemHdr, c.ptrSH, hBase))
		s0 := kb.LoadSharedU32(c.smemHdr, c.ptrSH, kb.IAdd(hBase, kb.C1))
		s1 := kb.LoadSharedU32(c.smemHdr, c.ptrSH, kb.IAdd(hBase, kb.C2))
		s2 := kb.LoadSharedU32(c.smemHdr, c.ptrSH, kb.IAdd(hBase, kb.C3))
		sc0, m0, sc1, m1 := decodeQ4KScaleMinWords(kb, s0, s1, s2, a.part)
		d0, min0 := kb.FMul(d, sc0), kb.FMul(dm, m0)
		d1, min1 := kb.FMul(d, sc1), kb.FMul(dm, m1)

		qsV4 := kb.LoadVec4U32(a.bufs.qsV4, kb.IAdd(kb.Shl(blk, kb.C3), kb.IAdd(kb.Shl(a.part, kb.C1), half32)))
		dstU := kb.IAdd(kb.IMul(rLocal, cStride), kb.Shl(half32, kb.C3))
		for w := range uint32(4) {
			qsW := kb.Extract(kb.TU32, qsV4, w)
			var w0, w1 [4]uint32
			for k := range uint32(4) {
				bVal := kb.Shr(qsW, shifts[k])
				w0[k] = kb.FSub(kb.FMul(d0, kb.U32ToF32(kb.BitAnd(bVal, c0F))), min0)
				w1[k] = kb.FSub(kb.FMul(d1, kb.U32ToF32(kb.BitAnd(kb.Shr(bVal, kb.C4), c0F))), min1)
			}
			wOff := kb.IAdd(dstU, kb.M.ConstantU32(kb.TU32, w*2))
			kb.StoreSharedU32(c.smemW, c.ptrSW, wOff, kb.PackHalf2x16(w0[0], w0[1]))
			kb.StoreSharedU32(c.smemW, c.ptrSW, kb.IAdd(wOff, kb.C1), kb.PackHalf2x16(w0[2], w0[3]))
			kb.StoreSharedU32(c.smemW, c.ptrSW, kb.IAdd(wOff, kb.C16), kb.PackHalf2x16(w1[0], w1[1]))
			kb.StoreSharedU32(c.smemW, c.ptrSW, kb.IAdd(wOff, kb.M.ConstantU32(kb.TU32, 17)), kb.PackHalf2x16(w1[2], w1[3]))
		}
	})
}

type coopQ6KPartArgs struct {
	bufs                                   q6kSoABufs
	wgRowBase, rows, nBlocks, blkIdx, part uint32
}

func (c *coopMat64Ctx) loadQ6KTileW64SoA(a coopQ6KPartArgs) {
	kb := c.kb
	lid := kb.LocalIdx()
	rLocal := kb.Shr(lid, kb.C1)
	half16 := kb.BitAnd(lid, kb.C1)
	row := kb.IAdd(a.wgRowBase, rLocal)

	cStride := kb.M.ConstantU32(kb.TU32, cmStrideU)
	c5 := kb.M.ConstantU32(kb.TU32, 5)
	c0F := kb.M.ConstantU32(kb.TU32, 0x0F)
	c24 := kb.M.ConstantU32(kb.TU32, 24)
	c32 := kb.M.ConstantU32(kb.TU32, 32)
	shifts := []uint32{kb.C0, kb.C8, kb.C16, c24}

	half := kb.Shr(a.part, kb.C1)
	sub := kb.BitAnd(a.part, kb.C1)
	nibShift := kb.Shl(sub, kb.C2)
	qhShift0 := kb.Shl(sub, kb.C2)
	qhShift1 := kb.IAdd(qhShift0, kb.C2)
	scShift0 := kb.Shl(half16, kb.C3)
	scShift1 := kb.IAdd(kb.C16, scShift0)

	kb.If(kb.ULt(row, a.rows), func() {
		blk := kb.IAdd(kb.IMul(row, a.nBlocks), a.blkIdx)
		hBase := kb.IMul(rLocal, c5)
		scW := kb.LoadSharedU32(c.smemHdr, c.ptrSH, kb.IAdd(hBase, a.part))
		d := kb.UnpackFP16Low(kb.LoadSharedU32(c.smemHdr, c.ptrSH, kb.IAdd(hBase, kb.C4)))
		ds0 := kb.FMul(d, loadSignedI8FromU16(kb, scW, scShift0))
		ds1 := kb.FMul(d, loadSignedI8FromU16(kb, scW, scShift1))

		qlIdx := kb.IAdd(kb.Shl(blk, kb.C3), kb.IAdd(kb.Shl(half, kb.C2), half16))
		ql0 := kb.LoadVec4U32(a.bufs.qlV4, qlIdx)
		ql1 := kb.LoadVec4U32(a.bufs.qlV4, kb.IAdd(qlIdx, kb.C2))
		qh := kb.LoadVec4U32(a.bufs.qhV4, kb.IAdd(kb.Shl(blk, kb.C2), kb.IAdd(kb.Shl(half, kb.C1), half16)))
		dstU := kb.IAdd(kb.IMul(rLocal, cStride), kb.Shl(half16, kb.C3))
		for w := range uint32(4) {
			ql0W := kb.Extract(kb.TU32, ql0, w)
			ql1W := kb.Extract(kb.TU32, ql1, w)
			qhW := kb.Extract(kb.TU32, qh, w)
			var w0, w1 [4]uint32
			for k := range uint32(4) {
				b0 := kb.Shr(ql0W, shifts[k])
				b1 := kb.Shr(ql1W, shifts[k])
				bh := kb.Shr(qhW, shifts[k])
				q0 := kb.BitOr(kb.BitAnd(kb.Shr(b0, nibShift), c0F), kb.Shl(kb.BitAnd(kb.Shr(bh, qhShift0), kb.C3), kb.C4))
				q1 := kb.BitOr(kb.BitAnd(kb.Shr(b1, nibShift), c0F), kb.Shl(kb.BitAnd(kb.Shr(bh, qhShift1), kb.C3), kb.C4))
				w0[k] = kb.FMul(ds0, kb.S32ToF32(kb.ISub(q0, c32)))
				w1[k] = kb.FMul(ds1, kb.S32ToF32(kb.ISub(q1, c32)))
			}
			wOff := kb.IAdd(dstU, kb.M.ConstantU32(kb.TU32, w*2))
			kb.StoreSharedU32(c.smemW, c.ptrSW, wOff, kb.PackHalf2x16(w0[0], w0[1]))
			kb.StoreSharedU32(c.smemW, c.ptrSW, kb.IAdd(wOff, kb.C1), kb.PackHalf2x16(w0[2], w0[3]))
			kb.StoreSharedU32(c.smemW, c.ptrSW, kb.IAdd(wOff, kb.C16), kb.PackHalf2x16(w1[0], w1[1]))
			kb.StoreSharedU32(c.smemW, c.ptrSW, kb.IAdd(wOff, kb.M.ConstantU32(kb.TU32, 17)), kb.PackHalf2x16(w1[2], w1[3]))
		}
	})
}

func buildCoopMatMul64Packed(isQ6K bool) []uint32 {
	hdrStride := uint32(4)
	if isQ6K {
		hdrStride = 5
	}
	c := newCoopMat64Ctx(hdrStride)
	kb := c.kb
	kb.BeginMain(cmLocal)

	vAcc := c.initAccVars()
	wAddr := kb.LoadPC(0, kb.TU64)
	xV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(1, kb.TU64))
	yF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	rows := kb.LoadPC(3, kb.TU32)
	cols := kb.LoadPC(4, kb.TU32)
	batchT := kb.LoadPC(5, kb.TU32)

	subID := kb.Shr(kb.LocalIdx(), kb.C5)
	subM := kb.Shr(subID, kb.C1)
	subN := kb.BitAnd(subID, kb.C1)
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c256 := kb.M.ConstantU32(kb.TU32, 256)

	wgRowBase := kb.IMul(kb.WGIdX(), c64)
	mBase := kb.IMul(kb.WGIdY(), c64)
	subRowOff := kb.IMul(subN, kb.C32)
	subTokOff := kb.IMul(subM, kb.C32)
	nBlocks := kb.Shr(cols, kb.C8)
	nsb := kb.IMul(rows, nBlocks)
	var q4Bufs q4kSoABufs
	var q6Bufs q6kSoABufs
	if isQ6K {
		q6Bufs = emitQ6KSoABufs(kb, wAddr, nsb)
	} else {
		q4Bufs = emitQ4KSoABufs(kb, wAddr, nsb)
	}

	kb.ForU32DontUnroll(kb.C0, nBlocks, kb.C1, func(blkIdx uint32) {
		kBlk := kb.IMul(blkIdx, c256)
		if isQ6K {
			c.loadQ6KBlockHeadersLDS(q6Bufs, wgRowBase, rows, nBlocks, blkIdx)
		} else {
			c.loadQ4KBlockHeadersLDS(q4Bufs, wgRowBase, rows, nBlocks, blkIdx)
		}
		kb.WorkgroupBarrier()
		kb.ForU32DontUnroll(kb.C0, kb.C4, kb.C1, func(part uint32) {
			c.loadXTileVec4(xV4, kb.IAdd(kBlk, kb.IMul(part, c64)), cols, mBase, batchT)
			if isQ6K {
				c.loadQ6KTileW64SoA(coopQ6KPartArgs{bufs: q6Bufs, wgRowBase: wgRowBase, rows: rows, nBlocks: nBlocks, blkIdx: blkIdx, part: part})
			} else {
				c.loadQ4KTileW64SoA(coopQ4KPartArgs{bufs: q4Bufs, wgRowBase: wgRowBase, rows: rows, nBlocks: nBlocks, blkIdx: blkIdx, part: part})
			}
			kb.WorkgroupBarrier()
			c.emitWMMA2x2(vAcc, subRowOff, subTokOff)
			kb.WorkgroupBarrier()
		})
	})
	c.storeEpilogue2x2(yF32, vAcc, kb.IAdd(wgRowBase, subRowOff), rows, kb.IAdd(mBase, subTokOff), batchT)
	return kb.EndMain()
}

// BuildCoopMatMulQ4K computes Y[0..BatchT-1, 0..Rows-1] = W_q4k @ X^T using 64x64 2x2 FP16->FP32 Cooperative Matrix WMMA
// with 128-bit SoA loads, LDS-hoisted headers, and looped sub-tiles.
// Dispatch: gx = (Rows+63)/64, gy = (BatchT+63)/64, gz = 1, local_size_x = 128.
func BuildCoopMatMulQ4K() []uint32 { return buildCoopMatMul64Packed(false) }

// BuildCoopMatMulQ6K computes Y[0..BatchT-1, 0..Rows-1] = W_q6k @ X^T using 64x64 2x2 FP16->FP32 Cooperative Matrix WMMA
// with 128-bit SoA loads, LDS-hoisted headers, and looped sub-tiles.
// Dispatch: gx = (Rows+63)/64, gy = (BatchT+63)/64, gz = 1, local_size_x = 128.
func BuildCoopMatMulQ6K() []uint32 { return buildCoopMatMul64Packed(true) }
