package spirv

const (
	cm128x128M       = 128
	cm128x128N       = 128
	cm128x128K       = 32
	cm128x128StrideU = 20 // 16 u32 (32 fp16) + 4 u32 pad (bank-conflict free)
	cm128x128Local   = 256
)

type coopMat128x128Ctx struct {
	kb        *KernelBuilder
	tMatA     uint32
	tMatB     uint32
	tMatC     uint32
	cNullC    uint32
	cRowMajor uint32
	cColMajor uint32
	smemX     uint32 // [128][20] u32 (10,240 B)
	ptrSX     uint32
	smemW     uint32 // [128][20] u32 (10,240 B)
	ptrSW     uint32
	smemC     uint32 // [4][256] f32 (4,096 B) -> total LDS <= 27,136 B (2 WGs/CU!)
	ptrSC     uint32
	smemHdr   uint32 // [128][hdrStride] u32 (2,048 B or 2,560 B)
	ptrSH     uint32
}

func newCoopMat128x128Ctx(hdrStride uint32) *coopMat128x128Ctx {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32}
	offsets := []uint32{0, 8, 16, 24, 28, 32, 36}
	kb := NewKernelBuilder(cm128x128Local, types, offsets, true)
	kb.M.Capability(CapFloat16)
	kb.M.Capability(CapCooperativeMatrixKHR)
	kb.M.Extension("SPV_KHR_cooperative_matrix")

	tF16 := kb.M.TypeFloat(16)
	cUseA := kb.M.ConstantU32(kb.TU32, CoopUseMatrixA)
	cUseB := kb.M.ConstantU32(kb.TU32, CoopUseMatrixB)
	cUseC := kb.M.ConstantU32(kb.TU32, CoopUseAccumulator)
	tMatA := kb.M.TypeCoopMatrix(tF16, kb.CScopeSub, kb.C16, kb.C16, cUseA)
	tMatB := kb.M.TypeCoopMatrix(tF16, kb.CScopeSub, kb.C16, kb.C16, cUseB)
	tMatC := kb.M.TypeCoopMatrix(kb.TF32, kb.CScopeSub, kb.C16, kb.C16, cUseC)

	smemX, ptrSX := kb.DeclareWorkgroupU32(cm128x128M * cm128x128StrideU)
	smemW, ptrSW := kb.DeclareWorkgroupU32(cm128x128N * cm128x128StrideU)
	smemC, ptrSC := kb.DeclareWorkgroupF32(4 * 256)
	smemHdr, ptrSH := kb.DeclareWorkgroupU32(cm128x128N * hdrStride)

	return &coopMat128x128Ctx{
		kb: kb, tMatA: tMatA, tMatB: tMatB, tMatC: tMatC,
		cNullC:    kb.M.ConstantNull(tMatC),
		cRowMajor: kb.M.ConstantU32(kb.TU32, CoopLayoutRowMajor),
		cColMajor: kb.M.ConstantU32(kb.TU32, CoopLayoutColMajor),
		smemX:     smemX, ptrSX: ptrSX, smemW: smemW, ptrSW: ptrSW,
		smemC: smemC, ptrSC: ptrSC, smemHdr: smemHdr, ptrSH: ptrSH,
	}
}

func (c *coopMat128x128Ctx) loadXTileVec4(xV4, kBase, cols, mBase, batchT uint32) {
	kb := c.kb
	lid := kb.LocalIdx()
	colsV4 := kb.Shr(cols, kb.C2)
	kV4 := kb.Shr(kBase, kb.C2)
	c256 := kb.M.ConstantU32(kb.TU32, cm128x128Local)
	c1024 := kb.M.ConstantU32(kb.TU32, cm128x128M*(cm128x128K/4))
	cStride := kb.M.ConstantU32(kb.TU32, cm128x128StrideU)

	kb.ForU32DontUnroll(lid, c1024, c256, func(i uint32) {
		tOff := kb.Shr(i, kb.C3)
		kv := kb.BitAnd(i, kb.C7)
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

func (c *coopMat128x128Ctx) loadQ4KHdrs(bufs q4kSoABufs, wgRowBase, rows, nBlocks, blkIdx uint32) {
	kb := c.kb
	lid := kb.LocalIdx()
	kb.If(kb.ULt(lid, kb.M.ConstantU32(kb.TU32, 128)), func() {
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

func (c *coopMat128x128Ctx) loadQ6KHdrs(bufs q6kSoABufs, wgRowBase, rows, nBlocks, blkIdx uint32) {
	kb := c.kb
	lid := kb.LocalIdx()
	c5 := kb.M.ConstantU32(kb.TU32, 5)
	kb.If(kb.ULt(lid, kb.M.ConstantU32(kb.TU32, 128)), func() {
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

type coop128x128Q4Part struct {
	d0, min0, d1, min1 uint32
	qsV4               uint32
	rLocal, half16     uint32
	rowOk              uint32
}

func (c *coopMat128x128Ctx) loadQ4KPartHoisted(bufs q4kSoABufs, wgRowBase, rows, nBlocks, blkIdx, part uint32) coop128x128Q4Part {
	kb := c.kb
	lid := kb.LocalIdx()
	rLocal := kb.Shr(lid, kb.C1)
	half16 := kb.BitAnd(lid, kb.C1)
	row := kb.IAdd(wgRowBase, rLocal)
	rowOk := kb.ULt(row, rows)
	rowSafe := kb.Select(kb.TU32, rowOk, row, kb.C0)
	blk := kb.IAdd(kb.IMul(rowSafe, nBlocks), blkIdx)

	hBase := kb.Shl(rLocal, kb.C2)
	d, dm := unpackHalf2F32(kb, kb.LoadSharedU32(c.smemHdr, c.ptrSH, hBase))
	s0 := kb.LoadSharedU32(c.smemHdr, c.ptrSH, kb.IAdd(hBase, kb.C1))
	s1 := kb.LoadSharedU32(c.smemHdr, c.ptrSH, kb.IAdd(hBase, kb.C2))
	s2 := kb.LoadSharedU32(c.smemHdr, c.ptrSH, kb.IAdd(hBase, kb.C3))
	sc0, m0, sc1, m1 := decodeQ4KScaleMinWords(kb, s0, s1, s2, part)
	qsV4 := kb.LoadVec4U32(bufs.qsV4, kb.IAdd(kb.Shl(blk, kb.C3), kb.IAdd(kb.Shl(part, kb.C1), half16)))
	return coop128x128Q4Part{
		d0: kb.FMul(d, sc0), min0: kb.FMul(dm, m0),
		d1: kb.FMul(d, sc1), min1: kb.FMul(dm, m1),
		qsV4: qsV4, rLocal: rLocal, half16: half16, rowOk: rowOk,
	}
}

func (c *coopMat128x128Ctx) storeQ4KHalf(p coop128x128Q4Part, hi bool) {
	kb := c.kb
	dSub, minSub := p.d0, p.min0
	nibShift := kb.C0
	if hi {
		dSub, minSub = p.d1, p.min1
		nibShift = kb.C4
	}
	cStride := kb.M.ConstantU32(kb.TU32, cm128x128StrideU)
	c0F := kb.M.ConstantU32(kb.TU32, 0x0F)
	shifts := []uint32{kb.C0, kb.C8, kb.C16, kb.M.ConstantU32(kb.TU32, 24)}
	dstU := kb.IAdd(kb.IMul(p.rLocal, cStride), kb.Shl(p.half16, kb.C3))
	kb.If(p.rowOk, func() {
		for w := range uint32(4) {
			qsW := kb.Extract(kb.TU32, p.qsV4, w)
			var ws [4]uint32
			for k := range uint32(4) {
				bVal := kb.BitAnd(kb.Shr(kb.Shr(qsW, shifts[k]), nibShift), c0F)
				ws[k] = kb.FSub(kb.FMul(dSub, kb.U32ToF32(bVal)), minSub)
			}
			wOff := kb.IAdd(dstU, kb.M.ConstantU32(kb.TU32, w*2))
			kb.StoreSharedU32(c.smemW, c.ptrSW, wOff, kb.PackHalf2x16(ws[0], ws[1]))
			kb.StoreSharedU32(c.smemW, c.ptrSW, kb.IAdd(wOff, kb.C1), kb.PackHalf2x16(ws[2], ws[3]))
		}
	})
}

type coop128x128Q6Part struct {
	ds0, ds1         uint32
	qhV4             uint32
	blk, half        uint32
	rLocal, half16   uint32
	rowOk            uint32
	nibShift, qhBase uint32
}

func (c *coopMat128x128Ctx) loadQ6KPartHoisted(bufs q6kSoABufs, wgRowBase, rows, nBlocks, blkIdx, part uint32) coop128x128Q6Part {
	kb := c.kb
	lid := kb.LocalIdx()
	rLocal := kb.Shr(lid, kb.C1)
	half16 := kb.BitAnd(lid, kb.C1)
	row := kb.IAdd(wgRowBase, rLocal)
	rowOk := kb.ULt(row, rows)
	rowSafe := kb.Select(kb.TU32, rowOk, row, kb.C0)
	blk := kb.IAdd(kb.IMul(rowSafe, nBlocks), blkIdx)

	half := kb.Shr(part, kb.C1)
	sub := kb.BitAnd(part, kb.C1)
	hBase := kb.IMul(rLocal, kb.M.ConstantU32(kb.TU32, 5))
	scW := kb.LoadSharedU32(c.smemHdr, c.ptrSH, kb.IAdd(hBase, part))
	d := kb.UnpackFP16Low(kb.LoadSharedU32(c.smemHdr, c.ptrSH, kb.IAdd(hBase, kb.C4)))
	scShift0 := kb.Shl(half16, kb.C3)
	scShift1 := kb.IAdd(kb.C16, scShift0)
	qhV4 := kb.LoadVec4U32(bufs.qhV4, kb.IAdd(kb.Shl(blk, kb.C2), kb.IAdd(kb.Shl(half, kb.C1), half16)))
	nibShift := kb.Shl(sub, kb.C2)
	return coop128x128Q6Part{
		ds0:  kb.FMul(d, loadSignedI8FromU16(kb, scW, scShift0)),
		ds1:  kb.FMul(d, loadSignedI8FromU16(kb, scW, scShift1)),
		qhV4: qhV4, blk: blk, half: half,
		rLocal: rLocal, half16: half16, rowOk: rowOk,
		nibShift: nibShift, qhBase: nibShift,
	}
}

func (c *coopMat128x128Ctx) storeQ6KHalf(bufs q6kSoABufs, p coop128x128Q6Part, hi bool) {
	kb := c.kb
	ds := p.ds0
	qhShift := p.qhBase
	kHalf := kb.C0
	if hi {
		ds = p.ds1
		qhShift = kb.IAdd(p.qhBase, kb.C2)
		kHalf = kb.C1
	}
	cStride := kb.M.ConstantU32(kb.TU32, cm128x128StrideU)
	c0F := kb.M.ConstantU32(kb.TU32, 0x0F)
	c32 := kb.M.ConstantU32(kb.TU32, 32)
	shifts := []uint32{kb.C0, kb.C8, kb.C16, kb.M.ConstantU32(kb.TU32, 24)}
	qlIdx := kb.IAdd(kb.Shl(p.blk, kb.C3), kb.IAdd(kb.Shl(p.half, kb.C2), kb.IAdd(kb.Shl(kHalf, kb.C1), p.half16)))
	dstU := kb.IAdd(kb.IMul(p.rLocal, cStride), kb.Shl(p.half16, kb.C3))
	kb.If(p.rowOk, func() {
		ql := kb.LoadVec4U32(bufs.qlV4, qlIdx)
		for w := range uint32(4) {
			qlW := kb.Extract(kb.TU32, ql, w)
			qhW := kb.Extract(kb.TU32, p.qhV4, w)
			var ws [4]uint32
			for k := range uint32(4) {
				bl := kb.Shr(qlW, shifts[k])
				bh := kb.Shr(qhW, shifts[k])
				q := kb.BitOr(kb.BitAnd(kb.Shr(bl, p.nibShift), c0F), kb.Shl(kb.BitAnd(kb.Shr(bh, qhShift), kb.C3), kb.C4))
				ws[k] = kb.FMul(ds, kb.S32ToF32(kb.ISub(q, c32)))
			}
			wOff := kb.IAdd(dstU, kb.M.ConstantU32(kb.TU32, w*2))
			kb.StoreSharedU32(c.smemW, c.ptrSW, wOff, kb.PackHalf2x16(ws[0], ws[1]))
			kb.StoreSharedU32(c.smemW, c.ptrSW, kb.IAdd(wOff, kb.C1), kb.PackHalf2x16(ws[2], ws[3]))
		}
	})
}

func (c *coopMat128x128Ctx) emitWMMA2x4(vAcc [2][4]uint32, subRowOff, subTokOff uint32) {
	kb := c.kb
	cStride := kb.M.ConstantU32(kb.TU32, cm128x128StrideU)
	var acc [2][4]uint32
	for ni := range 2 {
		for mi := range 4 {
			id := kb.M.NewID()
			kb.M.Op(OpLoad, c.tMatC, id, vAcc[ni][mi])
			acc[ni][mi] = id
		}
	}
	for ks := range uint32(cm128x128K / 16) {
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
		var matB [4]uint32
		for mi := range uint32(4) {
			tOff := kb.IAdd(subTokOff, kb.M.ConstantU32(kb.TU32, mi*16))
			pB := kb.M.NewID()
			kb.M.Op(OpAccessChain, c.ptrSX, pB, c.smemX, kb.IAdd(kb.IMul(tOff, cStride), kOffU))
			id := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, c.tMatB, id, pB, c.cColMajor, cStride)
			matB[mi] = id
		}
		for ni := range 2 {
			for mi := range 4 {
				nxt := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixMulAddKHR, c.tMatC, nxt, matA[ni], matB[mi], acc[ni][mi])
				acc[ni][mi] = nxt
			}
		}
	}
	for ni := range 2 {
		for mi := range 4 {
			kb.M.Op(OpStore, vAcc[ni][mi], acc[ni][mi])
		}
	}
}

func (c *coopMat128x128Ctx) storeEpilogueWave(yF32 uint32, vAcc [2][4]uint32, subRowBase, rows, subTokBase, batchT uint32) {
	kb := c.kb
	subN := kb.Shr(kb.Shr(kb.LocalIdx(), kb.C5), kb.C1)
	lane := kb.SubLane()
	c15 := kb.M.ConstantU32(kb.TU32, 15)
	subCBase := kb.IMul(subN, kb.M.ConstantU32(kb.TU32, 256))
	ptrC := kb.M.NewID()
	kb.M.Op(OpAccessChain, c.ptrSC, ptrC, c.smemC, subCBase)

	for ni := range uint32(2) {
		rBase := kb.IAdd(subRowBase, kb.M.ConstantU32(kb.TU32, ni*16))
		for mi := range uint32(4) {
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

func (c *coopMat128x128Ctx) storeEpilogue2x4(yF32 uint32, vAcc [2][4]uint32, subRowBase, rows, subTokBase, batchT uint32) {
	kb := c.kb
	subM := kb.BitAnd(kb.Shr(kb.LocalIdx(), kb.C5), kb.C1)
	for ph := range uint32(2) {
		kb.If(kb.IEq(subM, kb.M.ConstantU32(kb.TU32, ph)), func() {
			c.storeEpilogueWave(yF32, vAcc, subRowBase, rows, subTokBase, batchT)
		})
		kb.WorkgroupBarrier()
	}
}

func buildCoopMatMul128x128(isQ6K bool) []uint32 {
	hdrStride := uint32(4)
	if isQ6K {
		hdrStride = 5
	}
	c := newCoopMat128x128Ctx(hdrStride)
	kb := c.kb
	kb.BeginMain(cm128x128Local)

	var vAcc [2][4]uint32
	for ni := range 2 {
		for mi := range 4 {
			vAcc[ni][mi] = kb.DeclareLocal(c.tMatC)
			kb.M.Op(OpStore, vAcc[ni][mi], c.cNullC)
		}
	}
	wAddr := kb.LoadPC(0, kb.TU64)
	xV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(1, kb.TU64))
	yF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	rows := kb.LoadPC(3, kb.TU32)
	cols := kb.LoadPC(4, kb.TU32)
	batchT := kb.LoadPC(5, kb.TU32)

	subID := kb.Shr(kb.LocalIdx(), kb.C5)
	subN := kb.Shr(subID, kb.C1)    // 0..3 (32 rows each)
	subM := kb.BitAnd(subID, kb.C1) // 0..1 (64 tokens each)
	c32 := kb.C32
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	c256 := kb.M.ConstantU32(kb.TU32, 256)

	// 8-wide M-group L2 tile swizzle for higher weight L2 reuse across concurrent M-tiles.
	c127 := kb.M.ConstantU32(kb.TU32, 127)
	gridN := kb.Shr(kb.IAdd(rows, c127), kb.C7)
	gridM := kb.Shr(kb.IAdd(batchT, c127), kb.C7)
	pid := kb.IAdd(kb.IMul(kb.WGIdY(), gridN), kb.WGIdX())
	numInGrp := kb.Shl(gridN, kb.C3)
	grpID := kb.UDiv(pid, numInGrp)
	firstM := kb.Shl(grpID, kb.C3)
	remM := kb.ISub(gridM, firstM)
	grpSizeM := kb.Select(kb.TU32, kb.ULt(remM, kb.C8), remM, kb.C8)
	inGrp := kb.ISub(pid, kb.IMul(grpID, numInGrp))
	wgM := kb.IAdd(firstM, kb.UMod(inGrp, grpSizeM))
	wgN := kb.UDiv(inGrp, grpSizeM)

	wgRowBase := kb.IMul(wgN, c128)
	mBase := kb.IMul(wgM, c128)
	subRowOff := kb.IMul(subN, c32)
	subTokOff := kb.IMul(subM, c64)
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
			c.loadQ6KHdrs(q6Bufs, wgRowBase, rows, nBlocks, blkIdx)
		} else {
			c.loadQ4KHdrs(q4Bufs, wgRowBase, rows, nBlocks, blkIdx)
		}
		kb.WorkgroupBarrier()
		kb.ForU32DontUnroll(kb.C0, kb.C4, kb.C1, func(part uint32) {
			kPart := kb.IAdd(kBlk, kb.IMul(part, c64))
			if isQ6K {
				p := c.loadQ6KPartHoisted(q6Bufs, wgRowBase, rows, nBlocks, blkIdx, part)
				c.loadXTileVec4(xV4, kPart, cols, mBase, batchT)
				c.storeQ6KHalf(q6Bufs, p, false)
				kb.WorkgroupBarrier()
				c.emitWMMA2x4(vAcc, subRowOff, subTokOff)
				kb.WorkgroupBarrier()
				c.loadXTileVec4(xV4, kb.IAdd(kPart, c32), cols, mBase, batchT)
				c.storeQ6KHalf(q6Bufs, p, true)
				kb.WorkgroupBarrier()
				c.emitWMMA2x4(vAcc, subRowOff, subTokOff)
				kb.WorkgroupBarrier()
				return
			}
			p := c.loadQ4KPartHoisted(q4Bufs, wgRowBase, rows, nBlocks, blkIdx, part)
			c.loadXTileVec4(xV4, kPart, cols, mBase, batchT)
			c.storeQ4KHalf(p, false)
			kb.WorkgroupBarrier()
			c.emitWMMA2x4(vAcc, subRowOff, subTokOff)
			kb.WorkgroupBarrier()
			c.loadXTileVec4(xV4, kb.IAdd(kPart, c32), cols, mBase, batchT)
			c.storeQ4KHalf(p, true)
			kb.WorkgroupBarrier()
			c.emitWMMA2x4(vAcc, subRowOff, subTokOff)
			kb.WorkgroupBarrier()
		})
	})
	c.storeEpilogue2x4(yF32, vAcc, kb.IAdd(wgRowBase, subRowOff), rows, kb.IAdd(mBase, subTokOff), batchT)
	return kb.EndMain()
}

// BuildCoopMatMulQ4K128x128 computes Y[0..BatchT-1, 0..Rows-1] = W_q4k @ X^T using 128x128x32 FP16 CoopMat (2 WGs/CU).
// Dispatch: gx = (Rows+127)/128, gy = (BatchT+127)/128, gz = 1, local_size_x = 256.
func BuildCoopMatMulQ4K128x128() []uint32 { return buildCoopMatMul128x128(false) }

// BuildCoopMatMulQ6K128x128 computes Y[0..BatchT-1, 0..Rows-1] = W_q6k @ X^T using 128x128x32 FP16 CoopMat (2 WGs/CU).
// Dispatch: gx = (Rows+127)/128, gy = (BatchT+127)/128, gz = 1, local_size_x = 256.
func BuildCoopMatMulQ6K128x128() []uint32 { return buildCoopMatMul128x128(true) }
