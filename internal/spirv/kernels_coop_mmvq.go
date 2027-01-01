package spirv

const (
	mmvqTileM   = 16
	mmvqSplitN  = 16
	mmvqSplitK  = 32
	mmvqStrideU = 20 // 16 u32 (32 fp16) + 4 u32 pad (bank-conflict free)
	mmvqWaves   = 8
	mmvqLocalX  = 256
	mmvqXWaveU  = mmvqTileM * mmvqStrideU  // 320 u32
	mmvqWWaveU  = mmvqSplitN * mmvqStrideU // 320 u32
)

type splitKMMVQCtx struct {
	kb        *KernelBuilder
	tMatA     uint32
	tMatB     uint32
	tMatC     uint32
	cNullC    uint32
	cRowMajor uint32
	cColMajor uint32
	smemX     uint32 // [8][16][20] u32 = 10,240 B
	ptrSX     uint32
	smemW     uint32 // [8][16][20] u32 = 10,240 B
	ptrSW     uint32
	smemC     uint32 // [8][256] f32 = 8,192 B -> total LDS = 28,672 B
	ptrSC     uint32
}

func newSplitKMMVQCtx() *splitKMMVQCtx {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32}
	offsets := []uint32{0, 8, 16, 24, 28, 32, 36}
	kb := NewKernelBuilder(mmvqLocalX, types, offsets, true)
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

	smemX, ptrSX := kb.DeclareWorkgroupU32(mmvqWaves * mmvqXWaveU)
	smemW, ptrSW := kb.DeclareWorkgroupU32(mmvqWaves * mmvqWWaveU)
	smemC, ptrSC := kb.DeclareWorkgroupF32(mmvqWaves * 256)

	return &splitKMMVQCtx{
		kb: kb, tMatA: tMatA, tMatB: tMatB, tMatC: tMatC,
		cNullC:    kb.M.ConstantNull(tMatC),
		cRowMajor: kb.M.ConstantU32(kb.TU32, CoopLayoutRowMajor),
		cColMajor: kb.M.ConstantU32(kb.TU32, CoopLayoutColMajor),
		smemX:     smemX, ptrSX: ptrSX, smemW: smemW, ptrSW: ptrSW, smemC: smemC, ptrSC: ptrSC,
	}
}

func (c *splitKMMVQCtx) loadXWave16x32(xV4, sxWaveOff, kBase, colsV4, batchT uint32) {
	kb := c.kb
	lane := kb.SubLane()
	kv := kb.BitAnd(lane, kb.C7)
	tBase := kb.Shr(lane, kb.C3)
	kV4 := kb.Shr(kBase, kb.C2)
	cStride := kb.M.ConstantU32(kb.TU32, mmvqStrideU)
	kv2 := kb.Shl(kv, kb.C1)
	colIdx := kb.IAdd(kV4, kv)

	for step := range uint32(4) {
		t := kb.IAdd(tBase, kb.M.ConstantU32(kb.TU32, step*4))
		dst := kb.IAdd(sxWaveOff, kb.IAdd(kb.IMul(t, cStride), kv2))
		p0 := kb.DeclareLocal(kb.TU32)
		p1 := kb.DeclareLocal(kb.TU32)
		kb.StoreLocal(p0, kb.C0)
		kb.StoreLocal(p1, kb.C0)
		kb.If(kb.ULt(t, batchT), func() {
			xv := kb.LoadVec4F32(xV4, kb.IAdd(kb.IMul(t, colsV4), colIdx))
			kb.StoreLocal(p0, kb.PackHalf2x16(kb.Extract(kb.TF32, xv, 0), kb.Extract(kb.TF32, xv, 1)))
			kb.StoreLocal(p1, kb.PackHalf2x16(kb.Extract(kb.TF32, xv, 2), kb.Extract(kb.TF32, xv, 3)))
		})
		kb.StoreSharedU32(c.smemX, c.ptrSX, dst, kb.LoadLocal(kb.TU32, p0))
		kb.StoreSharedU32(c.smemX, c.ptrSX, kb.IAdd(dst, kb.C1), kb.LoadLocal(kb.TU32, p1))
	}
}

func (c *splitKMMVQCtx) storeQ4KHalfWave(qsV4, dSub, minSub, dstU, nibShift uint32) {
	kb := c.kb
	c0F := kb.M.ConstantU32(kb.TU32, 0x0F)
	shifts := []uint32{kb.C0, kb.C8, kb.C16, kb.M.ConstantU32(kb.TU32, 24)}
	for w := range uint32(4) {
		qsW := kb.Extract(kb.TU32, qsV4, w)
		var ws [4]uint32
		for k := range uint32(4) {
			bVal := kb.BitAnd(kb.Shr(kb.Shr(qsW, shifts[k]), nibShift), c0F)
			ws[k] = kb.FSub(kb.FMul(dSub, kb.U32ToF32(bVal)), minSub)
		}
		wOff := kb.IAdd(dstU, kb.M.ConstantU32(kb.TU32, w*2))
		kb.StoreSharedU32(c.smemW, c.ptrSW, wOff, kb.PackHalf2x16(ws[0], ws[1]))
		kb.StoreSharedU32(c.smemW, c.ptrSW, kb.IAdd(wOff, kb.C1), kb.PackHalf2x16(ws[2], ws[3]))
	}
}

type splitKQ6HalfArgs struct {
	qlBuf, qhV4, ds, dstU, qlBase, nibShift, qhShift uint32
}

func (c *splitKMMVQCtx) storeQ6KHalfWave(a splitKQ6HalfArgs) {
	kb := c.kb
	c0F := kb.M.ConstantU32(kb.TU32, 0x0F)
	c32 := kb.M.ConstantU32(kb.TU32, 32)
	shifts := []uint32{kb.C0, kb.C8, kb.C16, kb.M.ConstantU32(kb.TU32, 24)}
	ql := kb.LoadVec4U32(a.qlBuf, a.qlBase)
	for w := range uint32(4) {
		qlW := kb.Extract(kb.TU32, ql, w)
		qhW := kb.Extract(kb.TU32, a.qhV4, w)
		var ws [4]uint32
		for k := range uint32(4) {
			bl := kb.Shr(qlW, shifts[k])
			bh := kb.Shr(qhW, shifts[k])
			q := kb.BitOr(kb.BitAnd(kb.Shr(bl, a.nibShift), c0F), kb.Shl(kb.BitAnd(kb.Shr(bh, a.qhShift), kb.C3), kb.C4))
			ws[k] = kb.FMul(a.ds, kb.S32ToF32(kb.ISub(q, c32)))
		}
		wOff := kb.IAdd(a.dstU, kb.M.ConstantU32(kb.TU32, w*2))
		kb.StoreSharedU32(c.smemW, c.ptrSW, wOff, kb.PackHalf2x16(ws[0], ws[1]))
		kb.StoreSharedU32(c.smemW, c.ptrSW, kb.IAdd(wOff, kb.C1), kb.PackHalf2x16(ws[2], ws[3]))
	}
}

func (c *splitKMMVQCtx) emitWMMA1x1Wave(vAcc, swWaveOff, sxWaveOff uint32) {
	kb := c.kb
	cStride := kb.M.ConstantU32(kb.TU32, mmvqStrideU)
	acc := kb.M.NewID()
	kb.M.Op(OpLoad, c.tMatC, acc, vAcc)
	for ks := range uint32(mmvqSplitK / 16) {
		kOffU := kb.M.ConstantU32(kb.TU32, ks*8)
		pA := kb.M.NewID()
		kb.M.Op(OpAccessChain, c.ptrSW, pA, c.smemW, kb.IAdd(swWaveOff, kOffU))
		matA := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixLoadKHR, c.tMatA, matA, pA, c.cRowMajor, cStride)
		pB := kb.M.NewID()
		kb.M.Op(OpAccessChain, c.ptrSX, pB, c.smemX, kb.IAdd(sxWaveOff, kOffU))
		matB := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixLoadKHR, c.tMatB, matB, pB, c.cColMajor, cStride)
		nxt := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixMulAddKHR, c.tMatC, nxt, matA, matB, acc)
		acc = nxt
	}
	kb.M.Op(OpStore, vAcc, acc)
}

func (c *splitKMMVQCtx) storeEpilogueSplitK(yF32, vAcc, wave, wgRowBase, rows, batchT uint32) {
	kb := c.kb
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c15 := kb.M.ConstantU32(kb.TU32, 15)
	ptrC := kb.M.NewID()
	kb.M.Op(OpAccessChain, c.ptrSC, ptrC, c.smemC, kb.IMul(wave, c256))
	finalC := kb.M.NewID()
	kb.M.Op(OpLoad, c.tMatC, finalC, vAcc)
	kb.M.Op(OpCooperativeMatrixStoreKHR, ptrC, finalC, c.cRowMajor, kb.C16)
	kb.WorkgroupBarrier()

	lane := kb.SubLane()
	kb.If(kb.IEq(wave, kb.C0), func() {
		for k := range uint32(8) {
			idx := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, k*32))
			row := kb.IAdd(wgRowBase, kb.Shr(idx, kb.C4))
			t := kb.BitAnd(idx, c15)
			kb.If(kb.LogAnd(kb.ULt(row, rows), kb.ULt(t, batchT)), func() {
				val := kb.LoadSharedF32(c.smemC, c.ptrSC, idx)
				for w := uint32(1); w < mmvqWaves; w++ {
					val = kb.FAdd(val, kb.LoadSharedF32(c.smemC, c.ptrSC, kb.IAdd(idx, kb.M.ConstantU32(kb.TU32, w*256))))
				}
				kb.StoreF32(yF32, kb.IAdd(kb.IMul(t, rows), row), val)
			})
		}
	})
}

func buildSplitKMMVQ16(isQ6K bool) []uint32 {
	c := newSplitKMMVQCtx()
	kb := c.kb
	kb.BeginMain(mmvqLocalX)

	vAcc := kb.DeclareLocal(c.tMatC)
	kb.M.Op(OpStore, vAcc, c.cNullC)

	wAddr := kb.LoadPC(0, kb.TU64)
	xV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(1, kb.TU64))
	yF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	rows := kb.LoadPC(3, kb.TU32)
	cols := kb.LoadPC(4, kb.TU32)
	batchT := kb.LoadPC(5, kb.TU32)

	wave := kb.Shr(kb.LocalIdx(), kb.C5)
	part := kb.BitAnd(wave, kb.C3)
	kGrp := kb.Shr(wave, kb.C2)
	lane := kb.SubLane()
	rLocal := kb.Shr(lane, kb.C1)
	half16 := kb.BitAnd(lane, kb.C1)

	c16 := kb.C16
	c32 := kb.C32
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	cStride := kb.M.ConstantU32(kb.TU32, mmvqStrideU)
	cWaveU := kb.M.ConstantU32(kb.TU32, mmvqXWaveU)

	wgRowBase := kb.IMul(kb.WGIdX(), c16)
	row := kb.IAdd(wgRowBase, rLocal)
	rowSafe := kb.Select(kb.TU32, kb.ULt(row, rows), row, kb.C0)
	sxWaveOff := kb.IMul(wave, cWaveU)
	swWaveOff := sxWaveOff
	dstU := kb.IAdd(swWaveOff, kb.IAdd(kb.IMul(rLocal, cStride), kb.Shl(half16, kb.C3)))

	colsV4 := kb.Shr(cols, kb.C2)
	nBlocks := kb.Shr(cols, kb.C8)
	nsb := kb.IMul(rows, nBlocks)
	var q4Bufs q4kSoABufs
	var q6Bufs q6kSoABufs
	var q6scU32 uint32
	if isQ6K {
		q6Bufs = emitQ6KSoABufs(kb, wAddr, nsb)
		c128 := kb.M.ConstantU32(kb.TU32, 128)
		scOff := kb.IAdd(align256SPIRV(kb, kb.IMul(nsb, c128)), align256SPIRV(kb, kb.IMul(nsb, c64)))
		q6scU32 = kb.U64ToBuf(kb.PtrBufU32, kb.IAddU64(wAddr, kb.U32ToU64(scOff)))
	} else {
		q4Bufs = emitQ4KSoABufs(kb, wAddr, nsb)
	}

	rowBlkBase := kb.IMul(rowSafe, nBlocks)
	waveKOff := kb.IMul(part, c64)
	halfQ6 := kb.Shr(part, kb.C1)
	subQ6 := kb.BitAnd(part, kb.C1)
	nibShiftQ6 := kb.Shl(subQ6, kb.C2)
	scShift0 := kb.Shl(half16, kb.C3)
	scShift1 := kb.IAdd(c16, scShift0)
	qhPartOff := kb.IAdd(kb.Shl(halfQ6, kb.C1), half16)
	qlPartOff := kb.IAdd(kb.Shl(halfQ6, kb.C2), half16)

	kb.ForU32DontUnroll(kGrp, nBlocks, kb.C2, func(blkIdx uint32) {
		blk := kb.IAdd(rowBlkBase, blkIdx)
		kPart := kb.IAdd(kb.IMul(blkIdx, c256), waveKOff)
		if isQ6K {
			scW := kb.LoadU32(q6scU32, kb.IAdd(kb.Shl(blk, kb.C2), part))
			d := kb.UnpackFP16Low(kb.LoadU16AsU32(q6Bufs.dU16, blk))
			ds0 := kb.FMul(d, loadSignedI8FromU16(kb, scW, scShift0))
			ds1 := kb.FMul(d, loadSignedI8FromU16(kb, scW, scShift1))
			qhV4 := kb.LoadVec4U32(q6Bufs.qhV4, kb.IAdd(kb.Shl(blk, kb.C2), qhPartOff))
			qlBlk := kb.IAdd(kb.Shl(blk, kb.C3), qlPartOff)

			c.loadXWave16x32(xV4, sxWaveOff, kPart, colsV4, batchT)
			c.storeQ6KHalfWave(splitKQ6HalfArgs{qlBuf: q6Bufs.qlV4, qhV4: qhV4, ds: ds0, dstU: dstU, qlBase: qlBlk, nibShift: nibShiftQ6, qhShift: nibShiftQ6})
			kb.SubgroupBarrier()
			c.emitWMMA1x1Wave(vAcc, swWaveOff, sxWaveOff)
			kb.SubgroupBarrier()

			c.loadXWave16x32(xV4, sxWaveOff, kb.IAdd(kPart, c32), colsV4, batchT)
			c.storeQ6KHalfWave(splitKQ6HalfArgs{qlBuf: q6Bufs.qlV4, qhV4: qhV4, ds: ds1, dstU: dstU, qlBase: kb.IAdd(qlBlk, kb.C2), nibShift: nibShiftQ6, qhShift: kb.IAdd(nibShiftQ6, kb.C2)})
			kb.SubgroupBarrier()
			c.emitWMMA1x1Wave(vAcc, swWaveOff, sxWaveOff)
			kb.SubgroupBarrier()
			return
		}
		hdr := kb.LoadVec4U32(q4Bufs.hdrV4, blk)
		d, dm := unpackHalf2F32(kb, kb.Extract(kb.TU32, hdr, 0))
		sc0, m0, sc1, m1 := decodeQ4KScaleMinWords(kb, kb.Extract(kb.TU32, hdr, 1), kb.Extract(kb.TU32, hdr, 2), kb.Extract(kb.TU32, hdr, 3), part)
		d0, min0 := kb.FMul(d, sc0), kb.FMul(dm, m0)
		d1, min1 := kb.FMul(d, sc1), kb.FMul(dm, m1)
		qsV4 := kb.LoadVec4U32(q4Bufs.qsV4, kb.IAdd(kb.Shl(blk, kb.C3), kb.IAdd(kb.Shl(part, kb.C1), half16)))

		c.loadXWave16x32(xV4, sxWaveOff, kPart, colsV4, batchT)
		c.storeQ4KHalfWave(qsV4, d0, min0, dstU, kb.C0)
		kb.SubgroupBarrier()
		c.emitWMMA1x1Wave(vAcc, swWaveOff, sxWaveOff)
		kb.SubgroupBarrier()

		c.loadXWave16x32(xV4, sxWaveOff, kb.IAdd(kPart, c32), colsV4, batchT)
		c.storeQ4KHalfWave(qsV4, d1, min1, dstU, kb.C4)
		kb.SubgroupBarrier()
		c.emitWMMA1x1Wave(vAcc, swWaveOff, sxWaveOff)
		kb.SubgroupBarrier()
	})
	c.storeEpilogueSplitK(yF32, vAcc, wave, wgRowBase, rows, batchT)
	return kb.EndMain()
}

// BuildCoopMMVQQ4K computes Y[0..BatchT-1, 0..Rows-1] = W_q4k @ X^T for BatchT in 1..16
// using 8-way Split-K 16x16x32 FP16 CoopMat with SubgroupBarrier-only K-loops (no smemHdr).
// Dispatch: gx = (Rows+15)/16, gy = 1, gz = 1, local_size_x = 256.
func BuildCoopMMVQQ4K() []uint32 { return buildSplitKMMVQ16(false) }

// BuildCoopMMVQQ6K computes Y[0..BatchT-1, 0..Rows-1] = W_q6k @ X^T for BatchT in 1..16
// using 8-way Split-K 16x16x32 FP16 CoopMat with SubgroupBarrier-only K-loops (no smemHdr).
// Dispatch: gx = (Rows+15)/16, gy = 1, gz = 1, local_size_x = 256.
func BuildCoopMMVQQ6K() []uint32 { return buildSplitKMMVQ16(true) }

type splitKGateUpStoreArgs struct {
	yF32, vGate, vUp, wave, wgRowBase, dFF, batchT uint32
}

func (c *splitKMMVQCtx) sumSharedCWave0(dest *[8]uint32, loadIdx *[8]uint32) {
	kb := c.kb
	for k := range uint32(8) {
		idx := loadIdx[k]
		val := kb.LoadSharedF32(c.smemC, c.ptrSC, idx)
		for w := uint32(1); w < mmvqWaves; w++ {
			val = kb.FAdd(val, kb.LoadSharedF32(c.smemC, c.ptrSC, kb.IAdd(idx, kb.M.ConstantU32(kb.TU32, w*256))))
		}
		kb.StoreLocal(dest[k], val)
	}
}

func (c *splitKMMVQCtx) storeEpilogueGateUpSplitK(a splitKGateUpStoreArgs) {
	kb := c.kb
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c15 := kb.M.ConstantU32(kb.TU32, 15)
	ptrC := kb.M.NewID()
	kb.M.Op(OpAccessChain, c.ptrSC, ptrC, c.smemC, kb.IMul(a.wave, c256))

	var gLoc [8]uint32
	for k := range uint32(8) {
		gLoc[k] = kb.DeclareLocal(kb.TF32)
	}

	finalG := kb.M.NewID()
	kb.M.Op(OpLoad, c.tMatC, finalG, a.vGate)
	kb.M.Op(OpCooperativeMatrixStoreKHR, ptrC, finalG, c.cRowMajor, kb.C16)
	kb.WorkgroupBarrier()

	lane := kb.SubLane()
	var idxs [8]uint32
	for k := range uint32(8) {
		idxs[k] = kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, k*32))
	}
	kb.If(kb.IEq(a.wave, kb.C0), func() {
		c.sumSharedCWave0(&gLoc, &idxs)
	})
	kb.WorkgroupBarrier()

	finalU := kb.M.NewID()
	kb.M.Op(OpLoad, c.tMatC, finalU, a.vUp)
	kb.M.Op(OpCooperativeMatrixStoreKHR, ptrC, finalU, c.cRowMajor, kb.C16)
	kb.WorkgroupBarrier()

	kb.If(kb.IEq(a.wave, kb.C0), func() {
		for k := range uint32(8) {
			idx := idxs[k]
			row := kb.IAdd(a.wgRowBase, kb.Shr(idx, kb.C4))
			t := kb.BitAnd(idx, c15)
			kb.If(kb.LogAnd(kb.ULt(row, a.dFF), kb.ULt(t, a.batchT)), func() {
				u := kb.LoadSharedF32(c.smemC, c.ptrSC, idx)
				for w := uint32(1); w < mmvqWaves; w++ {
					u = kb.FAdd(u, kb.LoadSharedF32(c.smemC, c.ptrSC, kb.IAdd(idx, kb.M.ConstantU32(kb.TU32, w*256))))
				}
				g := kb.LoadLocal(kb.TF32, gLoc[k])
				silu := kb.FMul(g, kb.Sigmoid(g))
				kb.StoreF32(a.yF32, kb.IAdd(kb.IMul(t, a.dFF), row), kb.FMul(silu, u))
			})
		}
	})
}

type splitKQ4HalfArgs struct {
	q4Bufs                                     q4kSoABufs
	blk, part, half16, dstU, swOff, sxOff, acc uint32
	highHalf                                   bool
}

func (c *splitKMMVQCtx) emitQ4KBlockHalfWMMA(a splitKQ4HalfArgs) {
	kb := c.kb
	hdr := kb.LoadVec4U32(a.q4Bufs.hdrV4, a.blk)
	d, dm := unpackHalf2F32(kb, kb.Extract(kb.TU32, hdr, 0))
	sc0, m0, sc1, m1 := decodeQ4KScaleMinWords(kb, kb.Extract(kb.TU32, hdr, 1), kb.Extract(kb.TU32, hdr, 2), kb.Extract(kb.TU32, hdr, 3), a.part)
	dSub, minSub := kb.FMul(d, sc0), kb.FMul(dm, m0)
	nibShift := kb.C0
	if a.highHalf {
		dSub, minSub = kb.FMul(d, sc1), kb.FMul(dm, m1)
		nibShift = kb.C4
	}
	qsV4 := kb.LoadVec4U32(a.q4Bufs.qsV4, kb.IAdd(kb.Shl(a.blk, kb.C3), kb.IAdd(kb.Shl(a.part, kb.C1), a.half16)))
	c.storeQ4KHalfWave(qsV4, dSub, minSub, a.dstU, nibShift)
	kb.SubgroupBarrier()
	c.emitWMMA1x1Wave(a.acc, a.swOff, a.sxOff)
	kb.SubgroupBarrier()
}

// BuildCoopMMVQGateUpSwiGLUQ4K computes Y[0..BatchT-1, 0..DFF-1] = silu(W_gate @ X^T) * (W_up @ X^T)
// for BatchT in 1..16 using a single-pass 8-way Split-K 16x16x32 FP16 CoopMat tile.
// Dispatch: gx = (DFF+15)/16, gy = 1, gz = 1, local_size_x = 256.
func BuildCoopMMVQGateUpSwiGLUQ4K() []uint32 {
	c := newSplitKMMVQCtx()
	kb := c.kb
	kb.BeginMain(mmvqLocalX)

	vGate := kb.DeclareLocal(c.tMatC)
	vUp := kb.DeclareLocal(c.tMatC)
	kb.M.Op(OpStore, vGate, c.cNullC)
	kb.M.Op(OpStore, vUp, c.cNullC)

	wAddr := kb.LoadPC(0, kb.TU64)
	xV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(1, kb.TU64))
	yF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	dFF := kb.LoadPC(3, kb.TU32)
	cols := kb.LoadPC(4, kb.TU32)
	batchT := kb.LoadPC(5, kb.TU32)

	wave := kb.Shr(kb.LocalIdx(), kb.C5)
	part := kb.BitAnd(wave, kb.C3)
	kGrp := kb.Shr(wave, kb.C2)
	lane := kb.SubLane()
	rLocal := kb.Shr(lane, kb.C1)
	half16 := kb.BitAnd(lane, kb.C1)

	c16 := kb.C16
	c32 := kb.C32
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	cStride := kb.M.ConstantU32(kb.TU32, mmvqStrideU)
	cWaveU := kb.M.ConstantU32(kb.TU32, mmvqXWaveU)

	wgRowBase := kb.IMul(kb.WGIdX(), c16)
	row := kb.IAdd(wgRowBase, rLocal)
	rowSafe := kb.Select(kb.TU32, kb.ULt(row, dFF), row, kb.C0)
	sxWaveOff := kb.IMul(wave, cWaveU)
	swWaveOff := sxWaveOff
	dstU := kb.IAdd(swWaveOff, kb.IAdd(kb.IMul(rLocal, cStride), kb.Shl(half16, kb.C3)))

	colsV4 := kb.Shr(cols, kb.C2)
	nBlocks := kb.Shr(cols, kb.C8)
	rows2 := kb.Shl(dFF, kb.C1)
	q4Bufs := emitQ4KSoABufs(kb, wAddr, kb.IMul(rows2, nBlocks))

	gateBlkBase := kb.IMul(rowSafe, nBlocks)
	upBlkBase := kb.IMul(kb.IAdd(rowSafe, dFF), nBlocks)
	waveKOff := kb.IMul(part, c64)

	kb.ForU32DontUnroll(kGrp, nBlocks, kb.C2, func(blkIdx uint32) {
		blkG := kb.IAdd(gateBlkBase, blkIdx)
		blkU := kb.IAdd(upBlkBase, blkIdx)
		kPart := kb.IAdd(kb.IMul(blkIdx, c256), waveKOff)

		c.loadXWave16x32(xV4, sxWaveOff, kPart, colsV4, batchT)
		c.emitQ4KBlockHalfWMMA(splitKQ4HalfArgs{q4Bufs: q4Bufs, blk: blkG, part: part, half16: half16, dstU: dstU, swOff: swWaveOff, sxOff: sxWaveOff, acc: vGate})
		c.emitQ4KBlockHalfWMMA(splitKQ4HalfArgs{q4Bufs: q4Bufs, blk: blkU, part: part, half16: half16, dstU: dstU, swOff: swWaveOff, sxOff: sxWaveOff, acc: vUp})

		c.loadXWave16x32(xV4, sxWaveOff, kb.IAdd(kPart, c32), colsV4, batchT)
		c.emitQ4KBlockHalfWMMA(splitKQ4HalfArgs{q4Bufs: q4Bufs, blk: blkG, part: part, half16: half16, dstU: dstU, swOff: swWaveOff, sxOff: sxWaveOff, acc: vGate, highHalf: true})
		c.emitQ4KBlockHalfWMMA(splitKQ4HalfArgs{q4Bufs: q4Bufs, blk: blkU, part: part, half16: half16, dstU: dstU, swOff: swWaveOff, sxOff: sxWaveOff, acc: vUp, highHalf: true})
	})
	c.storeEpilogueGateUpSplitK(splitKGateUpStoreArgs{
		yF32: yF32, vGate: vGate, vUp: vUp, wave: wave,
		wgRowBase: wgRowBase, dFF: dFF, batchT: batchT,
	})
	return kb.EndMain()
}
