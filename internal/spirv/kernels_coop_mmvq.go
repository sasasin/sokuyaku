package spirv

const mmvqTileM = 16

func (c *coopMat64Ctx) loadXTile16Vec4(xV4, kBase, cols, batchT uint32) {
	kb := c.kb
	lid := kb.LocalIdx()
	colsV4 := kb.Shr(cols, kb.C2)
	kV4 := kb.Shr(kBase, kb.C2)
	c128 := kb.M.ConstantU32(kb.TU32, cmLocal)
	c256 := kb.M.ConstantU32(kb.TU32, mmvqTileM*(cmTileK/4))
	cStride := kb.M.ConstantU32(kb.TU32, cmStrideU)
	c15 := kb.M.ConstantU32(kb.TU32, 15)

	kb.ForU32DontUnroll(lid, c256, c128, func(i uint32) {
		t := kb.Shr(i, kb.C4)
		kv := kb.BitAnd(i, c15)
		dst := kb.IAdd(kb.IMul(t, cStride), kb.Shl(kv, kb.C1))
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

func (c *coopMat64Ctx) emitWMMA1x1(vAcc, subRowOff uint32) {
	kb := c.kb
	cStride := kb.M.ConstantU32(kb.TU32, cmStrideU)
	acc := kb.M.NewID()
	kb.M.Op(OpLoad, c.tMatC, acc, vAcc)
	for ks := range uint32(cmTileK / 16) {
		kOffU := kb.M.ConstantU32(kb.TU32, ks*8)
		pA := kb.M.NewID()
		kb.M.Op(OpAccessChain, c.ptrSW, pA, c.smemW, kb.IAdd(kb.IMul(subRowOff, cStride), kOffU))
		matA := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixLoadKHR, c.tMatA, matA, pA, c.cRowMajor, cStride)
		pB := kb.M.NewID()
		kb.M.Op(OpAccessChain, c.ptrSX, pB, c.smemX, kOffU)
		matB := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixLoadKHR, c.tMatB, matB, pB, c.cColMajor, cStride)
		nxt := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixMulAddKHR, c.tMatC, nxt, matA, matB, acc)
		acc = nxt
	}
	kb.M.Op(OpStore, vAcc, acc)
}

func (c *coopMat64Ctx) storeWaveTile1x1(yF32, vAcc, subRowBase, slot, rows, batchT uint32) {
	kb := c.kb
	lane := kb.SubLane()
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c15 := kb.M.ConstantU32(kb.TU32, 15)
	subCBase := kb.IMul(slot, c256)
	ptrC := kb.M.NewID()
	kb.M.Op(OpAccessChain, c.ptrSC, ptrC, c.smemC, subCBase)

	finalC := kb.M.NewID()
	kb.M.Op(OpLoad, c.tMatC, finalC, vAcc)
	kb.M.Op(OpCooperativeMatrixStoreKHR, ptrC, finalC, c.cRowMajor, kb.C16)
	kb.SubgroupBarrier()
	for k := range uint32(8) {
		idx := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, k*32))
		row := kb.IAdd(subRowBase, kb.Shr(idx, kb.C4))
		t := kb.BitAnd(idx, c15)
		kb.If(kb.LogAnd(kb.ULt(row, rows), kb.ULt(t, batchT)), func() {
			val := kb.LoadSharedF32(c.smemC, c.ptrSC, kb.IAdd(subCBase, idx))
			kb.StoreF32(yF32, kb.IAdd(kb.IMul(t, rows), row), val)
		})
	}
}

func (c *coopMat64Ctx) storeEpilogue1x1(yF32, vAcc, subRowBase, rows, batchT uint32) {
	kb := c.kb
	subID := kb.Shr(kb.LocalIdx(), kb.C5)
	kb.If(kb.ULt(subID, kb.C2), func() {
		c.storeWaveTile1x1(yF32, vAcc, subRowBase, subID, rows, batchT)
	})
	kb.WorkgroupBarrier()
	kb.If(kb.UGe(subID, kb.C2), func() {
		c.storeWaveTile1x1(yF32, vAcc, subRowBase, kb.ISub(subID, kb.C2), rows, batchT)
	})
}

func buildCoopMMVQ64Packed(isQ6K bool) []uint32 {
	hdrStride := uint32(4)
	if isQ6K {
		hdrStride = 5
	}
	c := newCoopMat64Ctx(mmvqTileM, hdrStride, 2)
	kb := c.kb
	kb.BeginMain(cmLocal)

	vAcc := kb.DeclareLocal(c.tMatC)
	kb.M.Op(OpStore, vAcc, c.cNullC)

	wAddr := kb.LoadPC(0, kb.TU64)
	xV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(1, kb.TU64))
	yF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	rows := kb.LoadPC(3, kb.TU32)
	cols := kb.LoadPC(4, kb.TU32)
	batchT := kb.LoadPC(5, kb.TU32)

	subID := kb.Shr(kb.LocalIdx(), kb.C5)
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	wgRowBase := kb.IMul(kb.WGIdX(), c64)
	subRowOff := kb.Shl(subID, kb.C4)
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
			c.loadXTile16Vec4(xV4, kb.IAdd(kBlk, kb.IMul(part, c64)), cols, batchT)
			if isQ6K {
				c.loadQ6KTileW64SoA(coopQ6KPartArgs{bufs: q6Bufs, wgRowBase: wgRowBase, rows: rows, nBlocks: nBlocks, blkIdx: blkIdx, part: part})
			} else {
				c.loadQ4KTileW64SoA(coopQ4KPartArgs{bufs: q4Bufs, wgRowBase: wgRowBase, rows: rows, nBlocks: nBlocks, blkIdx: blkIdx, part: part})
			}
			kb.WorkgroupBarrier()
			c.emitWMMA1x1(vAcc, subRowOff)
			kb.WorkgroupBarrier()
		})
	})
	c.storeEpilogue1x1(yF32, vAcc, kb.IAdd(wgRowBase, subRowOff), rows, batchT)
	return kb.EndMain()
}

// BuildCoopMMVQQ4K computes Y[0..BatchT-1, 0..Rows-1] = W_q4k @ X^T for BatchT in 1..16
// using a 64x16x64 FP16 CoopMat tile with 128-bit SoA loads, LDS-hoisted headers, and looped sub-tiles.
// Dispatch: gx = (Rows+63)/64, gy = 1, gz = 1, local_size_x = 128.
func BuildCoopMMVQQ4K() []uint32 { return buildCoopMMVQ64Packed(false) }

// BuildCoopMMVQQ6K computes Y[0..BatchT-1, 0..Rows-1] = W_q6k @ X^T for BatchT in 1..16
// using a 64x16x64 FP16 CoopMat tile with 128-bit SoA loads, LDS-hoisted headers, and looped sub-tiles.
// Dispatch: gx = (Rows+63)/64, gy = 1, gz = 1, local_size_x = 128.
func BuildCoopMMVQQ6K() []uint32 { return buildCoopMMVQ64Packed(true) }

type coopMMVQQ4KPassArgs struct {
	q4Bufs                                    q4kSoABufs
	xV4, vAcc, wgRowBase, rows, cols, nBlocks uint32
	batchT, subRowOff                         uint32
}

func (c *coopMat64Ctx) emitCoopMMVQQ4KPass(a coopMMVQQ4KPassArgs) {
	kb := c.kb
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	kb.ForU32DontUnroll(kb.C0, a.nBlocks, kb.C1, func(blkIdx uint32) {
		kBlk := kb.IMul(blkIdx, c256)
		c.loadQ4KBlockHeadersLDS(a.q4Bufs, a.wgRowBase, a.rows, a.nBlocks, blkIdx)
		kb.WorkgroupBarrier()
		kb.ForU32DontUnroll(kb.C0, kb.C4, kb.C1, func(part uint32) {
			c.loadXTile16Vec4(a.xV4, kb.IAdd(kBlk, kb.IMul(part, c64)), a.cols, a.batchT)
			c.loadQ4KTileW64SoA(coopQ4KPartArgs{bufs: a.q4Bufs, wgRowBase: a.wgRowBase, rows: a.rows, nBlocks: a.nBlocks, blkIdx: blkIdx, part: part})
			kb.WorkgroupBarrier()
			c.emitWMMA1x1(a.vAcc, a.subRowOff)
			kb.WorkgroupBarrier()
		})
	})
}

type coopGateUpStoreArgs struct {
	yF32, vGate, vUp, subRowBase, slot, dFF, batchT uint32
}

func (c *coopMat64Ctx) storeWaveGateUp1x1(a coopGateUpStoreArgs) {
	kb := c.kb
	lane := kb.SubLane()
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c15 := kb.M.ConstantU32(kb.TU32, 15)
	subCBase := kb.IMul(a.slot, c256)
	ptrC := kb.M.NewID()
	kb.M.Op(OpAccessChain, c.ptrSC, ptrC, c.smemC, subCBase)

	finalG := kb.M.NewID()
	kb.M.Op(OpLoad, c.tMatC, finalG, a.vGate)
	kb.M.Op(OpCooperativeMatrixStoreKHR, ptrC, finalG, c.cRowMajor, kb.C16)
	kb.SubgroupBarrier()
	var gVals [8]uint32
	for k := range uint32(8) {
		idx := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, k*32))
		gVals[k] = kb.LoadSharedF32(c.smemC, c.ptrSC, kb.IAdd(subCBase, idx))
	}
	kb.SubgroupBarrier()

	finalU := kb.M.NewID()
	kb.M.Op(OpLoad, c.tMatC, finalU, a.vUp)
	kb.M.Op(OpCooperativeMatrixStoreKHR, ptrC, finalU, c.cRowMajor, kb.C16)
	kb.SubgroupBarrier()
	for k := range uint32(8) {
		idx := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, k*32))
		row := kb.IAdd(a.subRowBase, kb.Shr(idx, kb.C4))
		t := kb.BitAnd(idx, c15)
		kb.If(kb.LogAnd(kb.ULt(row, a.dFF), kb.ULt(t, a.batchT)), func() {
			u := kb.LoadSharedF32(c.smemC, c.ptrSC, kb.IAdd(subCBase, idx))
			g := gVals[k]
			silu := kb.FMul(g, kb.Sigmoid(g))
			kb.StoreF32(a.yF32, kb.IAdd(kb.IMul(t, a.dFF), row), kb.FMul(silu, u))
		})
	}
}

func (c *coopMat64Ctx) storeEpilogueGateUp1x1(a coopGateUpStoreArgs) {
	kb := c.kb
	subID := kb.Shr(kb.LocalIdx(), kb.C5)
	kb.If(kb.ULt(subID, kb.C2), func() {
		lo := a
		lo.slot = subID
		c.storeWaveGateUp1x1(lo)
	})
	kb.WorkgroupBarrier()
	kb.If(kb.UGe(subID, kb.C2), func() {
		hi := a
		hi.slot = kb.ISub(subID, kb.C2)
		c.storeWaveGateUp1x1(hi)
	})
}

// BuildCoopMMVQGateUpSwiGLUQ4K computes Y[0..BatchT-1, 0..DFF-1] = silu(W_gate @ X^T) * (W_up @ X^T)
// for BatchT in 1..16 using a fused 64x16x64 FP16 CoopMat tile with two contiguous weight passes.
// Dispatch: gx = (DFF+63)/64, gy = 1, gz = 1, local_size_x = 128.
func BuildCoopMMVQGateUpSwiGLUQ4K() []uint32 {
	c := newCoopMat64Ctx(mmvqTileM, 4, 2)
	kb := c.kb
	kb.BeginMain(cmLocal)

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

	subID := kb.Shr(kb.LocalIdx(), kb.C5)
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	wgRowBase := kb.IMul(kb.WGIdX(), c64)
	upRowBase := kb.IAdd(wgRowBase, dFF)
	rows2 := kb.Shl(dFF, kb.C1)
	subRowOff := kb.Shl(subID, kb.C4)
	nBlocks := kb.Shr(cols, kb.C8)
	q4Bufs := emitQ4KSoABufs(kb, wAddr, kb.IMul(rows2, nBlocks))

	pass := coopMMVQQ4KPassArgs{
		q4Bufs: q4Bufs, xV4: xV4, vAcc: vGate, wgRowBase: wgRowBase,
		rows: dFF, cols: cols, nBlocks: nBlocks, batchT: batchT, subRowOff: subRowOff,
	}
	c.emitCoopMMVQQ4KPass(pass)
	pass.vAcc = vUp
	pass.wgRowBase = upRowBase
	pass.rows = rows2
	c.emitCoopMMVQQ4KPass(pass)
	c.storeEpilogueGateUp1x1(coopGateUpStoreArgs{yF32: yF32, vGate: vGate, vUp: vUp, subRowBase: kb.IAdd(wgRowBase, subRowOff), dFF: dFF, batchT: batchT})
	return kb.EndMain()
}
