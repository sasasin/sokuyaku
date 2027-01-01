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
}

const (
	cmTileM   = 64
	cmTileN   = 64
	cmTileK   = 64
	cmStrideU = 36 // 32 u32 (64 fp16) + 4 u32 (8 fp16) pad to eliminate power-of-2 LDS bank conflicts
	cmLocal   = 128
)

func newCoopMat64Ctx() *coopMat64Ctx {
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

	return &coopMat64Ctx{
		kb: kb, tF16: tF16, tMatA: tMatA, tMatB: tMatB, tMatC: tMatC,
		cNullC: kb.M.ConstantNull(tMatC), cRowMajor: cRowMajor, cColMajor: cColMajor,
		smemX: smemX, ptrSX: ptrSX, smemW: smemW, ptrSW: ptrSW, smemC: smemC, ptrSC: ptrSC,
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
				kb.If(kb.BinOp(OpLogicalAnd, kb.TBool, kb.ULt(row, rows), kb.ULt(t, batchT)), func() {
					val := kb.LoadSharedF32(c.smemC, c.ptrSC, kb.IAdd(subCBase, idx))
					kb.StoreF32(yF32, kb.IAdd(kb.IMul(t, rows), row), val)
				})
			}
			kb.SubgroupBarrier()
		}
	}
}

type q4kHdrRegs struct {
	d, dmin, s0, s1, s2 uint32
}

func (c *coopMat64Ctx) loadQ4KBlockHeaders(wBuf, wgRowBase, rows, nBlocks, blkIdx uint32) [4]q4kHdrRegs {
	kb := c.kb
	subID := kb.Shr(kb.LocalIdx(), kb.C5)
	rGroup := kb.Shr(kb.SubLane(), kb.C3)
	c36 := kb.M.ConstantU32(kb.TU32, 36)
	subRowOff := kb.Shl(subID, kb.C4)
	var hdrs [4]q4kHdrRegs
	for ri := range uint32(4) {
		rLocal := kb.IAdd(subRowOff, kb.IAdd(kb.M.ConstantU32(kb.TU32, ri*4), rGroup))
		row := kb.IAdd(wgRowBase, rLocal)
		dV, dmV := kb.DeclareLocal(kb.TF32), kb.DeclareLocal(kb.TF32)
		s0V, s1V, s2V := kb.DeclareLocal(kb.TU32), kb.DeclareLocal(kb.TU32), kb.DeclareLocal(kb.TU32)
		kb.StoreLocal(dV, kb.CF0)
		kb.StoreLocal(dmV, kb.CF0)
		kb.StoreLocal(s0V, kb.C0)
		kb.StoreLocal(s1V, kb.C0)
		kb.StoreLocal(s2V, kb.C0)
		kb.If(kb.ULt(row, rows), func() {
			blk := kb.IAdd(kb.IMul(row, kb.IMul(nBlocks, c36)), kb.IMul(blkIdx, c36))
			d, dm := unpackHalf2F32(kb, kb.LoadU32(wBuf, blk))
			kb.StoreLocal(dV, d)
			kb.StoreLocal(dmV, dm)
			kb.StoreLocal(s0V, kb.LoadU32(wBuf, kb.IAdd(blk, kb.C1)))
			kb.StoreLocal(s1V, kb.LoadU32(wBuf, kb.IAdd(blk, kb.C2)))
			kb.StoreLocal(s2V, kb.LoadU32(wBuf, kb.IAdd(blk, kb.C3)))
		})
		hdrs[ri] = q4kHdrRegs{
			d: kb.LoadLocal(kb.TF32, dV), dmin: kb.LoadLocal(kb.TF32, dmV),
			s0: kb.LoadLocal(kb.TU32, s0V), s1: kb.LoadLocal(kb.TU32, s1V), s2: kb.LoadLocal(kb.TU32, s2V),
		}
	}
	return hdrs
}

type coopQ4KPartArgs struct {
	wBuf, wgRowBase, rows, nBlocks, blkIdx, part uint32
	hdrs                                         [4]q4kHdrRegs
}

func (c *coopMat64Ctx) loadQ4KTileW64Packed(a coopQ4KPartArgs) {
	kb := c.kb
	subID := kb.Shr(kb.LocalIdx(), kb.C5)
	lane := kb.SubLane()
	c36 := kb.M.ConstantU32(kb.TU32, 36)
	cStride := kb.M.ConstantU32(kb.TU32, cmStrideU)
	c0F := kb.M.ConstantU32(kb.TU32, 0x0F)
	c24 := kb.M.ConstantU32(kb.TU32, 24)
	shifts := []uint32{kb.C0, kb.C8, kb.C16, c24}

	rGroup := kb.Shr(lane, kb.C3)
	q := kb.BitAnd(lane, kb.C7)
	gShift := kb.Shl(a.part, kb.C3)
	subRowOff := kb.Shl(subID, kb.C4)

	for ri := range uint32(4) {
		rLocal := kb.IAdd(subRowOff, kb.IAdd(kb.M.ConstantU32(kb.TU32, ri*4), rGroup))
		row := kb.IAdd(a.wgRowBase, rLocal)
		dstU := kb.IAdd(kb.IMul(rLocal, cStride), kb.Shl(q, kb.C1))
		h := a.hdrs[ri]
		kb.If(kb.ULt(row, a.rows), func() {
			blk := kb.IAdd(kb.IMul(row, kb.IMul(a.nBlocks, c36)), kb.IMul(a.blkIdx, c36))
			qs := kb.LoadU32(a.wBuf, kb.IAdd(kb.IAdd(blk, kb.C4), kb.IAdd(gShift, q)))
			sc0, m0, sc1, m1 := decodeQ4KScaleMinWords(kb, h.s0, h.s1, h.s2, a.part)
			d0, min0 := kb.FMul(h.d, sc0), kb.FMul(h.dmin, m0)
			d1, min1 := kb.FMul(h.d, sc1), kb.FMul(h.dmin, m1)
			var w0, w1 [4]uint32
			for k := range uint32(4) {
				bVal := kb.Shr(qs, shifts[k])
				w0[k] = kb.FSub(kb.FMul(d0, kb.U32ToF32(kb.BitAnd(bVal, c0F))), min0)
				w1[k] = kb.FSub(kb.FMul(d1, kb.U32ToF32(kb.BitAnd(kb.Shr(bVal, kb.C4), c0F))), min1)
			}
			kb.StoreSharedU32(c.smemW, c.ptrSW, dstU, kb.PackHalf2x16(w0[0], w0[1]))
			kb.StoreSharedU32(c.smemW, c.ptrSW, kb.IAdd(dstU, kb.C1), kb.PackHalf2x16(w0[2], w0[3]))
			kb.StoreSharedU32(c.smemW, c.ptrSW, kb.IAdd(dstU, kb.C16), kb.PackHalf2x16(w1[0], w1[1]))
			kb.StoreSharedU32(c.smemW, c.ptrSW, kb.IAdd(dstU, kb.M.ConstantU32(kb.TU32, 17)), kb.PackHalf2x16(w1[2], w1[3]))
		})
	}
}

type coopQ6KPartArgs struct {
	wBuf, wgRowBase, rows, nBlocks, blkIdx, part uint32
}

func (c *coopMat64Ctx) loadQ6KTileW64Packed(a coopQ6KPartArgs) {
	kb := c.kb
	subID := kb.Shr(kb.LocalIdx(), kb.C5)
	lane := kb.SubLane()
	c105 := kb.M.ConstantU32(kb.TU32, 105)
	c104 := kb.M.ConstantU32(kb.TU32, 104)
	c96 := kb.M.ConstantU32(kb.TU32, 96)
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c32 := kb.M.ConstantU32(kb.TU32, 32)
	c0F := kb.M.ConstantU32(kb.TU32, 0x0F)
	cStride := kb.M.ConstantU32(kb.TU32, cmStrideU)

	half := kb.Shr(a.part, kb.C1)
	sub := kb.BitAnd(a.part, kb.C1)
	q := kb.BitAnd(lane, kb.M.ConstantU32(kb.TU32, 15))
	is := kb.Shr(q, kb.C3)
	scShift := kb.Shl(is, kb.C3)
	nibShift := kb.Shl(sub, kb.C2)
	qhShift0 := kb.Shl(sub, kb.C2)
	qhShift1 := kb.IAdd(qhShift0, kb.C2)
	isSecond := kb.Shr(lane, kb.C4)
	subRowOff := kb.Shl(subID, kb.C4)

	for ri := range uint32(8) {
		rLocal := kb.IAdd(subRowOff, kb.IAdd(kb.M.ConstantU32(kb.TU32, ri*2), isSecond))
		row := kb.IAdd(a.wgRowBase, rLocal)
		dstU := kb.IAdd(kb.IMul(rLocal, cStride), q)
		kb.If(kb.ULt(row, a.rows), func() {
			blkU16 := kb.IAdd(kb.IMul(row, kb.IMul(a.nBlocks, c105)), kb.IMul(a.blkIdx, c105))
			d := kb.UnpackFP16Low(kb.LoadU16AsU32(a.wBuf, kb.IAdd(blkU16, c104)))
			ql0 := kb.LoadU16AsU32(a.wBuf, kb.IAdd(blkU16, kb.IAdd(kb.Shl(half, kb.C5), q)))
			ql1 := kb.LoadU16AsU32(a.wBuf, kb.IAdd(blkU16, kb.IAdd(kb.IAdd(kb.Shl(half, kb.C5), kb.C16), q)))
			qh := kb.LoadU16AsU32(a.wBuf, kb.IAdd(blkU16, kb.IAdd(c64, kb.IAdd(kb.Shl(half, kb.C4), q))))
			scBase := kb.IAdd(blkU16, kb.IAdd(c96, kb.IAdd(kb.Shl(half, kb.C2), kb.Shl(sub, kb.C1))))
			ds0 := kb.FMul(d, loadSignedI8FromU16(kb, kb.LoadU16AsU32(a.wBuf, scBase), scShift))
			ds1 := kb.FMul(d, loadSignedI8FromU16(kb, kb.LoadU16AsU32(a.wBuf, kb.IAdd(scBase, kb.C1)), scShift))
			var w0, w1 [2]uint32
			for k := range uint32(2) {
				bSh := kb.M.ConstantU32(kb.TU32, k*8)
				ql0b, ql1b, qhb := kb.Shr(ql0, bSh), kb.Shr(ql1, bSh), kb.Shr(qh, bSh)
				lo0 := kb.BitAnd(kb.Shr(ql0b, nibShift), c0F)
				lo1 := kb.BitAnd(kb.Shr(ql1b, nibShift), c0F)
				hi0 := kb.Shl(kb.BitAnd(kb.Shr(qhb, qhShift0), kb.C3), kb.C4)
				hi1 := kb.Shl(kb.BitAnd(kb.Shr(qhb, qhShift1), kb.C3), kb.C4)
				w0[k] = kb.FMul(ds0, kb.S32ToF32(kb.ISub(kb.BitOr(lo0, hi0), c32)))
				w1[k] = kb.FMul(ds1, kb.S32ToF32(kb.ISub(kb.BitOr(lo1, hi1), c32)))
			}
			kb.StoreSharedU32(c.smemW, c.ptrSW, dstU, kb.PackHalf2x16(w0[0], w0[1]))
			kb.StoreSharedU32(c.smemW, c.ptrSW, kb.IAdd(dstU, kb.C16), kb.PackHalf2x16(w1[0], w1[1]))
		})
	}
}

func buildCoopMatMul64Packed(isQ6K bool) []uint32 {
	c := newCoopMat64Ctx()
	kb := c.kb
	kb.BeginMain(cmLocal)

	vAcc := c.initAccVars()
	wPtrT := kb.PtrBufU32
	if isQ6K {
		wPtrT = kb.PtrBufU16
	}
	wBuf := kb.U64ToBuf(wPtrT, kb.LoadPC(0, kb.TU64))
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

	kb.ForU32DontUnroll(kb.C0, nBlocks, kb.C1, func(blkIdx uint32) {
		kBlk := kb.IMul(blkIdx, c256)
		var hdrs [4]q4kHdrRegs
		if !isQ6K {
			hdrs = c.loadQ4KBlockHeaders(wBuf, wgRowBase, rows, nBlocks, blkIdx)
		}
		for part := range uint32(4) {
			cp := kb.M.ConstantU32(kb.TU32, part)
			c.loadXTileVec4(xV4, kb.IAdd(kBlk, kb.IMul(cp, c64)), cols, mBase, batchT)
			if isQ6K {
				c.loadQ6KTileW64Packed(coopQ6KPartArgs{wBuf: wBuf, wgRowBase: wgRowBase, rows: rows, nBlocks: nBlocks, blkIdx: blkIdx, part: cp})
			} else {
				c.loadQ4KTileW64Packed(coopQ4KPartArgs{wBuf: wBuf, wgRowBase: wgRowBase, rows: rows, nBlocks: nBlocks, blkIdx: blkIdx, part: cp, hdrs: hdrs})
			}
			kb.WorkgroupBarrier()
			c.emitWMMA2x2(vAcc, subRowOff, subTokOff)
			kb.WorkgroupBarrier()
		}
	})
	c.storeEpilogue2x2(yF32, vAcc, kb.IAdd(wgRowBase, subRowOff), rows, kb.IAdd(mBase, subTokOff), batchT)
	return kb.EndMain()
}

// BuildCoopMatMulQ4K computes Y[0..BatchT-1, 0..Rows-1] = W_q4k @ X^T using 64x64 2x2 FP16->FP32 Cooperative Matrix WMMA
// with bank-conflict-free packed half2 LDS layout and hoisted block headers.
// Dispatch: gx = (Rows+63)/64, gy = (BatchT+63)/64, gz = 1, local_size_x = 128.
func BuildCoopMatMulQ4K() []uint32 { return buildCoopMatMul64Packed(false) }

// BuildCoopMatMulQ6K computes Y[0..BatchT-1, 0..Rows-1] = W_q6k @ X^T using 64x64 2x2 FP16->FP32 Cooperative Matrix WMMA
// with bank-conflict-free packed half2 LDS layout.
// Dispatch: gx = (Rows+63)/64, gy = (BatchT+63)/64, gz = 1, local_size_x = 128.
func BuildCoopMatMulQ6K() []uint32 { return buildCoopMatMul64Packed(true) }
