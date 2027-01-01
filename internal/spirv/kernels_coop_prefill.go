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

type coopMatCtx struct {
	kb        *KernelBuilder
	tF16      uint32
	tMatA     uint32
	tMatB     uint32
	tMatC     uint32
	cNullC    uint32
	cF16Zero  uint32
	cRowMajor uint32
	smemX     uint32
	ptrSX     uint32
	smemW     uint32
	ptrSW     uint32
	smemC     uint32
	ptrSC     uint32
}

func newCoopMatCtx(tileK uint32) *coopMatCtx {
	const localX = 64
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32}
	offsets := []uint32{0, 8, 16, 24, 28, 32, 36}
	kb := NewKernelBuilder(localX, types, offsets, true)
	kb.M.Capability(CapFloat16)
	kb.M.Capability(CapCooperativeMatrixKHR)
	kb.M.Extension("SPV_KHR_cooperative_matrix")

	tF16 := kb.M.TypeFloat(16)
	cUseA := kb.M.ConstantU32(kb.TU32, CoopUseMatrixA)
	cUseB := kb.M.ConstantU32(kb.TU32, CoopUseMatrixB)
	cUseC := kb.M.ConstantU32(kb.TU32, CoopUseAccumulator)
	cRowMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutRowMajor)
	tMatA := kb.M.TypeCoopMatrix(tF16, kb.CScopeSub, kb.C16, kb.C16, cUseA)
	tMatB := kb.M.TypeCoopMatrix(tF16, kb.CScopeSub, kb.C16, kb.C16, cUseB)
	tMatC := kb.M.TypeCoopMatrix(kb.TF32, kb.CScopeSub, kb.C16, kb.C16, cUseC)

	declSharedF16 := func(n uint32) (uint32, uint32) {
		cLen := kb.M.ConstantU32(kb.TU32, n)
		tArr := kb.M.TypeArray(tF16, cLen)
		tPtrArr := kb.M.TypePointer(StorageWorkgroup, tArr)
		tPtrElem := kb.M.TypePointer(StorageWorkgroup, tF16)
		v := kb.M.GlobalVar(tPtrArr, StorageWorkgroup)
		kb.IfaceVars = append(kb.IfaceVars, v)
		return v, tPtrElem
	}
	smemX, ptrSX := declSharedF16(16 * tileK)
	smemW, ptrSW := declSharedF16(2 * 16 * tileK)
	smemC, ptrSC := kb.DeclareWorkgroupF32(2 * 256)

	return &coopMatCtx{
		kb: kb, tF16: tF16, tMatA: tMatA, tMatB: tMatB, tMatC: tMatC,
		cNullC: kb.M.ConstantNull(tMatC), cF16Zero: kb.M.ConstantNull(tF16),
		cRowMajor: cRowMajor,
		smemX:     smemX, ptrSX: ptrSX, smemW: smemW, ptrSW: ptrSW, smemC: smemC, ptrSC: ptrSC,
	}
}

func (c *coopMatCtx) f32ToF16(v uint32) uint32 {
	r := c.kb.M.NewID()
	c.kb.M.Op(OpFConvert, c.tF16, r, v)
	return r
}

func (c *coopMatCtx) storeF16(arr, ptrT, idx, val uint32) {
	p := c.kb.M.NewID()
	c.kb.M.Op(OpAccessChain, ptrT, p, arr, idx)
	c.kb.M.Op(OpStore, p, val)
}

func (c *coopMatCtx) loadXTile(xF32, kBase, cols, mBase, batchT, tileK uint32) {
	kb := c.kb
	lid := kb.LocalIdx()
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	total := kb.M.ConstantU32(kb.TU32, tileK*16)
	kb.ForU32DontUnroll(lid, total, c64, func(i uint32) {
		kOff := kb.Shr(i, kb.C4)
		tOff := kb.BitAnd(i, kb.M.ConstantU32(kb.TU32, 15))
		t := kb.IAdd(mBase, tOff)
		v := kb.DeclareLocal(c.tF16)
		kb.StoreLocal(v, c.cF16Zero)
		kb.If(kb.ULt(t, batchT), func() {
			xf := kb.LoadF32(xF32, kb.IAdd(kb.IMul(t, cols), kb.IAdd(kBase, kOff)))
			kb.StoreLocal(v, c.f32ToF16(xf))
		})
		c.storeF16(c.smemX, c.ptrSX, i, kb.LoadLocal(c.tF16, v))
	})
}

func (c *coopMatCtx) emitWMMA(vAccC, subWBase, tileK uint32) {
	kb := c.kb
	cStrideA := kb.M.ConstantU32(kb.TU32, tileK)
	steps := tileK / 16
	acc := kb.M.NewID()
	kb.M.Op(OpLoad, c.tMatC, acc, vAccC)
	for s := range steps {
		cK := kb.M.ConstantU32(kb.TU32, s*16)
		pA := kb.M.NewID()
		kb.M.Op(OpAccessChain, c.ptrSW, pA, c.smemW, kb.IAdd(subWBase, cK))
		pB := kb.M.NewID()
		kb.M.Op(OpAccessChain, c.ptrSX, pB, c.smemX, kb.M.ConstantU32(kb.TU32, s*256))
		matA := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixLoadKHR, c.tMatA, matA, pA, c.cRowMajor, cStrideA)
		matB := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixLoadKHR, c.tMatB, matB, pB, c.cRowMajor, kb.C16)
		nxt := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixMulAddKHR, c.tMatC, nxt, matA, matB, acc)
		acc = nxt
	}
	kb.M.Op(OpStore, vAccC, acc)
}

func (c *coopMatCtx) storeEpilogue(yF32, vAccC, subRowBase, rows, mBase, batchT uint32) {
	kb := c.kb
	subID := kb.Shr(kb.LocalIdx(), kb.C5)
	lane := kb.SubLane()
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c15 := kb.M.ConstantU32(kb.TU32, 15)

	subCBase := kb.IMul(subID, c256)
	ptrC := kb.M.NewID()
	kb.M.Op(OpAccessChain, c.ptrSC, ptrC, c.smemC, subCBase)
	finalC := kb.M.NewID()
	kb.M.Op(OpLoad, c.tMatC, finalC, vAccC)
	kb.M.Op(OpCooperativeMatrixStoreKHR, ptrC, finalC, c.cRowMajor, kb.C16)
	kb.SubgroupBarrier()

	for k := range uint32(8) {
		idx := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, k*32))
		rLocal := kb.Shr(idx, kb.C4)
		tOff := kb.BitAnd(idx, c15)
		row := kb.IAdd(subRowBase, rLocal)
		t := kb.IAdd(mBase, tOff)
		kb.If(kb.BinOp(OpLogicalAnd, kb.TBool, kb.ULt(row, rows), kb.ULt(t, batchT)), func() {
			val := kb.LoadSharedF32(c.smemC, c.ptrSC, kb.IAdd(subCBase, idx))
			kb.StoreF32(yF32, kb.IAdd(kb.IMul(t, rows), row), val)
		})
	}
}

func (c *coopMatCtx) initAccVar() uint32 {
	tPtrFnMatC := c.kb.M.TypePointer(StorageFunction, c.tMatC)
	vAccC := c.kb.M.NewID()
	c.kb.M.Op(OpVariable, tPtrFnMatC, vAccC, StorageFunction)
	c.kb.M.Op(OpStore, vAccC, c.cNullC)
	return vAccC
}

type coopTileWArgs struct {
	wBuf, subWBase, subRowBase, rows, nBlocks, blkIdx, part uint32
}

func (c *coopMatCtx) loadQ4KTileW(a coopTileWArgs) {
	kb := c.kb
	lane := kb.SubLane()
	c36 := kb.M.ConstantU32(kb.TU32, 36)
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c0F := kb.M.ConstantU32(kb.TU32, 0x0F)
	c24 := kb.M.ConstantU32(kb.TU32, 24)
	shifts := []uint32{kb.C0, kb.C8, kb.C16, c24}

	rGroup := kb.Shr(lane, kb.C3) // 0..3
	q := kb.BitAnd(lane, kb.C7)   // 0..7
	gShift := kb.Shl(a.part, kb.C3)

	for ri := range uint32(4) {
		rLocal := kb.IAdd(kb.M.ConstantU32(kb.TU32, ri*4), rGroup)
		row := kb.IAdd(a.subRowBase, rLocal)
		dstBase := kb.IAdd(a.subWBase, kb.IAdd(kb.IMul(rLocal, c64), kb.Shl(q, kb.C2)))
		kb.If(kb.ULt(row, a.rows), func() {
			blk := kb.IAdd(kb.IMul(row, kb.IMul(a.nBlocks, c36)), kb.IMul(a.blkIdx, c36))
			d, dmin := unpackHalf2F32(kb, kb.LoadU32(a.wBuf, blk))
			s0 := kb.LoadU32(a.wBuf, kb.IAdd(blk, kb.C1))
			s1 := kb.LoadU32(a.wBuf, kb.IAdd(blk, kb.C2))
			s2 := kb.LoadU32(a.wBuf, kb.IAdd(blk, kb.C3))
			qs := kb.LoadU32(a.wBuf, kb.IAdd(kb.IAdd(blk, kb.C4), kb.IAdd(gShift, q)))
			sc0, m0, sc1, m1 := decodeQ4KScaleMinWords(kb, s0, s1, s2, a.part)
			d0, min0 := kb.FMul(d, sc0), kb.FMul(dmin, m0)
			d1, min1 := kb.FMul(d, sc1), kb.FMul(dmin, m1)
			for k := range uint32(4) {
				bVal := kb.Shr(qs, shifts[k])
				w0 := kb.FSub(kb.FMul(d0, kb.U32ToF32(kb.BitAnd(bVal, c0F))), min0)
				w1 := kb.FSub(kb.FMul(d1, kb.U32ToF32(kb.BitAnd(kb.Shr(bVal, kb.C4), c0F))), min1)
				ck := kb.M.ConstantU32(kb.TU32, k)
				c.storeF16(c.smemW, c.ptrSW, kb.IAdd(dstBase, ck), c.f32ToF16(w0))
				c.storeF16(c.smemW, c.ptrSW, kb.IAdd(dstBase, kb.IAdd(kb.C32, ck)), c.f32ToF16(w1))
			}
		})
	}
}

// BuildCoopMatMulQ4K computes Y[0..BatchT-1, 0..Rows-1] = W_q4k @ X^T using 16x16x16 FP16->FP32 Cooperative Matrix WMMA.
// Dispatch: gx = (Rows+31)/32, gy = (BatchT+15)/16, gz = 1, local_size_x = 64.
func BuildCoopMatMulQ4K() []uint32 {
	const tileK = 64
	c := newCoopMatCtx(tileK)
	kb := c.kb
	kb.BeginMain(64)

	vAccC := c.initAccVar()
	wU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(0, kb.TU64))
	xF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	yF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	rows := kb.LoadPC(3, kb.TU32)
	cols := kb.LoadPC(4, kb.TU32)
	batchT := kb.LoadPC(5, kb.TU32)

	subID := kb.Shr(kb.LocalIdx(), kb.C5)
	subRowBase := kb.IAdd(kb.IMul(kb.WGIdX(), kb.C32), kb.IMul(subID, kb.C16))
	mBase := kb.IMul(kb.WGIdY(), kb.C16)
	subWBase := kb.IMul(subID, kb.M.ConstantU32(kb.TU32, 16*tileK))
	nBlocks := kb.Shr(cols, kb.C8)
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c256 := kb.M.ConstantU32(kb.TU32, 256)

	kb.ForU32DontUnroll(kb.C0, nBlocks, kb.C1, func(blkIdx uint32) {
		kBlk := kb.IMul(blkIdx, c256)
		for g := range uint32(4) {
			cg := kb.M.ConstantU32(kb.TU32, g)
			c.loadXTile(xF32, kb.IAdd(kBlk, kb.IMul(cg, c64)), cols, mBase, batchT, tileK)
			c.loadQ4KTileW(coopTileWArgs{wBuf: wU32, subWBase: subWBase, subRowBase: subRowBase, rows: rows, nBlocks: nBlocks, blkIdx: blkIdx, part: cg})
			kb.WorkgroupBarrier()
			c.emitWMMA(vAccC, subWBase, tileK)
			kb.WorkgroupBarrier()
		}
	})
	c.storeEpilogue(yF32, vAccC, subRowBase, rows, mBase, batchT)
	return kb.EndMain()
}

func (c *coopMatCtx) loadQ6KTileW(a coopTileWArgs) {
	kb := c.kb
	lane := kb.SubLane()
	c105 := kb.M.ConstantU32(kb.TU32, 105)
	c104 := kb.M.ConstantU32(kb.TU32, 104)
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	c96 := kb.M.ConstantU32(kb.TU32, 96)
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c32 := kb.M.ConstantU32(kb.TU32, 32)
	c0F := kb.M.ConstantU32(kb.TU32, 0x0F)

	q := kb.BitAnd(lane, kb.M.ConstantU32(kb.TU32, 15))
	is := kb.Shr(q, kb.C3)
	scShift := kb.Shl(is, kb.C3)
	isSecond := kb.Shr(lane, kb.C4) // 0: rows ri*2+0, 1: rows ri*2+1

	for ri := range uint32(8) {
		rLocal := kb.IAdd(kb.M.ConstantU32(kb.TU32, ri*2), isSecond)
		row := kb.IAdd(a.subRowBase, rLocal)
		dstBase := kb.IAdd(a.subWBase, kb.IAdd(kb.IMul(rLocal, c128), kb.Shl(q, kb.C1)))
		kb.If(kb.ULt(row, a.rows), func() {
			blkU16 := kb.IAdd(kb.IMul(row, kb.IMul(a.nBlocks, c105)), kb.IMul(a.blkIdx, c105))
			d := kb.UnpackFP16Low(kb.LoadU16AsU32(a.wBuf, kb.IAdd(blkU16, c104)))
			ql0 := kb.LoadU16AsU32(a.wBuf, kb.IAdd(blkU16, kb.IAdd(kb.Shl(a.part, kb.C5), q)))
			ql1 := kb.LoadU16AsU32(a.wBuf, kb.IAdd(blkU16, kb.IAdd(kb.IAdd(kb.Shl(a.part, kb.C5), kb.C16), q)))
			qh := kb.LoadU16AsU32(a.wBuf, kb.IAdd(blkU16, kb.IAdd(c64, kb.IAdd(kb.Shl(a.part, kb.C4), q))))
			scBase := kb.IAdd(blkU16, kb.IAdd(c96, kb.Shl(a.part, kb.C2)))
			ds0 := kb.FMul(d, loadSignedI8FromU16(kb, kb.LoadU16AsU32(a.wBuf, scBase), scShift))
			ds1 := kb.FMul(d, loadSignedI8FromU16(kb, kb.LoadU16AsU32(a.wBuf, kb.IAdd(scBase, kb.C1)), scShift))
			ds2 := kb.FMul(d, loadSignedI8FromU16(kb, kb.LoadU16AsU32(a.wBuf, kb.IAdd(scBase, kb.C2)), scShift))
			ds3 := kb.FMul(d, loadSignedI8FromU16(kb, kb.LoadU16AsU32(a.wBuf, kb.IAdd(scBase, kb.C3)), scShift))
			for k := range uint32(2) {
				bSh := kb.M.ConstantU32(kb.TU32, k*8)
				ql0b, ql1b, qhb := kb.Shr(ql0, bSh), kb.Shr(ql1, bSh), kb.Shr(qh, bSh)
				w0 := kb.FMul(ds0, kb.S32ToF32(kb.ISub(kb.BitOr(kb.BitAnd(ql0b, c0F), kb.Shl(kb.BitAnd(qhb, kb.C3), kb.C4)), c32)))
				w1 := kb.FMul(ds1, kb.S32ToF32(kb.ISub(kb.BitOr(kb.BitAnd(ql1b, c0F), kb.Shl(kb.BitAnd(kb.Shr(qhb, kb.C2), kb.C3), kb.C4)), c32)))
				w2 := kb.FMul(ds2, kb.S32ToF32(kb.ISub(kb.BitOr(kb.BitAnd(kb.Shr(ql0b, kb.C4), c0F), kb.Shl(kb.BitAnd(kb.Shr(qhb, kb.C4), kb.C3), kb.C4)), c32)))
				w3 := kb.FMul(ds3, kb.S32ToF32(kb.ISub(kb.BitOr(kb.BitAnd(kb.Shr(ql1b, kb.C4), c0F), kb.Shl(kb.BitAnd(kb.Shr(qhb, kb.C6), kb.C3), kb.C4)), c32)))
				ck := kb.M.ConstantU32(kb.TU32, k)
				c.storeF16(c.smemW, c.ptrSW, kb.IAdd(dstBase, ck), c.f32ToF16(w0))
				c.storeF16(c.smemW, c.ptrSW, kb.IAdd(dstBase, kb.IAdd(c32, ck)), c.f32ToF16(w1))
				c.storeF16(c.smemW, c.ptrSW, kb.IAdd(dstBase, kb.IAdd(c64, ck)), c.f32ToF16(w2))
				c.storeF16(c.smemW, c.ptrSW, kb.IAdd(dstBase, kb.IAdd(c96, ck)), c.f32ToF16(w3))
			}
		})
	}
}

// BuildCoopMatMulQ6K computes Y[0..BatchT-1, 0..Rows-1] = W_q6k @ X^T using 16x16x16 FP16->FP32 Cooperative Matrix WMMA.
// Dispatch: gx = (Rows+31)/32, gy = (BatchT+15)/16, gz = 1, local_size_x = 64.
func BuildCoopMatMulQ6K() []uint32 {
	const tileK = 128
	c := newCoopMatCtx(tileK)
	kb := c.kb
	kb.BeginMain(64)

	vAccC := c.initAccVar()
	wU16 := kb.U64ToBuf(kb.PtrBufU16, kb.LoadPC(0, kb.TU64))
	xF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	yF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	rows := kb.LoadPC(3, kb.TU32)
	cols := kb.LoadPC(4, kb.TU32)
	batchT := kb.LoadPC(5, kb.TU32)

	subID := kb.Shr(kb.LocalIdx(), kb.C5)
	subRowBase := kb.IAdd(kb.IMul(kb.WGIdX(), kb.C32), kb.IMul(subID, kb.C16))
	mBase := kb.IMul(kb.WGIdY(), kb.C16)
	subWBase := kb.IMul(subID, kb.M.ConstantU32(kb.TU32, 16*tileK))
	nBlocks := kb.Shr(cols, kb.C8)
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	c256 := kb.M.ConstantU32(kb.TU32, 256)

	kb.ForU32DontUnroll(kb.C0, nBlocks, kb.C1, func(blkIdx uint32) {
		kBlk := kb.IMul(blkIdx, c256)
		for half := range uint32(2) {
			ch := kb.M.ConstantU32(kb.TU32, half)
			c.loadXTile(xF32, kb.IAdd(kBlk, kb.IMul(ch, c128)), cols, mBase, batchT, tileK)
			c.loadQ6KTileW(coopTileWArgs{wBuf: wU16, subWBase: subWBase, subRowBase: subRowBase, rows: rows, nBlocks: nBlocks, blkIdx: blkIdx, part: ch})
			kb.WorkgroupBarrier()
			c.emitWMMA(vAccC, subWBase, tileK)
			kb.WorkgroupBarrier()
		}
	})
	c.storeEpilogue(yF32, vAccC, subRowBase, rows, mBase, batchT)
	return kb.EndMain()
}
