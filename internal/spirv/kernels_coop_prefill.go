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
	cF16Zero  uint32
	cRowMajor uint32
	cColMajor uint32
	smemX     uint32 // [64][64] fp16 as [64][32] u32 (row-major [t, k])
	ptrSX     uint32
	smemW     uint32 // [64][64] fp16 (row-major [r, k])
	ptrSW     uint32
	smemC     uint32 // [4][256] f32 epilogue scratch
	ptrSC     uint32
	smemXU32  uint32
}

const (
	cmTileM = 64
	cmTileN = 64
	cmTileK = 64
	cmLocal = 128 // 4 Wave32 subgroups arranged 2x2 (subM=0..1, subN=0..1)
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

	declShared := func(elemT, n uint32) (uint32, uint32) {
		cLen := kb.M.ConstantU32(kb.TU32, n)
		tArr := kb.M.TypeArray(elemT, cLen)
		tPtrArr := kb.M.TypePointer(StorageWorkgroup, tArr)
		tPtrElem := kb.M.TypePointer(StorageWorkgroup, elemT)
		v := kb.M.GlobalVar(tPtrArr, StorageWorkgroup)
		kb.IfaceVars = append(kb.IfaceVars, v)
		return v, tPtrElem
	}
	smemX, ptrSX := declShared(kb.TU32, cmTileM*cmTileK/2) // packed half2
	smemW, ptrSW := declShared(tF16, cmTileN*cmTileK)
	smemC, ptrSC := kb.DeclareWorkgroupF32(4 * 256)

	return &coopMat64Ctx{
		kb: kb, tF16: tF16, tMatA: tMatA, tMatB: tMatB, tMatC: tMatC,
		cNullC: kb.M.ConstantNull(tMatC), cF16Zero: kb.M.ConstantNull(tF16),
		cRowMajor: cRowMajor, cColMajor: cColMajor,
		smemX: smemX, ptrSX: ptrSX, smemW: smemW, ptrSW: ptrSW, smemC: smemC, ptrSC: ptrSC,
		smemXU32: cmTileK / 2,
	}
}

func (c *coopMat64Ctx) f32ToF16(v uint32) uint32 {
	r := c.kb.M.NewID()
	c.kb.M.Op(OpFConvert, c.tF16, r, v)
	return r
}

func (c *coopMat64Ctx) storeF16(arr, ptrT, idx, val uint32) {
	p := c.kb.M.NewID()
	c.kb.M.Op(OpAccessChain, ptrT, p, arr, idx)
	c.kb.M.Op(OpStore, p, val)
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

// loadXTileVec4 loads X[mBase..mBase+63, kBase..kBase+63] FP32 via coalesced vec4 loads,
// packs half2 pairs, and stores into smemX[t, k/2] (uint32).
func (c *coopMat64Ctx) loadXTileVec4(xV4, kBase, cols, mBase, batchT uint32) {
	kb := c.kb
	lid := kb.LocalIdx()
	colsV4 := kb.Shr(cols, kb.C2)
	kV4 := kb.Shr(kBase, kb.C2)
	c128 := kb.M.ConstantU32(kb.TU32, cmLocal)
	c1024 := kb.M.ConstantU32(kb.TU32, cmTileM*(cmTileK/4)) // 64 * 16 vec4 loads = 8 per thread

	kb.ForU32DontUnroll(lid, c1024, c128, func(i uint32) {
		tOff := kb.Shr(i, kb.C4)                          // 0..63
		kv := kb.BitAnd(i, kb.M.ConstantU32(kb.TU32, 15)) // 0..15 (vec4 along K)
		t := kb.IAdd(mBase, tOff)
		dst := kb.Shl(i, kb.C1) // 2 u32 words per vec4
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
	cStrideA := kb.M.ConstantU32(kb.TU32, cmTileK)
	cStrideB := kb.M.ConstantU32(kb.TU32, c.smemXU32) // 32 u32 = 64 fp16 elements per row of X[t, k]

	var acc [2][2]uint32
	for ni := range 2 {
		for mi := range 2 {
			id := kb.M.NewID()
			kb.M.Op(OpLoad, c.tMatC, id, vAcc[ni][mi])
			acc[ni][mi] = id
		}
	}
	for ks := range uint32(cmTileK / 16) {
		kOff := kb.M.ConstantU32(kb.TU32, ks*16)
		kOffU32 := kb.M.ConstantU32(kb.TU32, ks*8)
		var matA [2]uint32
		for ni := range uint32(2) {
			rOff := kb.IAdd(subRowOff, kb.M.ConstantU32(kb.TU32, ni*16))
			pA := kb.M.NewID()
			kb.M.Op(OpAccessChain, c.ptrSW, pA, c.smemW, kb.IAdd(kb.IMul(rOff, cStrideA), kOff))
			id := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, c.tMatA, id, pA, c.cRowMajor, cStrideA)
			matA[ni] = id
		}
		var matB [2]uint32
		for mi := range uint32(2) {
			tOff := kb.IAdd(subTokOff, kb.M.ConstantU32(kb.TU32, mi*16))
			pB := kb.M.NewID()
			kb.M.Op(OpAccessChain, c.ptrSX, pB, c.smemX, kb.IAdd(kb.IMul(tOff, cStrideB), kOffU32))
			id := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, c.tMatB, id, pB, c.cColMajor, cStrideB)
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

type coop64WArgs struct {
	wBuf, wgRowBase, rows, nBlocks, blkIdx, part uint32
}

// loadQ4KTileW64 loads 64 rows x 64 cols using 4 Wave32 subgroups (16 rows per wave).
func (c *coopMat64Ctx) loadQ4KTileW64(a coop64WArgs) {
	kb := c.kb
	subID := kb.Shr(kb.LocalIdx(), kb.C5)
	lane := kb.SubLane()
	c36 := kb.M.ConstantU32(kb.TU32, 36)
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c0F := kb.M.ConstantU32(kb.TU32, 0x0F)
	c24 := kb.M.ConstantU32(kb.TU32, 24)
	shifts := []uint32{kb.C0, kb.C8, kb.C16, c24}

	rGroup := kb.Shr(lane, kb.C3) // 0..3
	q := kb.BitAnd(lane, kb.C7)   // 0..7
	gShift := kb.Shl(a.part, kb.C3)
	subRowOff := kb.Shl(subID, kb.C4) // 0, 16, 32, 48

	for ri := range uint32(4) {
		rLocal := kb.IAdd(subRowOff, kb.IAdd(kb.M.ConstantU32(kb.TU32, ri*4), rGroup))
		row := kb.IAdd(a.wgRowBase, rLocal)
		dstBase := kb.IAdd(kb.IMul(rLocal, c64), kb.Shl(q, kb.C2))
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

// loadQ6KTileW64 loads 64 rows x 64 cols (quarter 0..3 of a 256-col Q6_K block) using 4 Wave32 subgroups.
func (c *coopMat64Ctx) loadQ6KTileW64(a coop64WArgs) {
	kb := c.kb
	subID := kb.Shr(kb.LocalIdx(), kb.C5)
	lane := kb.SubLane()
	c105 := kb.M.ConstantU32(kb.TU32, 105)
	c104 := kb.M.ConstantU32(kb.TU32, 104)
	c96 := kb.M.ConstantU32(kb.TU32, 96)
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c32 := kb.M.ConstantU32(kb.TU32, 32)
	c0F := kb.M.ConstantU32(kb.TU32, 0x0F)

	half := kb.Shr(a.part, kb.C1)   // 0 or 1 (128-col half)
	sub := kb.BitAnd(a.part, kb.C1) // 0 (q0,q1) or 1 (q2,q3)
	q := kb.BitAnd(lane, kb.M.ConstantU32(kb.TU32, 15))
	is := kb.Shr(q, kb.C3)
	scShift := kb.Shl(is, kb.C3)
	nibShift := kb.Shl(sub, kb.C2)       // 0 or 4
	qhShift0 := kb.Shl(sub, kb.C2)       // 0 or 4
	qhShift1 := kb.IAdd(qhShift0, kb.C2) // 2 or 6
	isSecond := kb.Shr(lane, kb.C4)
	subRowOff := kb.Shl(subID, kb.C4)

	for ri := range uint32(8) {
		rLocal := kb.IAdd(subRowOff, kb.IAdd(kb.M.ConstantU32(kb.TU32, ri*2), isSecond))
		row := kb.IAdd(a.wgRowBase, rLocal)
		dstBase := kb.IAdd(kb.IMul(rLocal, c64), kb.Shl(q, kb.C1))
		kb.If(kb.ULt(row, a.rows), func() {
			blkU16 := kb.IAdd(kb.IMul(row, kb.IMul(a.nBlocks, c105)), kb.IMul(a.blkIdx, c105))
			d := kb.UnpackFP16Low(kb.LoadU16AsU32(a.wBuf, kb.IAdd(blkU16, c104)))
			ql0 := kb.LoadU16AsU32(a.wBuf, kb.IAdd(blkU16, kb.IAdd(kb.Shl(half, kb.C5), q)))
			ql1 := kb.LoadU16AsU32(a.wBuf, kb.IAdd(blkU16, kb.IAdd(kb.IAdd(kb.Shl(half, kb.C5), kb.C16), q)))
			qh := kb.LoadU16AsU32(a.wBuf, kb.IAdd(blkU16, kb.IAdd(c64, kb.IAdd(kb.Shl(half, kb.C4), q))))
			scBase := kb.IAdd(blkU16, kb.IAdd(c96, kb.IAdd(kb.Shl(half, kb.C2), kb.Shl(sub, kb.C1))))
			ds0 := kb.FMul(d, loadSignedI8FromU16(kb, kb.LoadU16AsU32(a.wBuf, scBase), scShift))
			ds1 := kb.FMul(d, loadSignedI8FromU16(kb, kb.LoadU16AsU32(a.wBuf, kb.IAdd(scBase, kb.C1)), scShift))
			for k := range uint32(2) {
				bSh := kb.M.ConstantU32(kb.TU32, k*8)
				ql0b, ql1b, qhb := kb.Shr(ql0, bSh), kb.Shr(ql1, bSh), kb.Shr(qh, bSh)
				lo0 := kb.BitAnd(kb.Shr(ql0b, nibShift), c0F)
				lo1 := kb.BitAnd(kb.Shr(ql1b, nibShift), c0F)
				hi0 := kb.Shl(kb.BitAnd(kb.Shr(qhb, qhShift0), kb.C3), kb.C4)
				hi1 := kb.Shl(kb.BitAnd(kb.Shr(qhb, qhShift1), kb.C3), kb.C4)
				w0 := kb.FMul(ds0, kb.S32ToF32(kb.ISub(kb.BitOr(lo0, hi0), c32)))
				w1 := kb.FMul(ds1, kb.S32ToF32(kb.ISub(kb.BitOr(lo1, hi1), c32)))
				ck := kb.M.ConstantU32(kb.TU32, k)
				c.storeF16(c.smemW, c.ptrSW, kb.IAdd(dstBase, ck), c.f32ToF16(w0))
				c.storeF16(c.smemW, c.ptrSW, kb.IAdd(dstBase, kb.IAdd(c32, ck)), c.f32ToF16(w1))
			}
		})
	}
}

func buildCoopMatMul64(isQ6K bool) []uint32 {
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
		for part := range uint32(4) {
			cp := kb.M.ConstantU32(kb.TU32, part)
			c.loadXTileVec4(xV4, kb.IAdd(kBlk, kb.IMul(cp, c64)), cols, mBase, batchT)
			wArgs := coop64WArgs{wBuf: wBuf, wgRowBase: wgRowBase, rows: rows, nBlocks: nBlocks, blkIdx: blkIdx, part: cp}
			if isQ6K {
				c.loadQ6KTileW64(wArgs)
			} else {
				c.loadQ4KTileW64(wArgs)
			}
			kb.WorkgroupBarrier()
			c.emitWMMA2x2(vAcc, subRowOff, subTokOff)
			kb.WorkgroupBarrier()
		}
	})
	c.storeEpilogue2x2(yF32, vAcc, kb.IAdd(wgRowBase, subRowOff), rows, kb.IAdd(mBase, subTokOff), batchT)
	return kb.EndMain()
}

// BuildCoopMatMulQ4K computes Y[0..BatchT-1, 0..Rows-1] = W_q4k @ X^T using 64x64 2x2 FP16->FP32 Cooperative Matrix WMMA.
// Dispatch: gx = (Rows+63)/64, gy = (BatchT+63)/64, gz = 1, local_size_x = 128.
func BuildCoopMatMulQ4K() []uint32 { return buildCoopMatMul64(false) }

// BuildCoopMatMulQ6K computes Y[0..BatchT-1, 0..Rows-1] = W_q6k @ X^T using 64x64 2x2 FP16->FP32 Cooperative Matrix WMMA.
// Dispatch: gx = (Rows+63)/64, gy = (BatchT+63)/64, gz = 1, local_size_x = 128.
func BuildCoopMatMulQ6K() []uint32 { return buildCoopMatMul64(true) }
