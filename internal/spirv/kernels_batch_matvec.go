package spirv

// MatVecQ4KBatchPC is the push-constant layout for BuildMatVecQ4KBatch (40 bytes).
type MatVecQ4KBatchPC struct {
	AddrW uint64
	AddrX uint64
	AddrY uint64
	Rows  uint32
	Cols  uint32
	Batch uint32
	Pad0  uint32
}

// MatVecQ6KBatchPC is the push-constant layout for BuildMatVecQ6KBatch (40 bytes).
type MatVecQ6KBatchPC struct {
	AddrW uint64
	AddrX uint64
	AddrY uint64
	Rows  uint32
	Cols  uint32
	Batch uint32
	Pad0  uint32
}

type matVecBatchArgs struct {
	xBuf, yF32, row, cols, batch, lane uint32
}

const maxKernelBatch = 8

// BuildMatVecQ4KBatch computes y[b, row] = dot(W[row], x[b]) for Q4_K weight matrix W [Rows, Cols]
// and up to 8 batch vectors using aligned u32 weight loads and vec4 x loads.
// Dispatch: gx = (Rows+3)/4, gy = 1, gz = 1, local_size_x = 128.
func BuildMatVecQ4KBatch() []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32}
	offsets := []uint32{0, 8, 16, 24, 28, 32, 36}
	kb := NewKernelBuilder(128, types, offsets, true)
	kb.BeginMain(128)

	wAddr := kb.LoadPC(0, kb.TU64)
	xV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(1, kb.TU64))
	yF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	rows := kb.LoadPC(3, kb.TU32)
	cols := kb.LoadPC(4, kb.TU32)
	batch := kb.LoadPC(5, kb.TU32)
	nBlocks := kb.Shr(cols, kb.C8)
	bufs := emitQ4KSoABufs(kb, wAddr, kb.IMul(rows, nBlocks))

	wave := kb.Shr(kb.LocalIdx(), kb.C5)
	lane := kb.SubLane()
	row := kb.IAdd(kb.Shl(kb.WGIdX(), kb.C2), wave)

	kb.If(kb.ULt(row, rows), func() {
		emitMatVecQ4KBatchSoARow(kb, bufs, matVecBatchArgs{xBuf: xV4, yF32: yF32, row: row, cols: cols, batch: batch, lane: lane}, rows)
	})
	return kb.EndMain()
}

func emitMatVecQ4KBatchSoARow(kb *KernelBuilder, bufs q4kSoABufs, a matVecBatchArgs, rows uint32) {
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c0F := kb.M.ConstantU32(kb.TU32, 0x0F)
	c24 := kb.M.ConstantU32(kb.TU32, 24)

	nBlocks := kb.Shr(a.cols, kb.C8)
	colsV4 := kb.Shr(a.cols, kb.C2)
	rowBlk := kb.IMul(a.row, nBlocks)
	g := kb.Shr(a.lane, kb.C3)
	q := kb.BitAnd(a.lane, kb.C7)
	xvOff := kb.IAdd(kb.Shl(g, kb.C4), q)

	accs := make([]uint32, maxKernelBatch)
	for bi := range maxKernelBatch {
		accs[bi] = kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(accs[bi], kb.CF0)
	}
	shifts := []uint32{kb.C0, kb.C8, kb.C16, c24}

	kb.ForU32DontUnroll(kb.C0, nBlocks, kb.C1, func(b uint32) {
		blk := kb.IAdd(rowBlk, b)
		hdr := kb.LoadVec4U32(bufs.hdrV4, blk)
		d, dmin := unpackHalf2F32(kb, kb.Extract(kb.TU32, hdr, 0))
		s0 := kb.Extract(kb.TU32, hdr, 1)
		s1 := kb.Extract(kb.TU32, hdr, 2)
		s2 := kb.Extract(kb.TU32, hdr, 3)
		qs := kb.LoadU32(bufs.qsU32, kb.IAdd(kb.Shl(blk, kb.C5), a.lane))

		sc0, m0, sc1, m1 := decodeQ4KScaleMinWords(kb, s0, s1, s2, g)
		d0, min0 := kb.FMul(d, sc0), kb.FMul(dmin, m0)
		d1, min1 := kb.FMul(d, sc1), kb.FMul(dmin, m1)

		var w0s, w1s [4]uint32
		for k := range uint32(4) {
			bVal := kb.Shr(qs, shifts[k])
			w0s[k] = kb.FSub(kb.FMul(d0, kb.U32ToF32(kb.BitAnd(bVal, c0F))), min0)
			w1s[k] = kb.FSub(kb.FMul(d1, kb.U32ToF32(kb.BitAnd(kb.Shr(bVal, kb.C4), c0F))), min1)
		}
		xBase := kb.IAdd(kb.IMul(b, c64), xvOff)
		for bi := range uint32(maxKernelBatch) {
			cBi := kb.M.ConstantU32(kb.TU32, bi)
			kb.If(kb.ULt(cBi, a.batch), func() {
				xb := kb.IAdd(kb.IMul(cBi, colsV4), xBase)
				xv0 := kb.LoadVec4F32(a.xBuf, xb)
				xv1 := kb.LoadVec4F32(a.xBuf, kb.IAdd(xb, kb.C8))
				cur := kb.LoadLocal(kb.TF32, accs[bi])
				for k := range uint32(4) {
					cur = kb.FMA(w0s[k], kb.Extract(kb.TF32, xv0, k), cur)
					cur = kb.FMA(w1s[k], kb.Extract(kb.TF32, xv1, k), cur)
				}
				kb.StoreLocal(accs[bi], cur)
			})
		}
	})

	for bi := range uint32(maxKernelBatch) {
		cBi := kb.M.ConstantU32(kb.TU32, bi)
		kb.If(kb.ULt(cBi, a.batch), func() {
			sum := kb.SubgroupFAdd(kb.LoadLocal(kb.TF32, accs[bi]))
			kb.If(kb.IEq(a.lane, kb.C0), func() {
				kb.StoreF32(a.yF32, kb.IAdd(kb.IMul(cBi, rows), a.row), sum)
			})
		})
	}
}

// BuildMatVecQ6KBatch computes y[b, row] = dot(W[row], x[b]) for Q6_K weight matrix W [Rows, Cols]
// and up to 8 batch vectors using aligned u16 weight loads covering both halves per wave.
// Dispatch: gx = (Rows+3)/4, gy = 1, gz = 1, local_size_x = 128.
func BuildMatVecQ6KBatch() []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32}
	offsets := []uint32{0, 8, 16, 24, 28, 32, 36}
	kb := NewKernelBuilder(128, types, offsets, true)
	kb.BeginMain(128)

	wAddr := kb.LoadPC(0, kb.TU64)
	xF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	yF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	rows := kb.LoadPC(3, kb.TU32)
	cols := kb.LoadPC(4, kb.TU32)
	batch := kb.LoadPC(5, kb.TU32)
	nBlocks := kb.Shr(cols, kb.C8)
	bufs := emitQ6KSoABufs(kb, wAddr, kb.IMul(rows, nBlocks))

	wave := kb.Shr(kb.LocalIdx(), kb.C5)
	lane := kb.SubLane()
	row := kb.IAdd(kb.Shl(kb.WGIdX(), kb.C2), wave)

	kb.If(kb.ULt(row, rows), func() {
		emitMatVecQ6KBatchSoARow(kb, bufs, matVecBatchArgs{xBuf: xF32, yF32: yF32, row: row, cols: cols, batch: batch, lane: lane}, rows)
	})
	return kb.EndMain()
}

type q6kDecodedPair struct {
	wq [2][4]uint32
	d  uint32
}

func decodeQ6KSoASubLanePair(kb *KernelBuilder, bufs q6kSoABufs, blk, lane uint32) (q6kDecodedPair, uint32) {
	c0F := kb.M.ConstantU32(kb.TU32, 0x0F)
	c15 := kb.M.ConstantU32(kb.TU32, 15)
	c32 := kb.M.ConstantU32(kb.TU32, 32)
	c6 := kb.M.ConstantU32(kb.TU32, 6)
	c128 := kb.M.ConstantU32(kb.TU32, 128)

	half := kb.Shr(lane, kb.C4)
	q := kb.BitAnd(lane, c15)
	is := kb.Shr(q, kb.C3)

	d := kb.UnpackFP16Low(kb.LoadU16AsU32(bufs.dU16, blk))
	qlBase := kb.IAdd(kb.Shl(blk, c6), kb.IAdd(kb.Shl(half, kb.C5), q))
	ql0 := kb.LoadU16AsU32(bufs.qlU16, qlBase)
	ql1 := kb.LoadU16AsU32(bufs.qlU16, kb.IAdd(qlBase, kb.C16))
	qh := kb.LoadU16AsU32(bufs.qhU16, kb.IAdd(kb.Shl(blk, kb.C5), kb.IAdd(kb.Shl(half, kb.C4), q)))

	scBase := kb.IAdd(kb.Shl(blk, kb.C3), kb.Shl(half, kb.C2))
	scShift := kb.Shl(is, kb.C3)
	s0 := loadSignedI8FromU16(kb, kb.LoadU16AsU32(bufs.scU16, scBase), scShift)
	s1 := loadSignedI8FromU16(kb, kb.LoadU16AsU32(bufs.scU16, kb.IAdd(scBase, kb.C1)), scShift)
	s2 := loadSignedI8FromU16(kb, kb.LoadU16AsU32(bufs.scU16, kb.IAdd(scBase, kb.C2)), scShift)
	s3 := loadSignedI8FromU16(kb, kb.LoadU16AsU32(bufs.scU16, kb.IAdd(scBase, kb.C3)), scShift)

	var out q6kDecodedPair
	out.d = d
	for k := range uint32(2) {
		bSh := kb.M.ConstantU32(kb.TU32, k*8)
		ql0b := kb.Shr(ql0, bSh)
		ql1b := kb.Shr(ql1, bSh)
		qhb := kb.Shr(qh, bSh)
		out.wq[k][0] = kb.FMul(s0, kb.S32ToF32(kb.ISub(kb.BitOr(kb.BitAnd(ql0b, c0F), kb.Shl(kb.BitAnd(qhb, kb.C3), kb.C4)), c32)))
		out.wq[k][1] = kb.FMul(s1, kb.S32ToF32(kb.ISub(kb.BitOr(kb.BitAnd(ql1b, c0F), kb.Shl(kb.BitAnd(kb.Shr(qhb, kb.C2), kb.C3), kb.C4)), c32)))
		out.wq[k][2] = kb.FMul(s2, kb.S32ToF32(kb.ISub(kb.BitOr(kb.BitAnd(kb.Shr(ql0b, kb.C4), c0F), kb.Shl(kb.BitAnd(kb.Shr(qhb, kb.C4), kb.C3), kb.C4)), c32)))
		out.wq[k][3] = kb.FMul(s3, kb.S32ToF32(kb.ISub(kb.BitOr(kb.BitAnd(kb.Shr(ql1b, kb.C4), c0F), kb.Shl(kb.BitAnd(kb.Shr(qhb, kb.C6), kb.C3), kb.C4)), c32)))
	}
	return out, kb.IAdd(kb.IMul(half, c128), kb.Shl(q, kb.C1))
}

func emitMatVecQ6KBatchSoARow(kb *KernelBuilder, bufs q6kSoABufs, a matVecBatchArgs, rows uint32) {
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c32 := kb.M.ConstantU32(kb.TU32, 32)
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c96 := kb.M.ConstantU32(kb.TU32, 96)
	nBlocks := kb.Shr(a.cols, kb.C8)
	rowBlk := kb.IMul(a.row, nBlocks)

	accs := make([]uint32, maxKernelBatch)
	for bi := range maxKernelBatch {
		accs[bi] = kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(accs[bi], kb.CF0)
	}

	kb.ForU32DontUnroll(kb.C0, nBlocks, kb.C1, func(b uint32) {
		pair, laneOff := decodeQ6KSoASubLanePair(kb, bufs, kb.IAdd(rowBlk, b), a.lane)
		xBase := kb.IAdd(kb.IMul(b, c256), laneOff)
		for bi := range uint32(maxKernelBatch) {
			cBi := kb.M.ConstantU32(kb.TU32, bi)
			kb.If(kb.ULt(cBi, a.batch), func() {
				xb := kb.IAdd(kb.IMul(cBi, a.cols), xBase)
				blkSum := kb.CF0
				for k := range uint32(2) {
					xk := kb.IAdd(xb, kb.M.ConstantU32(kb.TU32, k))
					blkSum = kb.FMA(pair.wq[k][0], kb.LoadF32(a.xBuf, xk), blkSum)
					blkSum = kb.FMA(pair.wq[k][1], kb.LoadF32(a.xBuf, kb.IAdd(xk, c32)), blkSum)
					blkSum = kb.FMA(pair.wq[k][2], kb.LoadF32(a.xBuf, kb.IAdd(xk, c64)), blkSum)
					blkSum = kb.FMA(pair.wq[k][3], kb.LoadF32(a.xBuf, kb.IAdd(xk, c96)), blkSum)
				}
				kb.StoreLocal(accs[bi], kb.FMA(pair.d, blkSum, kb.LoadLocal(kb.TF32, accs[bi])))
			})
		}
	})
	for bi := range uint32(maxKernelBatch) {
		cBi := kb.M.ConstantU32(kb.TU32, bi)
		kb.If(kb.ULt(cBi, a.batch), func() {
			sum := kb.SubgroupFAdd(kb.LoadLocal(kb.TF32, accs[bi]))
			kb.If(kb.IEq(a.lane, kb.C0), func() {
				kb.StoreF32(a.yF32, kb.IAdd(kb.IMul(cBi, rows), a.row), sum)
			})
		})
	}
}
