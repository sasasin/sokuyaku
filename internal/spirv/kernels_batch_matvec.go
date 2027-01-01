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
	wU8, xF32, yF32, row, cols, batch, lane uint32
}

const maxKernelBatch = 8

// BuildMatVecQ4KBatch computes y[b, row] = dot(W[row], x[b]) for Q4_K weight matrix W [Rows, Cols]
// and up to 8 batch vectors, loading and dequantizing weights once per row.
// Dispatch: gx = (Rows+3)/4, gy = 1, gz = 1, local_size_x = 128.
func BuildMatVecQ4KBatch() []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32}
	offsets := []uint32{0, 8, 16, 24, 28, 32, 36}
	kb := NewKernelBuilder(128, types, offsets, true)
	kb.BeginMain(128)

	wU8 := kb.U64ToBuf(kb.PtrBufU8, kb.LoadPC(0, kb.TU64))
	xF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	yF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	rows := kb.LoadPC(3, kb.TU32)
	cols := kb.LoadPC(4, kb.TU32)
	batch := kb.LoadPC(5, kb.TU32)

	wave := kb.Shr(kb.LocalIdx(), kb.C5)
	lane := kb.SubLane()
	row := kb.IAdd(kb.Shl(kb.WGIdX(), kb.C2), wave)

	kb.If(kb.ULt(row, rows), func() {
		emitMatVecQ4KBatchRow(kb, matVecBatchArgs{wU8: wU8, xF32: xF32, yF32: yF32, row: row, cols: cols, batch: batch, lane: lane}, rows)
	})
	return kb.EndMain()
}

func emitMatVecQ4KBatchRow(kb *KernelBuilder, a matVecBatchArgs, rows uint32) {
	c144 := kb.M.ConstantU32(kb.TU32, 144)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c0F := kb.M.ConstantU32(kb.TU32, 0x0F)

	nBlocks := kb.Shr(a.cols, kb.C8)
	rowOff := kb.IMul(a.row, kb.IMul(nBlocks, c144))
	accs := make([]uint32, maxKernelBatch)
	for bi := range maxKernelBatch {
		accs[bi] = kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(accs[bi], kb.CF0)
	}

	kb.ForU32DontUnroll(kb.C0, nBlocks, kb.C1, func(b uint32) {
		blkOff := kb.IAdd(rowOff, kb.IMul(b, c144))
		d := kb.UnpackFP16Low(kb.LoadUnalignedU16AsU32(a.wU8, blkOff))
		dmin := kb.UnpackFP16Low(kb.LoadUnalignedU16AsU32(a.wU8, kb.IAdd(blkOff, kb.C2)))
		scalesOff := kb.IAdd(blkOff, kb.C4)
		qsOff := kb.IAdd(blkOff, kb.C16)
		xBlk := kb.IMul(b, c256)

		for g := range uint32(4) {
			j0 := kb.M.ConstantU32(kb.TU32, g*2)
			j1 := kb.M.ConstantU32(kb.TU32, g*2+1)
			sc0, m0 := decodeQ4KScaleMin(kb, a.wU8, scalesOff, j0)
			sc1, m1 := decodeQ4KScaleMin(kb, a.wU8, scalesOff, j1)
			d0, min0 := kb.FMul(d, sc0), kb.FMul(dmin, m0)
			d1, min1 := kb.FMul(d, sc1), kb.FMul(dmin, m1)

			gOff := kb.M.ConstantU32(kb.TU32, g*32)
			qb := kb.LoadU8AsU32(a.wU8, kb.IAdd(qsOff, kb.IAdd(gOff, a.lane)))
			w0 := kb.FSub(kb.FMul(d0, kb.U32ToF32(kb.BitAnd(qb, c0F))), min0)
			w1 := kb.FSub(kb.FMul(d1, kb.U32ToF32(kb.Shr(qb, kb.C4))), min1)
			xOff := kb.IAdd(xBlk, kb.IAdd(kb.IMul(kb.M.ConstantU32(kb.TU32, g), c64), a.lane))

			for bi := range uint32(maxKernelBatch) {
				cBi := kb.M.ConstantU32(kb.TU32, bi)
				kb.If(kb.ULt(cBi, a.batch), func() {
					xb := kb.IAdd(kb.IMul(cBi, a.cols), xOff)
					x0 := kb.LoadF32(a.xF32, xb)
					x1 := kb.LoadF32(a.xF32, kb.IAdd(xb, kb.C32))
					cur := kb.LoadLocal(kb.TF32, accs[bi])
					cur = kb.FMA(w0, x0, cur)
					cur = kb.FMA(w1, x1, cur)
					kb.StoreLocal(accs[bi], cur)
				})
			}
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

type q6kBatchHalfArgs struct {
	wU8, xF32, blkOff, xBlk, cols, batch, lane, half uint32
}

func emitQ6KHalfBatch(kb *KernelBuilder, a q6kBatchHalfArgs, blkSums []uint32) {
	c0F := kb.M.ConstantU32(kb.TU32, 0x0F)
	c32 := kb.M.ConstantU32(kb.TU32, 32)
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c96 := kb.M.ConstantU32(kb.TU32, 96)
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	c192 := kb.M.ConstantU32(kb.TU32, 192)
	cH64 := kb.M.ConstantU32(kb.TU32, a.half*64)
	cH32 := kb.M.ConstantU32(kb.TU32, a.half*32)
	cH8 := kb.M.ConstantU32(kb.TU32, a.half*8)
	cH128 := kb.M.ConstantU32(kb.TU32, a.half*128)

	is := kb.Shr(a.lane, kb.C4)
	ql0 := kb.LoadU8AsU32(a.wU8, kb.IAdd(a.blkOff, kb.IAdd(cH64, a.lane)))
	ql1 := kb.LoadU8AsU32(a.wU8, kb.IAdd(a.blkOff, kb.IAdd(kb.IAdd(cH64, c32), a.lane)))
	qhB := kb.LoadU8AsU32(a.wU8, kb.IAdd(a.blkOff, kb.IAdd(c128, kb.IAdd(cH32, a.lane))))

	scBase := kb.IAdd(a.blkOff, kb.IAdd(c192, kb.IAdd(cH8, is)))
	s0 := loadSignedI8AsF32(kb, a.wU8, scBase)
	s1 := loadSignedI8AsF32(kb, a.wU8, kb.IAdd(scBase, kb.C2))
	s2 := loadSignedI8AsF32(kb, a.wU8, kb.IAdd(scBase, kb.C4))
	s3 := loadSignedI8AsF32(kb, a.wU8, kb.IAdd(scBase, kb.C6))

	wq0 := kb.FMul(s0, kb.S32ToF32(kb.ISub(kb.BitOr(kb.BitAnd(ql0, c0F), kb.Shl(kb.BitAnd(qhB, kb.C3), kb.C4)), c32)))
	wq1 := kb.FMul(s1, kb.S32ToF32(kb.ISub(kb.BitOr(kb.BitAnd(ql1, c0F), kb.Shl(kb.BitAnd(kb.Shr(qhB, kb.C2), kb.C3), kb.C4)), c32)))
	wq2 := kb.FMul(s2, kb.S32ToF32(kb.ISub(kb.BitOr(kb.Shr(ql0, kb.C4), kb.Shl(kb.BitAnd(kb.Shr(qhB, kb.C4), kb.C3), kb.C4)), c32)))
	wq3 := kb.FMul(s3, kb.S32ToF32(kb.ISub(kb.BitOr(kb.Shr(ql1, kb.C4), kb.Shl(kb.BitAnd(kb.Shr(qhB, kb.C6), kb.C3), kb.C4)), c32)))

	xOff := kb.IAdd(a.xBlk, kb.IAdd(cH128, a.lane))
	for bi := range uint32(maxKernelBatch) {
		cBi := kb.M.ConstantU32(kb.TU32, bi)
		kb.If(kb.ULt(cBi, a.batch), func() {
			xb := kb.IAdd(kb.IMul(cBi, a.cols), xOff)
			cur := kb.LoadLocal(kb.TF32, blkSums[bi])
			cur = kb.FMA(wq0, kb.LoadF32(a.xF32, xb), cur)
			cur = kb.FMA(wq1, kb.LoadF32(a.xF32, kb.IAdd(xb, c32)), cur)
			cur = kb.FMA(wq2, kb.LoadF32(a.xF32, kb.IAdd(xb, c64)), cur)
			cur = kb.FMA(wq3, kb.LoadF32(a.xF32, kb.IAdd(xb, c96)), cur)
			kb.StoreLocal(blkSums[bi], cur)
		})
	}
}

// BuildMatVecQ6KBatch computes y[b, row] = dot(W[row], x[b]) for Q6_K weight matrix W [Rows, Cols]
// and up to 8 batch vectors, loading and dequantizing weights once per row.
// Dispatch: gx = (Rows+3)/4, gy = 1, gz = 1, local_size_x = 128.
func BuildMatVecQ6KBatch() []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32}
	offsets := []uint32{0, 8, 16, 24, 28, 32, 36}
	kb := NewKernelBuilder(128, types, offsets, true)
	kb.BeginMain(128)

	wU8 := kb.U64ToBuf(kb.PtrBufU8, kb.LoadPC(0, kb.TU64))
	xF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	yF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	rows := kb.LoadPC(3, kb.TU32)
	cols := kb.LoadPC(4, kb.TU32)
	batch := kb.LoadPC(5, kb.TU32)

	wave := kb.Shr(kb.LocalIdx(), kb.C5)
	lane := kb.SubLane()
	row := kb.IAdd(kb.Shl(kb.WGIdX(), kb.C2), wave)

	kb.If(kb.ULt(row, rows), func() {
		emitMatVecQ6KBatchRow(kb, matVecBatchArgs{wU8: wU8, xF32: xF32, yF32: yF32, row: row, cols: cols, batch: batch, lane: lane}, rows)
	})
	return kb.EndMain()
}

func emitMatVecQ6KBatchRow(kb *KernelBuilder, a matVecBatchArgs, rows uint32) {
	c210 := kb.M.ConstantU32(kb.TU32, 210)
	c208 := kb.M.ConstantU32(kb.TU32, 208)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	nBlocks := kb.Shr(a.cols, kb.C8)
	rowOff := kb.IMul(a.row, kb.IMul(nBlocks, c210))

	accs := make([]uint32, maxKernelBatch)
	blkSums := make([]uint32, maxKernelBatch)
	for bi := range maxKernelBatch {
		accs[bi] = kb.DeclareLocal(kb.TF32)
		blkSums[bi] = kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(accs[bi], kb.CF0)
	}

	kb.ForU32DontUnroll(kb.C0, nBlocks, kb.C1, func(b uint32) {
		blkOff := kb.IAdd(rowOff, kb.IMul(b, c210))
		xBlk := kb.IMul(b, c256)
		d := kb.UnpackFP16Low(kb.LoadUnalignedU16AsU32(a.wU8, kb.IAdd(blkOff, c208)))
		for bi := range maxKernelBatch {
			kb.StoreLocal(blkSums[bi], kb.CF0)
		}
		emitQ6KHalfBatch(kb, q6kBatchHalfArgs{wU8: a.wU8, xF32: a.xF32, blkOff: blkOff, xBlk: xBlk, cols: a.cols, batch: a.batch, lane: a.lane, half: 0}, blkSums)
		emitQ6KHalfBatch(kb, q6kBatchHalfArgs{wU8: a.wU8, xF32: a.xF32, blkOff: blkOff, xBlk: xBlk, cols: a.cols, batch: a.batch, lane: a.lane, half: 1}, blkSums)
		for bi := range uint32(maxKernelBatch) {
			cBi := kb.M.ConstantU32(kb.TU32, bi)
			kb.If(kb.ULt(cBi, a.batch), func() {
				kb.StoreLocal(accs[bi], kb.FMA(d, kb.LoadLocal(kb.TF32, blkSums[bi]), kb.LoadLocal(kb.TF32, accs[bi])))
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
