package spirv

// MatVecQ4KPC is the push-constant layout for BuildMatVecQ4K (32 bytes).
type MatVecQ4KPC struct {
	AddrW uint64
	AddrX uint64
	AddrY uint64
	Rows  uint32
	Cols  uint32
}

// BuildMatVecQ4K computes y[row] = dot(W[row], x) for Q4_K weight matrix W [Rows, Cols].
// Uses 4 Wave32 subgroups per workgroup (1 wave per row).
// Dispatch: gx = (Rows+3)/4, gy = 1, gz = 1, local_size_x = 128.
func BuildMatVecQ4K() []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}
	offsets := []uint32{0, 8, 16, 24, 28}
	kb := NewKernelBuilder(128, types, offsets, true)
	kb.BeginMain(128)

	wU8 := kb.U64ToBuf(kb.PtrBufU8, kb.LoadPC(0, kb.TU64))
	xF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	yF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	rows := kb.LoadPC(3, kb.TU32)
	cols := kb.LoadPC(4, kb.TU32)

	wave := kb.Shr(kb.LocalIdx(), kb.C5)
	lane := kb.SubLane()
	row := kb.IAdd(kb.Shl(kb.WGIdX(), kb.C2), wave)

	kb.If(kb.ULt(row, rows), func() {
		emitMatVecQ4KRow(kb, matVecQ4KArgs{wU8: wU8, xF32: xF32, yF32: yF32, row: row, cols: cols, lane: lane})
	})
	return kb.EndMain()
}

type matVecQ4KArgs struct {
	wU8, xF32, yF32, row, cols, lane uint32
}

func emitMatVecQ4KRow(kb *KernelBuilder, a matVecQ4KArgs) {
	c144 := kb.M.ConstantU32(kb.TU32, 144)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c0F := kb.M.ConstantU32(kb.TU32, 0x0F)

	nBlocks := kb.Shr(a.cols, kb.C8)
	rowOff := kb.IMul(a.row, kb.IMul(nBlocks, c144))
	acc := kb.DeclareLocal(kb.TF32)
	kb.StoreLocal(acc, kb.CF0)

	kb.ForU32DontUnroll(kb.C0, nBlocks, kb.C1, func(b uint32) {
		blkOff := kb.IAdd(rowOff, kb.IMul(b, c144))
		d := kb.UnpackFP16Low(kb.LoadUnalignedU16AsU32(a.wU8, blkOff))
		dmin := kb.UnpackFP16Low(kb.LoadUnalignedU16AsU32(a.wU8, kb.IAdd(blkOff, kb.C2)))
		scalesOff := kb.IAdd(blkOff, kb.C4)
		qsOff := kb.IAdd(blkOff, kb.C16)
		xBlk := kb.IMul(b, c256)

		var blkSum = kb.LoadLocal(kb.TF32, acc)
		for g := range uint32(4) {
			j0 := kb.M.ConstantU32(kb.TU32, g*2)
			j1 := kb.M.ConstantU32(kb.TU32, g*2+1)
			sc0, m0 := decodeQ4KScaleMin(kb, a.wU8, scalesOff, j0)
			sc1, m1 := decodeQ4KScaleMin(kb, a.wU8, scalesOff, j1)
			d0, min0 := kb.FMul(d, sc0), kb.FMul(dmin, m0)
			d1, min1 := kb.FMul(d, sc1), kb.FMul(dmin, m1)

			gOff := kb.M.ConstantU32(kb.TU32, g*32)
			qb := kb.LoadU8AsU32(a.wU8, kb.IAdd(qsOff, kb.IAdd(gOff, a.lane)))
			qLo := kb.U32ToF32(kb.BitAnd(qb, c0F))
			qHi := kb.U32ToF32(kb.Shr(qb, kb.C4))
			w0 := kb.FSub(kb.FMul(d0, qLo), min0)
			w1 := kb.FSub(kb.FMul(d1, qHi), min1)

			xOff := kb.IAdd(xBlk, kb.IAdd(kb.IMul(kb.M.ConstantU32(kb.TU32, g), c64), a.lane))
			x0 := kb.LoadF32(a.xF32, xOff)
			x1 := kb.LoadF32(a.xF32, kb.IAdd(xOff, kb.C32))
			blkSum = kb.FMA(w0, x0, blkSum)
			blkSum = kb.FMA(w1, x1, blkSum)
		}
		kb.StoreLocal(acc, blkSum)
	})
	sum := kb.SubgroupFAdd(kb.LoadLocal(kb.TF32, acc))
	kb.If(kb.IEq(a.lane, kb.C0), func() {
		kb.StoreF32(a.yF32, a.row, sum)
	})
}
