package engine

import (
	"fmt"
	"unsafe"

	"github.com/sasasin/sokuyaku/internal/gguf"
	"github.com/sasasin/sokuyaku/internal/spirv"
	"github.com/sasasin/sokuyaku/internal/vk"
)

// BatchItem describes one active sequence participating in ForwardBatchStep.
type BatchItem struct {
	Token int32
	Pos   int
	Slot  int
}

func attnGroupedGridX(nHead, nHeadKV uint32) uint32 {
	groupSize := nHead / nHeadKV
	subGroups := (groupSize + 3) / 4
	return nHeadKV * subGroups
}

func (e *Engine) recordCoopMMVQ(cb *vk.CommandBuffer, w gpuTensor, xBDA, yBDA uint64, batch uint32) error {
	gx := (w.rows + 15) / 16
	pc := spirv.CoopMatMulPC{AddrW: w.bda, AddrX: xBDA, AddrY: yBDA, Rows: w.rows, Cols: w.cols, BatchT: batch}
	switch w.typ {
	case gguf.TypeQ4_K:
		e.ctx.CmdBindDispatch(cb, e.pipes.coopMMVQQ4K, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{gx, 1, 1})
		return nil
	case gguf.TypeQ6_K:
		e.ctx.CmdBindDispatch(cb, e.pipes.coopMMVQQ6K, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{gx, 1, 1})
		return nil
	default:
		return fmt.Errorf("unsupported CoopMMVQ tensor type %s", w.typ)
	}
}

func (e *Engine) useCoopMMVQ(batch uint32) bool {
	if e.pipes.coopMMVQQ4K == nil || e.pipes.coopMMVQQ6K == nil {
		return false
	}
	if batch > maxFP32Batch && batch <= 16 {
		return true
	}
	return batch >= 4 && batch <= maxFP32Batch && e.Config.EmbeddingLength >= 2560
}

func (e *Engine) recordMatVecBatch(cb *vk.CommandBuffer, w gpuTensor, xBDA, yBDA uint64, batch uint32, allowCoop bool) error {
	if allowCoop {
		if batch > 16 {
			return e.recordCoopMatMul(cb, w, xBDA, yBDA, batch)
		}
		if e.useCoopMMVQ(batch) {
			return e.recordCoopMMVQ(cb, w, xBDA, yBDA, batch)
		}
	}
	if batch > maxFP32Batch {
		return fmt.Errorf("FP32 batched matvec batch %d exceeds limit %d", batch, maxFP32Batch)
	}
	gx := (w.rows + 15) / 16
	switch w.typ {
	case gguf.TypeQ4_K:
		pc := spirv.MatVecQ4KBatchPC{AddrW: w.bda, AddrX: xBDA, AddrY: yBDA, Rows: w.rows, Cols: w.cols, Batch: batch}
		e.ctx.CmdBindDispatch(cb, e.pipes.matvecQ4KBatch, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{gx, 1, 1})
		return nil
	case gguf.TypeQ6_K:
		pc := spirv.MatVecQ6KBatchPC{AddrW: w.bda, AddrX: xBDA, AddrY: yBDA, Rows: w.rows, Cols: w.cols, Batch: batch}
		e.ctx.CmdBindDispatch(cb, e.pipes.matvecQ6KBatch, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{gx, 1, 1})
		return nil
	default:
		return fmt.Errorf("unsupported GPU batched matvec tensor type %s", w.typ)
	}
}

func (e *Engine) recordLayerBatch(cb *vk.CommandBuffer, lw *gpuLayer, nextNorm uint64, batch uint32, allowCoop bool) error {
	cfg := e.Config
	eps := float32(cfg.RMSNormEps)
	d := uint32(cfg.EmbeddingLength)
	dFF := uint32(cfg.FFNLength)
	nHead := uint32(cfg.HeadCount)
	nKV := uint32(cfg.HeadCountKV)
	sc := attnScaleF32(cfg.KeyLength)
	slotStride := uint32(lw.kvSlotBytes / 4)
	useCoop := allowCoop && e.useCoopMMVQ(batch)

	if err := e.recordMatVecBatch(cb, lw.wqkv, e.scratch.normed, e.scratch.qkv, batch, allowCoop); err != nil {
		return err
	}
	e.ctx.CmdBarrierCompute(cb)

	cosAddr, sinAddr := e.rope.swaCos, e.rope.swaSin
	if lw.isFull {
		cosAddr, sinAddr = e.rope.fullCos, e.rope.fullSin
	}
	qkPC := spirv.QKNormRoPEKVBatchPC{
		AddrQKV: e.scratch.qkv, AddrQNorm: lw.qNorm, AddrKNorm: lw.kNorm,
		AddrCos: cosAddr, AddrSin: sinAddr, AddrKCache: lw.kCache, AddrVCache: lw.vCache,
		AddrMeta: e.scratch.meta, NHead: nHead, NHeadKV: nKV, KVCap: lw.kvCap,
		SlotStride: slotStride, Eps: eps,
	}
	e.ctx.CmdBindDispatch(cb, e.pipes.qkNormRoPEKVBatch, unsafe.Pointer(&qkPC), uint32(unsafe.Sizeof(qkPC)), [3]uint32{nHead + nKV, batch, 1})
	e.ctx.CmdBarrierCompute(cb)

	attnPC := spirv.AttentionGQABatchPC{
		AddrQKV: e.scratch.qkv, AddrKCache: lw.kCache, AddrVCache: lw.vCache, AddrOut: e.scratch.attnOut,
		AddrMeta: e.scratch.meta, NHead: nHead, NHeadKV: nKV, KVCap: lw.kvCap,
		KVWindow: lw.kvWindow, SlotStride: slotStride, AttnScale: sc,
	}
	e.ctx.CmdBindDispatch(cb, e.pipes.attentionGQABatch, unsafe.Pointer(&attnPC), uint32(unsafe.Sizeof(attnPC)), [3]uint32{attnGroupedGridX(nHead, nKV), batch, 1})
	e.ctx.CmdBarrierCompute(cb)

	if err := e.recordMatVecBatch(cb, lw.wo, e.scratch.attnOut, e.scratch.projOut, batch, allowCoop); err != nil {
		return err
	}
	e.ctx.CmdBarrierCompute(cb)

	postPC := spirv.PostNormAddRMSNormPC{
		AddrRes: e.scratch.h, AddrX: e.scratch.projOut,
		AddrWPost: lw.attnPost, AddrWNorm: lw.ffnNorm, AddrOut: e.scratch.normed,
		N: d, Eps: eps,
	}
	e.ctx.CmdBindDispatch(cb, e.pipes.postNormAddRMSNormBatch, unsafe.Pointer(&postPC), uint32(unsafe.Sizeof(postPC)), [3]uint32{1, batch, 1})
	e.ctx.CmdBarrierCompute(cb)

	switch {
	case useCoop && dFF >= 16384 && lw.ffnUp.typ == gguf.TypeQ4_K && e.pipes.coopMMVQGateUpSwiGLUQ4K != nil:
		pc := spirv.CoopMatMulPC{AddrW: lw.ffnUp.bda, AddrX: e.scratch.normed, AddrY: e.scratch.ffnAct, Rows: dFF, Cols: lw.ffnUp.cols, BatchT: batch}
		e.ctx.CmdBindDispatch(cb, e.pipes.coopMMVQGateUpSwiGLUQ4K, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(dFF + 63) / 64, 1, 1})
		e.ctx.CmdBarrierCompute(cb)
	case !useCoop && batch <= maxFP32Batch && lw.ffnUp.typ == gguf.TypeQ4_K:
		guPC := spirv.GateUpSwiGLUQ4KBatchPC{
			AddrW: lw.ffnUp.bda, AddrX: e.scratch.normed, AddrOut: e.scratch.ffnAct,
			DFF: dFF, Cols: lw.ffnUp.cols, Batch: batch,
		}
		e.ctx.CmdBindDispatch(cb, e.pipes.gateUpSwiGLUQ4KBatch, unsafe.Pointer(&guPC), uint32(unsafe.Sizeof(guPC)), [3]uint32{(dFF + 7) / 8, 1, 1})
		e.ctx.CmdBarrierCompute(cb)
	default:
		if err := e.recordMatVecBatch(cb, lw.ffnUp, e.scratch.normed, e.scratch.ffnGU, batch, allowCoop); err != nil {
			return err
		}
		e.ctx.CmdBarrierCompute(cb)

		swiPC := spirv.SwiGLUPC{AddrGU: e.scratch.ffnGU, AddrOut: e.scratch.ffnAct, N: dFF}
		e.ctx.CmdBindDispatch(cb, e.pipes.swigluBatch, unsafe.Pointer(&swiPC), uint32(unsafe.Sizeof(swiPC)), [3]uint32{(dFF + 1023) / 1024, batch, 1})
		e.ctx.CmdBarrierCompute(cb)
	}

	if err := e.recordMatVecBatch(cb, lw.ffnDown, e.scratch.ffnAct, e.scratch.projOut, batch, allowCoop); err != nil {
		return err
	}
	e.ctx.CmdBarrierCompute(cb)

	postPC = spirv.PostNormAddRMSNormPC{
		AddrRes: e.scratch.h, AddrX: e.scratch.projOut,
		AddrWPost: lw.ffnPost, AddrWNorm: nextNorm, AddrOut: e.scratch.normed,
		N: d, Eps: eps,
	}
	e.ctx.CmdBindDispatch(cb, e.pipes.postNormAddRMSNormBatch, unsafe.Pointer(&postPC), uint32(unsafe.Sizeof(postPC)), [3]uint32{1, batch, 1})
	e.ctx.CmdBarrierCompute(cb)
	return nil
}

func (e *Engine) validateBatchItems(items []BatchItem) error {
	if len(items) == 0 || len(items) > e.MaxBatch {
		return fmt.Errorf("batch size %d out of range [1, %d]", len(items), e.MaxBatch)
	}
	for i, it := range items {
		if it.Pos < 0 || it.Pos >= e.MaxCtx {
			return fmt.Errorf("batch[%d] pos %d out of range [0, %d)", i, it.Pos, e.MaxCtx)
		}
		if it.Token < 0 || int(it.Token) >= e.Config.VocabSize {
			return fmt.Errorf("batch[%d] token %d out of vocab [0, %d)", i, it.Token, e.Config.VocabSize)
		}
		if it.Slot < 0 || it.Slot >= e.MaxBatch {
			return fmt.Errorf("batch[%d] slot %d out of range [0, %d)", i, it.Slot, e.MaxBatch)
		}
	}
	return nil
}

func (e *Engine) recordBatchHead(cb *vk.CommandBuffer, batch uint32, wantLogits, allowCoop bool) error {
	return e.recordBatchHeadAt(cb, e.scratch.normed, batch, wantLogits, allowCoop)
}

func (e *Engine) recordBatchHeadAt(cb *vk.CommandBuffer, normedAddr uint64, batch uint32, wantLogits, allowCoop bool) error {
	vocab := uint32(e.Config.VocabSize)
	var err error
	if allowCoop && batch >= 4 && batch <= 16 && e.pipes.coopMMVQQ6K != nil && e.pipes.coopMMVQQ4K != nil {
		err = e.recordCoopMMVQ(cb, e.output, normedAddr, e.scratch.logits, batch)
	} else {
		err = e.recordMatVecBatch(cb, e.output, normedAddr, e.scratch.logits, batch, allowCoop)
	}
	if err != nil {
		return err
	}
	e.ctx.CmdBarrierCompute(cb)

	a1PC := spirv.ArgmaxStage1PC{AddrLogits: e.scratch.logits, AddrVals: e.scratch.stage1Val, AddrIdxs: e.scratch.stage1Idx, N: vocab}
	e.ctx.CmdBindDispatch(cb, e.pipes.argmaxStage1Batch, unsafe.Pointer(&a1PC), uint32(unsafe.Sizeof(a1PC)), [3]uint32{256, batch, 1})
	e.ctx.CmdBarrierCompute(cb)

	a2PC := spirv.ArgmaxStage2PC{AddrVals: e.scratch.stage1Val, AddrIdxs: e.scratch.stage1Idx, AddrOut: e.scratch.argmaxOut, Count: 256}
	e.ctx.CmdBindDispatch(cb, e.pipes.argmaxStage2Batch, unsafe.Pointer(&a2PC), uint32(unsafe.Sizeof(a2PC)), [3]uint32{1, batch, 1})
	e.ctx.CmdBarrierAll(cb)

	outOff := e.scratch.argmaxOut - e.scratch.buf.BDA
	e.ctx.CmdCopyBuffer(cb, e.scratch.buf, outOff, e.scratch.hostOut, 0, uint64(batch)*4)
	if wantLogits {
		logOff := e.scratch.logits - e.scratch.buf.BDA
		e.ctx.CmdCopyBuffer(cb, e.scratch.buf, logOff, e.scratch.hostLogit, 0, uint64(batch)*uint64(vocab)*4)
	}
	return nil
}

func (e *Engine) fillBatchMeta(items []BatchItem) uint32 {
	for i, it := range items {
		base := i * 4
		e.scratch.metaPtr[base+0] = uint32(it.Token)
		e.scratch.metaPtr[base+1] = uint32(it.Pos)
		e.scratch.metaPtr[base+2] = uint32(it.Slot)
		e.scratch.metaPtr[base+3] = 0
	}
	return uint32(len(items))
}

func (e *Engine) recordBatchLayers(cb *vk.CommandBuffer, batch uint32, allowCoop bool) error {
	d := uint32(e.Config.EmbeddingLength)
	eps := float32(e.Config.RMSNormEps)
	embPC := spirv.EmbedQ4KBatchPC{AddrW: e.tokEmbd.bda, AddrOut: e.scratch.h, AddrMeta: e.scratch.meta, Cols: d}
	e.ctx.CmdBindDispatch(cb, e.pipes.embedQ4KBatch, unsafe.Pointer(&embPC), uint32(unsafe.Sizeof(embPC)), [3]uint32{d / 256, batch, 1})
	e.ctx.CmdBarrierCompute(cb)

	normPC := spirv.RMSNormPC{AddrX: e.scratch.h, AddrW: e.layers[0].attnNorm, AddrOut: e.scratch.normed, N: d, Eps: eps}
	e.ctx.CmdBindDispatch(cb, e.pipes.rmsnormBatch, unsafe.Pointer(&normPC), uint32(unsafe.Sizeof(normPC)), [3]uint32{1, batch, 1})
	e.ctx.CmdBarrierCompute(cb)

	for i := range e.layers {
		nextNorm := e.outNorm
		if i+1 < len(e.layers) {
			nextNorm = e.layers[i+1].attnNorm
		}
		if err := e.recordLayerBatch(cb, &e.layers[i], nextNorm, batch, allowCoop); err != nil {
			return err
		}
	}
	return nil
}

func (e *Engine) recordBatchGraph(cb *vk.CommandBuffer, batch uint32, wantLogits, needArgmax, allowCoop bool) error {
	metaOff := e.scratch.meta - e.scratch.buf.BDA
	e.ctx.CmdCopyBuffer(cb, e.scratch.hostMeta, 0, e.scratch.buf, metaOff, uint64(batch)*16)
	e.ctx.CmdBarrierAll(cb)

	if err := e.recordBatchLayers(cb, batch, allowCoop); err != nil {
		return err
	}
	if needArgmax || wantLogits {
		return e.recordBatchHead(cb, batch, wantLogits, allowCoop)
	}
	return nil
}

func (e *Engine) getOrRecordBatchCB(batch uint32, allowCoop bool) (*vk.CommandBuffer, error) {
	cache := e.decodeBatchCB
	if !allowCoop {
		if batch > maxFP32Batch {
			return nil, fmt.Errorf("FP32 verify batch %d exceeds limit %d", batch, maxFP32Batch)
		}
		cache = e.verifyBatchCB[:]
	}
	if cb := cache[batch]; cb != nil {
		return cb, nil
	}
	cb, err := e.ctx.AllocCommandBuffer(e.pool)
	if err != nil {
		return nil, err
	}
	if err := e.ctx.BeginCmd(cb, 0); err != nil {
		return nil, err
	}
	if err := e.recordBatchGraph(cb, batch, false, true, allowCoop); err != nil {
		return nil, err
	}
	if err := e.ctx.EndCmd(cb); err != nil {
		return nil, err
	}
	cache[batch] = cb
	return cb, nil
}

// ForwardBatchStepEx executes one lockstep forward pass across B active sequences,
// skipping lm_head/argmax when needArgmax and wantLogits are both false.
func (e *Engine) ForwardBatchStepEx(items []BatchItem, wantLogits bool, needArgmax bool) ([]int32, error) {
	if err := e.validateBatchItems(items); err != nil {
		return nil, err
	}
	return e.executeBatchStep(items, wantLogits, needArgmax, true)
}

func (e *Engine) executeBatchStep(items []BatchItem, wantLogits, needArgmax, allowCoop bool) ([]int32, error) {
	if len(items) == 1 && items[0].Slot == 0 {
		tok, err := e.ForwardStepEx(items[0].Token, items[0].Pos, wantLogits, needArgmax)
		if err != nil {
			return nil, err
		}
		return []int32{tok}, nil
	}

	batch := e.fillBatchMeta(items)
	if e.gpuProf == nil && !wantLogits && needArgmax && len(items) >= 2 {
		cb, err := e.getOrRecordBatchCB(batch, allowCoop)
		if err != nil {
			return nil, err
		}
		if err := e.ctx.SubmitAndWait(0, cb); err != nil {
			return nil, err
		}
		out := make([]int32, len(items))
		for i := range items {
			out[i] = int32(e.scratch.hostToks[i])
		}
		return out, nil
	}

	if wantLogits {
		if err := e.ensureHostLogit(batch); err != nil {
			return nil, err
		}
	}
	cb := e.cb
	if err := e.ctx.BeginCmd(cb, vk.CmdUsageOneTime); err != nil {
		return nil, err
	}
	if e.gpuProf != nil {
		e.gpuProf.BeginCB(cb, "batch_step")
	}
	if err := e.recordBatchGraph(cb, batch, wantLogits, needArgmax, allowCoop); err != nil {
		return nil, err
	}
	if err := e.finishBatchCB(cb); err != nil {
		return nil, err
	}

	out := make([]int32, len(items))
	if needArgmax || wantLogits {
		for i := range items {
			out[i] = int32(e.scratch.hostToks[i])
		}
	}
	return out, nil
}

func (e *Engine) finishBatchCB(cb *vk.CommandBuffer) error {
	if e.gpuProf != nil {
		e.gpuProf.EndCB(cb)
	}
	if err := e.ctx.EndCmd(cb); err != nil {
		return err
	}
	if err := e.ctx.SubmitAndWait(0, cb); err != nil {
		return err
	}
	if e.gpuProf != nil {
		return e.gpuProf.Flush()
	}
	return nil
}
