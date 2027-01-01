package engine

import (
	"fmt"
	"unsafe"

	"github.com/sasasin/sokuyaku/internal/gguf"
	"github.com/sasasin/sokuyaku/internal/spirv"
	"github.com/sasasin/sokuyaku/internal/vk"
)

func (e *Engine) useCoop128(batchT uint32) bool {
	if e.pipes.coopMatMulQ4K128x128 == nil || e.pipes.coopMatMulQ6K128x128 == nil {
		return false
	}
	// Smaller hidden sizes need more M-tiles before 128x128 saturates 64 CUs.
	switch {
	case e.Config.EmbeddingLength <= 1536:
		return batchT > 320
	case e.Config.EmbeddingLength <= 2560:
		return batchT >= 192
	default:
		return batchT >= 128
	}
}

func (e *Engine) recordCoopMatMul(cb *vk.CommandBuffer, w gpuTensor, xBDA, yBDA uint64, batchT uint32) error {
	if batchT <= 16 && e.pipes.coopMMVQQ4K != nil && e.pipes.coopMMVQQ6K != nil {
		return e.recordCoopMMVQ(cb, w, xBDA, yBDA, batchT)
	}
	gx := (w.rows + 63) / 64
	pc := spirv.CoopMatMulPC{AddrW: w.bda, AddrX: xBDA, AddrY: yBDA, Rows: w.rows, Cols: w.cols, BatchT: batchT}
	use128 := e.useCoop128(batchT)
	gy := (batchT + 63) / 64
	if use128 {
		gx = (w.rows + 127) / 128
		gy = (batchT + 127) / 128
	}
	switch w.typ {
	case gguf.TypeQ4_K:
		pipe := e.pipes.coopMatMulQ4K
		if use128 {
			pipe = e.pipes.coopMatMulQ4K128x128
		}
		e.ctx.CmdBindDispatch(cb, pipe, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{gx, gy, 1})
		return nil
	case gguf.TypeQ6_K:
		pipe := e.pipes.coopMatMulQ6K
		if use128 {
			pipe = e.pipes.coopMatMulQ6K128x128
		}
		e.ctx.CmdBindDispatch(cb, pipe, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{gx, gy, 1})
		return nil
	default:
		return fmt.Errorf("unsupported CoopMat tensor type %s", w.typ)
	}
}

type prefillSpan struct {
	rowOff   uint32
	startPos uint32
	batchT   uint32
	slot     uint32
}

type prefillAttnMode struct {
	attnBatchN uint32
	spans      []prefillSpan
}

const flashAttnMinSpan = 32

func (e *Engine) detectRaggedAttnMode(items []BatchItem) prefillAttnMode {
	n := uint32(len(items))
	if e.pipes.flashAttnPrefill == nil || n < flashAttnMinSpan {
		return prefillAttnMode{attnBatchN: n}
	}
	var spans []prefillSpan
	var firstSpanOff uint32
	sawSpan := false
	i := 0
	for i < len(items) {
		j := i + 1
		for j < len(items) && items[j].Slot == items[i].Slot && items[j].Pos == items[j-1].Pos+1 {
			j++
		}
		spanLen := uint32(j - i)
		if spanLen >= flashAttnMinSpan {
			if !sawSpan {
				firstSpanOff = uint32(i)
				sawSpan = true
			}
			spans = append(spans, prefillSpan{
				rowOff:   uint32(i),
				startPos: uint32(items[i].Pos),
				batchT:   spanLen,
				slot:     uint32(items[i].Slot),
			})
		} else if sawSpan {
			// Non-span tokens after a large span cannot be covered by a single leading attention_gqa_batch dispatch.
			return prefillAttnMode{attnBatchN: n}
		}
		i = j
	}
	if !sawSpan {
		return prefillAttnMode{attnBatchN: n}
	}
	return prefillAttnMode{attnBatchN: firstSpanOff, spans: spans}
}

func (e *Engine) recordLayerPrefill(cb *vk.CommandBuffer, lw *gpuLayer, nextNorm uint64, batchT uint32, mode prefillAttnMode) error {
	cfg := e.Config
	eps := float32(cfg.RMSNormEps)
	d := uint32(cfg.EmbeddingLength)
	dFF := uint32(cfg.FFNLength)
	nHead := uint32(cfg.HeadCount)
	nKV := uint32(cfg.HeadCountKV)
	sc := attnScaleF32(cfg.KeyLength)
	slotStride := uint32(lw.kvSlotBytes / 4)

	if err := e.recordCoopMatMul(cb, lw.wqkv, e.scratch.normed, e.scratch.qkv, batchT); err != nil {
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
	e.ctx.CmdBindDispatch(cb, e.pipes.qkNormRoPEKVBatch, unsafe.Pointer(&qkPC), uint32(unsafe.Sizeof(qkPC)), [3]uint32{nHead + nKV, batchT, 1})
	e.ctx.CmdBarrierCompute(cb)

	if mode.attnBatchN > 0 {
		attnPC := spirv.AttentionGQABatchPC{
			AddrQKV: e.scratch.qkv, AddrKCache: lw.kCache, AddrVCache: lw.vCache, AddrOut: e.scratch.attnOut,
			AddrMeta: e.scratch.meta, NHead: nHead, NHeadKV: nKV, KVCap: lw.kvCap,
			KVWindow: lw.kvWindow, SlotStride: slotStride, AttnScale: sc,
		}
		e.ctx.CmdBindDispatch(cb, e.pipes.attentionGQABatch, unsafe.Pointer(&attnPC), uint32(unsafe.Sizeof(attnPC)), [3]uint32{attnGroupedGridX(nHead, nKV), mode.attnBatchN, 1})
	}
	for _, sp := range mode.spans {
		faPC := spirv.FlashAttnPrefillPC{
			AddrQKV: e.scratch.qkv, AddrKCache: lw.kCache, AddrVCache: lw.vCache, AddrOut: e.scratch.attnOut,
			NHead: nHead, NHeadKV: nKV, StartPos: sp.startPos, BatchT: sp.batchT,
			KVCap: lw.kvCap, KVWindow: lw.kvWindow, SlotStride: slotStride, SlotIdx: sp.slot,
			AttnScale: sc, RowOff: sp.rowOff,
		}
		e.ctx.CmdBindDispatch(cb, e.pipes.flashAttnPrefill, unsafe.Pointer(&faPC), uint32(unsafe.Sizeof(faPC)), [3]uint32{(sp.batchT + 63) / 64, nHead, 1})
	}
	e.ctx.CmdBarrierCompute(cb)

	if err := e.recordCoopMatMul(cb, lw.wo, e.scratch.attnOut, e.scratch.projOut, batchT); err != nil {
		return err
	}
	e.ctx.CmdBarrierCompute(cb)

	postPC := spirv.PostNormAddRMSNormPC{
		AddrRes: e.scratch.h, AddrX: e.scratch.projOut,
		AddrWPost: lw.attnPost, AddrWNorm: lw.ffnNorm, AddrOut: e.scratch.normed,
		N: d, Eps: eps,
	}
	e.ctx.CmdBindDispatch(cb, e.pipes.postNormAddRMSNormBatch, unsafe.Pointer(&postPC), uint32(unsafe.Sizeof(postPC)), [3]uint32{1, batchT, 1})
	e.ctx.CmdBarrierCompute(cb)

	if batchT <= 16 && dFF >= 16384 && lw.ffnUp.typ == gguf.TypeQ4_K && e.pipes.coopMMVQGateUpSwiGLUQ4K != nil {
		pc := spirv.CoopMatMulPC{AddrW: lw.ffnUp.bda, AddrX: e.scratch.normed, AddrY: e.scratch.ffnAct, Rows: dFF, Cols: lw.ffnUp.cols, BatchT: batchT}
		e.ctx.CmdBindDispatch(cb, e.pipes.coopMMVQGateUpSwiGLUQ4K, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(dFF + 63) / 64, 1, 1})
		e.ctx.CmdBarrierCompute(cb)
	} else {
		if err := e.recordCoopMatMul(cb, lw.ffnUp, e.scratch.normed, e.scratch.ffnGU, batchT); err != nil {
			return err
		}
		e.ctx.CmdBarrierCompute(cb)

		swiPC := spirv.SwiGLUPC{AddrGU: e.scratch.ffnGU, AddrOut: e.scratch.ffnAct, N: dFF}
		e.ctx.CmdBindDispatch(cb, e.pipes.swigluBatch, unsafe.Pointer(&swiPC), uint32(unsafe.Sizeof(swiPC)), [3]uint32{(dFF + 1023) / 1024, batchT, 1})
		e.ctx.CmdBarrierCompute(cb)
	}

	if err := e.recordCoopMatMul(cb, lw.ffnDown, e.scratch.ffnAct, e.scratch.projOut, batchT); err != nil {
		return err
	}
	e.ctx.CmdBarrierCompute(cb)

	postPC = spirv.PostNormAddRMSNormPC{
		AddrRes: e.scratch.h, AddrX: e.scratch.projOut,
		AddrWPost: lw.ffnPost, AddrWNorm: nextNorm, AddrOut: e.scratch.normed,
		N: d, Eps: eps,
	}
	e.ctx.CmdBindDispatch(cb, e.pipes.postNormAddRMSNormBatch, unsafe.Pointer(&postPC), uint32(unsafe.Sizeof(postPC)), [3]uint32{1, batchT, 1})
	e.ctx.CmdBarrierCompute(cb)
	return nil
}

func (e *Engine) recordSingleHead(cb *vk.CommandBuffer, normedAddr uint64, wantLogits bool) error {
	vocab := uint32(e.Config.VocabSize)
	if err := e.recordMatVec(cb, e.output, normedAddr, e.scratch.logits); err != nil {
		return err
	}
	e.ctx.CmdBarrierCompute(cb)

	a1PC := spirv.ArgmaxStage1PC{AddrLogits: e.scratch.logits, AddrVals: e.scratch.stage1Val, AddrIdxs: e.scratch.stage1Idx, N: vocab}
	e.ctx.CmdBindDispatch(cb, e.pipes.argmaxStage1, unsafe.Pointer(&a1PC), uint32(unsafe.Sizeof(a1PC)), [3]uint32{256, 1, 1})
	e.ctx.CmdBarrierCompute(cb)

	a2PC := spirv.ArgmaxStage2PC{AddrVals: e.scratch.stage1Val, AddrIdxs: e.scratch.stage1Idx, AddrOut: e.scratch.argmaxOut, Count: 256}
	e.ctx.CmdBindDispatch(cb, e.pipes.argmaxStage2, unsafe.Pointer(&a2PC), uint32(unsafe.Sizeof(a2PC)), [3]uint32{1, 1, 1})
	e.ctx.CmdBarrierAll(cb)

	outOff := e.scratch.argmaxOut - e.scratch.buf.BDA
	e.ctx.CmdCopyBuffer(cb, e.scratch.buf, outOff, e.scratch.hostOut, 0, 4)
	if wantLogits {
		logOff := e.scratch.logits - e.scratch.buf.BDA
		e.ctx.CmdCopyBuffer(cb, e.scratch.buf, logOff, e.scratch.hostLogit, 0, uint64(vocab)*4)
	}
	return nil
}

type raggedHeadCfg struct {
	outIndices []int
	wantLogits bool
}

func seqIndices(n int) []int {
	if n <= 0 {
		return nil
	}
	out := make([]int, n)
	for i := range n {
		out[i] = i
	}
	return out
}

func isContiguousLeading(indices []int) bool {
	for i, idx := range indices {
		if idx != i {
			return false
		}
	}
	return true
}

func (e *Engine) prefillChunk(tokens []int32, startPos, slot int, wantLogits, needArgmax bool) (int32, error) {
	items := make([]BatchItem, len(tokens))
	for i, tok := range tokens {
		items[i] = BatchItem{Token: tok, Pos: startPos + i, Slot: slot}
	}
	head := raggedHeadCfg{wantLogits: wantLogits}
	if needArgmax || wantLogits {
		head.outIndices = []int{len(tokens) - 1}
	}
	mode := prefillAttnMode{attnBatchN: uint32(len(tokens))}
	if len(tokens) >= flashAttnMinSpan && e.pipes.flashAttnPrefill != nil {
		mode = prefillAttnMode{
			spans: []prefillSpan{{startPos: uint32(startPos), batchT: uint32(len(tokens)), slot: uint32(slot)}},
		}
	}
	out, err := e.runRaggedChunk(items, head, mode)
	if err != nil || len(out) == 0 {
		return 0, err
	}
	return out[0], nil
}

func (e *Engine) recordRaggedHead(cb *vk.CommandBuffer, d uint32, head raggedHeadCfg) error {
	nOut := len(head.outIndices)
	if nOut == 0 && !head.wantLogits {
		return nil
	}
	if nOut == 1 {
		normedAddr := e.scratch.normed + uint64(head.outIndices[0])*uint64(d)*4
		return e.recordSingleHead(cb, normedAddr, head.wantLogits)
	}
	normedAddr := e.scratch.normed
	if !isContiguousLeading(head.outIndices) {
		rowBytes := uint64(d) * 4
		for k, idx := range head.outIndices {
			e.pipes.DispatchCopyF32(cb, e.scratch.normed+uint64(idx)*rowBytes, e.scratch.h+uint64(k)*rowBytes, d)
		}
		e.ctx.CmdBarrierCompute(cb)
		normedAddr = e.scratch.h
	}
	return e.recordBatchHeadAt(cb, normedAddr, uint32(nOut), head.wantLogits, true)
}

func (e *Engine) runRaggedChunk(items []BatchItem, head raggedHeadCfg, mode prefillAttnMode) ([]int32, error) {
	nOut := len(head.outIndices)
	if head.wantLogits {
		if err := e.ensureHostLogit(max(uint32(nOut), 1)); err != nil {
			return nil, err
		}
	}
	batchT := e.fillBatchMeta(items)

	cb := e.cb
	if err := e.ctx.BeginCmd(cb, vk.CmdUsageOneTime); err != nil {
		return nil, err
	}
	if e.gpuProf != nil {
		e.gpuProf.BeginCB(cb, "prefill_chunk")
	}

	metaOff := e.scratch.meta - e.scratch.buf.BDA
	e.ctx.CmdCopyBuffer(cb, e.scratch.hostMeta, 0, e.scratch.buf, metaOff, uint64(batchT)*16)
	e.ctx.CmdBarrierAll(cb)

	d := uint32(e.Config.EmbeddingLength)
	eps := float32(e.Config.RMSNormEps)

	embPC := spirv.EmbedQ4KBatchPC{AddrW: e.tokEmbd.bda, AddrOut: e.scratch.h, AddrMeta: e.scratch.meta, Cols: d}
	e.ctx.CmdBindDispatch(cb, e.pipes.embedQ4KBatch, unsafe.Pointer(&embPC), uint32(unsafe.Sizeof(embPC)), [3]uint32{d / 256, batchT, 1})
	e.ctx.CmdBarrierCompute(cb)

	normPC := spirv.RMSNormPC{AddrX: e.scratch.h, AddrW: e.layers[0].attnNorm, AddrOut: e.scratch.normed, N: d, Eps: eps}
	e.ctx.CmdBindDispatch(cb, e.pipes.rmsnormBatch, unsafe.Pointer(&normPC), uint32(unsafe.Sizeof(normPC)), [3]uint32{1, batchT, 1})
	e.ctx.CmdBarrierCompute(cb)

	for i := range e.layers {
		nextNorm := e.outNorm
		if i+1 < len(e.layers) {
			nextNorm = e.layers[i+1].attnNorm
		}
		if err := e.recordLayerPrefill(cb, &e.layers[i], nextNorm, batchT, mode); err != nil {
			return nil, err
		}
	}
	if err := e.recordRaggedHead(cb, d, head); err != nil {
		return nil, err
	}
	if err := e.finishBatchCB(cb); err != nil {
		return nil, err
	}
	if nOut == 0 && !head.wantLogits {
		return nil, nil
	}
	out := make([]int32, nOut)
	for i := range nOut {
		out[i] = int32(e.scratch.hostToks[i])
	}
	return out, nil
}

func (e *Engine) validateRaggedItems(items []BatchItem, label string) error {
	for i, it := range items {
		if it.Pos < 0 || it.Pos >= e.MaxCtx {
			return fmt.Errorf("%s[%d] pos %d out of range [0, %d)", label, i, it.Pos, e.MaxCtx)
		}
		if it.Token < 0 || int(it.Token) >= e.Config.VocabSize {
			return fmt.Errorf("%s[%d] token %d out of vocab [0, %d)", label, i, it.Token, e.Config.VocabSize)
		}
		if it.Slot < 0 || it.Slot >= e.MaxBatch {
			return fmt.Errorf("%s[%d] slot %d out of range [0, %d)", label, i, it.Slot, e.MaxBatch)
		}
	}
	return nil
}

// ForwardMixedStep executes a single chunked prefill + decode ragged batch (up to prefillMaxT tokens)
// and computes lm_head/argmax for the leading numOutputs items.
func (e *Engine) ForwardMixedStep(items []BatchItem, numOutputs int) ([]int32, error) {
	if numOutputs < 0 || numOutputs > len(items) || numOutputs > e.MaxBatch {
		return nil, fmt.Errorf("mixed step numOutputs %d out of range [0, %d]", numOutputs, min(len(items), e.MaxBatch))
	}
	return e.ForwardMixedStepOut(items, seqIndices(numOutputs))
}

// ForwardMixedStepOut executes a single chunked prefill + decode ragged batch (up to prefillMaxT tokens),
// automatically dispatching FlashAttention for contiguous spans (>= 32 tokens), and computes
// lm_head/argmax for the specified outIndices rows.
func (e *Engine) ForwardMixedStepOut(items []BatchItem, outIndices []int) ([]int32, error) {
	if !e.HasCoopMat() {
		return nil, fmt.Errorf("cooperative matrix prefill unavailable")
	}
	if len(items) == 0 || len(items) > prefillMaxT {
		return nil, fmt.Errorf("mixed step length %d out of range [1, %d]", len(items), prefillMaxT)
	}
	if len(outIndices) > len(items) || len(outIndices) > e.MaxBatch {
		return nil, fmt.Errorf("mixed step outIndices length %d out of range [0, %d]", len(outIndices), min(len(items), e.MaxBatch))
	}
	for i, idx := range outIndices {
		if idx < 0 || idx >= len(items) {
			return nil, fmt.Errorf("mixed step outIndices[%d]=%d out of range [0, %d)", i, idx, len(items))
		}
	}
	if err := e.validateRaggedItems(items, "mixed step"); err != nil {
		return nil, err
	}
	return e.runRaggedChunk(items, raggedHeadCfg{outIndices: outIndices}, e.detectRaggedAttnMode(items))
}

// ForwardPrefillRagged populates KV caches across multiple slots/positions in shared CoopMat chunks of up to prefillMaxT.
// Tokens belonging to the same slot must be ordered by strictly increasing Pos.
func (e *Engine) ForwardPrefillRagged(items []BatchItem) error {
	if !e.HasCoopMat() {
		return fmt.Errorf("cooperative matrix prefill unavailable")
	}
	if len(items) == 0 {
		return nil
	}
	if err := e.validateRaggedItems(items, "ragged prefill"); err != nil {
		return err
	}
	for off := 0; off < len(items); off += prefillMaxT {
		end := min(off+prefillMaxT, len(items))
		if _, err := e.ForwardMixedStep(items[off:end], 0); err != nil {
			return err
		}
	}
	return nil
}

// ForwardPrefill processes tokens into slot's KV cache starting at startPos using FP16 CoopMat GEMM
// in chunks of up to prefillMaxT, computing lm_head/argmax only for the final token when requested.
func (e *Engine) ForwardPrefill(tokens []int32, startPos, slot int, wantLogits, needArgmax bool) (int32, error) {
	if !e.HasCoopMat() {
		return 0, fmt.Errorf("cooperative matrix prefill unavailable")
	}
	if len(tokens) == 0 {
		return 0, fmt.Errorf("prefill tokens must not be empty")
	}
	if startPos < 0 || startPos+len(tokens) > e.MaxCtx {
		return 0, fmt.Errorf("prefill range [%d, %d) exceeds max context %d", startPos, startPos+len(tokens), e.MaxCtx)
	}
	if slot < 0 || slot >= e.MaxBatch {
		return 0, fmt.Errorf("prefill slot %d out of range [0, %d)", slot, e.MaxBatch)
	}
	var lastTok int32
	var err error
	for off := 0; off < len(tokens); off += prefillMaxT {
		end := min(off+prefillMaxT, len(tokens))
		isLast := end == len(tokens)
		lastTok, err = e.prefillChunk(tokens[off:end], startPos+off, slot, wantLogits && isLast, needArgmax && isLast)
		if err != nil {
			return 0, err
		}
	}
	return lastTok, nil
}
