package engine

import (
	"fmt"
	"unsafe"

	"github.com/sasasin/sokuyaku/internal/gguf"
	"github.com/sasasin/sokuyaku/internal/spirv"
	"github.com/sasasin/sokuyaku/internal/vk"
)

func (e *Engine) recordMatVec(cb *vk.CommandBuffer, w gpuTensor, xBDA, yBDA uint64) error {
	gx := (w.rows + 7) / 8
	switch w.typ {
	case gguf.TypeQ4_K:
		pc := spirv.MatVecQ4KPC{AddrW: w.bda, AddrX: xBDA, AddrY: yBDA, Rows: w.rows, Cols: w.cols}
		e.ctx.CmdBindDispatch(cb, e.pipes.matvecQ4K, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{gx, 1, 1})
		return nil
	case gguf.TypeQ6_K:
		pc := spirv.MatVecQ6KPC{AddrW: w.bda, AddrX: xBDA, AddrY: yBDA, Rows: w.rows, Cols: w.cols}
		e.ctx.CmdBindDispatch(cb, e.pipes.matvecQ6K, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{gx, 1, 1})
		return nil
	default:
		return fmt.Errorf("unsupported GPU matvec tensor type %s", w.typ)
	}
}

func (e *Engine) recordLayer(cb *vk.CommandBuffer, lw *gpuLayer, nextNorm uint64) error {
	cfg := e.Config
	eps := float32(cfg.RMSNormEps)
	d := uint32(cfg.EmbeddingLength)
	dFF := uint32(cfg.FFNLength)
	nHead := uint32(cfg.HeadCount)
	nKV := uint32(cfg.HeadCountKV)
	sc := attnScaleF32(cfg.KeyLength)

	if err := e.recordMatVec(cb, lw.wqkv, e.scratch.normed, e.scratch.qkv); err != nil {
		return err
	}
	e.ctx.CmdBarrierCompute(cb)

	cosAddr, sinAddr := e.rope.swaCos, e.rope.swaSin
	if lw.isFull {
		cosAddr, sinAddr = e.rope.fullCos, e.rope.fullSin
	}
	qkPC := spirv.QKNormRoPEKVPC{
		AddrQKV: e.scratch.qkv, AddrQNorm: lw.qNorm, AddrKNorm: lw.kNorm,
		AddrCos: cosAddr, AddrSin: sinAddr, AddrKCache: lw.kCache, AddrVCache: lw.vCache,
		AddrMeta: e.scratch.meta, NHead: nHead, NHeadKV: nKV, KVCap: lw.kvCap, Eps: eps,
	}
	e.ctx.CmdBindDispatch(cb, e.pipes.qkNormRoPEKV, unsafe.Pointer(&qkPC), uint32(unsafe.Sizeof(qkPC)), [3]uint32{nHead + nKV, 1, 1})
	e.ctx.CmdBarrierCompute(cb)

	attnPC := spirv.AttentionGQAPC{
		AddrQKV: e.scratch.qkv, AddrKCache: lw.kCache, AddrVCache: lw.vCache, AddrOut: e.scratch.attnOut,
		AddrMeta: e.scratch.meta, NHead: nHead, NHeadKV: nKV, KVCap: lw.kvCap, KVWindow: lw.kvWindow, AttnScale: sc,
	}
	e.ctx.CmdBindDispatch(cb, e.pipes.attentionGQA, unsafe.Pointer(&attnPC), uint32(unsafe.Sizeof(attnPC)), [3]uint32{nHead, 1, 1})
	e.ctx.CmdBarrierCompute(cb)

	if err := e.recordMatVec(cb, lw.wo, e.scratch.attnOut, e.scratch.projOut); err != nil {
		return err
	}
	e.ctx.CmdBarrierCompute(cb)

	postPC := spirv.PostNormAddRMSNormPC{
		AddrRes: e.scratch.h, AddrX: e.scratch.projOut,
		AddrWPost: lw.attnPost, AddrWNorm: lw.ffnNorm, AddrOut: e.scratch.normed,
		N: d, Eps: eps,
	}
	e.ctx.CmdBindDispatch(cb, e.pipes.postNormAddRMSNorm, unsafe.Pointer(&postPC), uint32(unsafe.Sizeof(postPC)), [3]uint32{1, 1, 1})
	e.ctx.CmdBarrierCompute(cb)

	if lw.ffnUp.typ == gguf.TypeQ4_K {
		guPC := spirv.GateUpSwiGLUQ4KPC{AddrW: lw.ffnUp.bda, AddrX: e.scratch.normed, AddrOut: e.scratch.ffnAct, DFF: dFF, Cols: lw.ffnUp.cols}
		e.ctx.CmdBindDispatch(cb, e.pipes.gateUpSwiGLUQ4K, unsafe.Pointer(&guPC), uint32(unsafe.Sizeof(guPC)), [3]uint32{(dFF + 3) / 4, 1, 1})
		e.ctx.CmdBarrierCompute(cb)
	} else {
		if err := e.recordMatVec(cb, lw.ffnUp, e.scratch.normed, e.scratch.ffnGU); err != nil {
			return err
		}
		e.ctx.CmdBarrierCompute(cb)
		swiPC := spirv.SwiGLUPC{AddrGU: e.scratch.ffnGU, AddrOut: e.scratch.ffnAct, N: dFF}
		e.ctx.CmdBindDispatch(cb, e.pipes.swiglu, unsafe.Pointer(&swiPC), uint32(unsafe.Sizeof(swiPC)), [3]uint32{(dFF + 255) / 256, 1, 1})
		e.ctx.CmdBarrierCompute(cb)
	}

	if err := e.recordMatVec(cb, lw.ffnDown, e.scratch.ffnAct, e.scratch.projOut); err != nil {
		return err
	}
	e.ctx.CmdBarrierCompute(cb)

	postPC = spirv.PostNormAddRMSNormPC{
		AddrRes: e.scratch.h, AddrX: e.scratch.projOut,
		AddrWPost: lw.ffnPost, AddrWNorm: nextNorm, AddrOut: e.scratch.normed,
		N: d, Eps: eps,
	}
	e.ctx.CmdBindDispatch(cb, e.pipes.postNormAddRMSNorm, unsafe.Pointer(&postPC), uint32(unsafe.Sizeof(postPC)), [3]uint32{1, 1, 1})
	e.ctx.CmdBarrierCompute(cb)
	return nil
}

// ForwardStep executes one token forward pass at pos in a single Vulkan command buffer.
// When wantLogits is true, full logits are copied to the host staging buffer (accessible via LastLogits).
func (e *Engine) ForwardStep(tok int32, pos int, wantLogits bool) (int32, error) {
	return e.ForwardStepEx(tok, pos, wantLogits, true)
}

func (e *Engine) recordDecodeGraph(cb *vk.CommandBuffer, wantLogits, needArgmax bool) error {
	d := uint32(e.Config.EmbeddingLength)
	eps := float32(e.Config.RMSNormEps)
	vocab := uint32(e.Config.VocabSize)

	metaOff := e.scratch.meta - e.scratch.buf.BDA
	e.ctx.CmdCopyBuffer(cb, e.scratch.hostMeta, 0, e.scratch.buf, metaOff, 16)
	e.ctx.CmdBarrierAll(cb)

	embPC := spirv.EmbedQ4KPC{AddrW: e.tokEmbd.bda, AddrOut: e.scratch.h, AddrMeta: e.scratch.meta, Cols: d}
	e.ctx.CmdBindDispatch(cb, e.pipes.embedQ4K, unsafe.Pointer(&embPC), uint32(unsafe.Sizeof(embPC)), [3]uint32{d / 256, 1, 1})
	e.ctx.CmdBarrierCompute(cb)

	normPC := spirv.RMSNormPC{AddrX: e.scratch.h, AddrW: e.layers[0].attnNorm, AddrOut: e.scratch.normed, N: d, Eps: eps}
	e.ctx.CmdBindDispatch(cb, e.pipes.rmsnorm, unsafe.Pointer(&normPC), uint32(unsafe.Sizeof(normPC)), [3]uint32{1, 1, 1})
	e.ctx.CmdBarrierCompute(cb)

	for i := range e.layers {
		nextNorm := e.outNorm
		if i+1 < len(e.layers) {
			nextNorm = e.layers[i+1].attnNorm
		}
		if err := e.recordLayer(cb, &e.layers[i], nextNorm); err != nil {
			return err
		}
	}

	if !needArgmax && !wantLogits {
		return nil
	}
	if err := e.recordMatVec(cb, e.output, e.scratch.normed, e.scratch.logits); err != nil {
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

func (e *Engine) prerecordDecodeCB() error {
	if err := e.ctx.BeginCmd(e.decodeCB, 0); err != nil {
		return err
	}
	if err := e.recordDecodeGraph(e.decodeCB, false, true); err != nil {
		return err
	}
	return e.ctx.EndCmd(e.decodeCB)
}

// ForwardStepEx executes one token forward pass at pos, skipping lm_head/argmax when needArgmax is false.
func (e *Engine) ForwardStepEx(tok int32, pos int, wantLogits bool, needArgmax bool) (int32, error) {
	if pos < 0 || pos >= e.MaxCtx {
		return 0, fmt.Errorf("position %d out of range [0, %d)", pos, e.MaxCtx)
	}
	if tok < 0 || int(tok) >= e.Config.VocabSize {
		return 0, fmt.Errorf("token %d out of vocab [0, %d)", tok, e.Config.VocabSize)
	}

	e.scratch.metaPtr[0] = uint32(tok)
	e.scratch.metaPtr[1] = uint32(pos)
	if e.gpuProf == nil && !wantLogits && needArgmax && e.decodeCB != nil {
		if err := e.ctx.SubmitAndWait(0, e.decodeCB); err != nil {
			return 0, err
		}
		return int32(*e.scratch.hostTok), nil
	}

	if wantLogits {
		if err := e.ensureHostLogit(1); err != nil {
			return 0, err
		}
	}
	cb := e.cb
	if err := e.ctx.BeginCmd(cb, vk.CmdUsageOneTime); err != nil {
		return 0, err
	}
	if e.gpuProf != nil {
		e.gpuProf.BeginCB(cb, "decode_step")
	}
	if err := e.recordDecodeGraph(cb, wantLogits, needArgmax); err != nil {
		return 0, err
	}
	if e.gpuProf != nil {
		e.gpuProf.EndCB(cb)
	}
	if err := e.ctx.EndCmd(cb); err != nil {
		return 0, err
	}
	if err := e.ctx.SubmitAndWait(0, cb); err != nil {
		return 0, err
	}
	if e.gpuProf != nil {
		if err := e.gpuProf.Flush(); err != nil {
			return 0, err
		}
	}
	if !needArgmax && !wantLogits {
		return 0, nil
	}
	return int32(*e.scratch.hostTok), nil
}

// LastLogits returns the host-mapped logits slice populated by ForwardStep(..., true).
func (e *Engine) LastLogits() []float32 {
	vocab := e.Config.VocabSize
	if vocab <= 0 || vocab > len(e.scratch.logitsPtr) {
		return e.scratch.logitsPtr
	}
	return e.scratch.logitsPtr[:vocab]
}

// CopyF32OnGPU copies n float32 elements between two BDA device addresses using BuildCopyF32.
func (e *Engine) CopyF32OnGPU(srcBDA, dstBDA uint64, n uint32) error {
	if err := e.ctx.BeginCmd(e.cb, vk.CmdUsageOneTime); err != nil {
		return err
	}
	e.pipes.DispatchCopyF32(e.cb, srcBDA, dstBDA, n)
	e.ctx.CmdBarrierAll(e.cb)
	if err := e.ctx.EndCmd(e.cb); err != nil {
		return err
	}
	return e.ctx.SubmitAndWait(0, e.cb)
}
