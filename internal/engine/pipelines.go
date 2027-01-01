package engine

import (
	"fmt"
	"unsafe"

	"github.com/sasasin/sokuyaku/internal/spirv"
	"github.com/sasasin/sokuyaku/internal/vk"
)

// Pipelines holds all compiled Vulkan compute pipelines for PLaMo-3 inference.
type Pipelines struct {
	ctx                     *vk.Context
	copyF32                 *vk.ComputePipeline
	embedQ4K                *vk.ComputePipeline
	rmsnorm                 *vk.ComputePipeline
	postNormAddRMSNorm      *vk.ComputePipeline
	matvecQ4K               *vk.ComputePipeline
	matvecQ6K               *vk.ComputePipeline
	qkNormRoPEKV            *vk.ComputePipeline
	attentionGQA            *vk.ComputePipeline
	swiglu                  *vk.ComputePipeline
	gateUpSwiGLUQ4K         *vk.ComputePipeline
	argmaxStage1            *vk.ComputePipeline
	argmaxStage2            *vk.ComputePipeline
	embedQ4KBatch           *vk.ComputePipeline
	rmsnormBatch            *vk.ComputePipeline
	postNormAddRMSNormBatch *vk.ComputePipeline
	matvecQ4KBatch          *vk.ComputePipeline
	matvecQ6KBatch          *vk.ComputePipeline
	qkNormRoPEKVBatch       *vk.ComputePipeline
	attentionGQABatch       *vk.ComputePipeline
	swigluBatch             *vk.ComputePipeline
	gateUpSwiGLUQ4KBatch    *vk.ComputePipeline
	argmaxStage1Batch       *vk.ComputePipeline
	argmaxStage2Batch       *vk.ComputePipeline
	coopMatMulQ4K           *vk.ComputePipeline
	coopMatMulQ6K           *vk.ComputePipeline
	coopMatMulQ4K128x128    *vk.ComputePipeline
	coopMatMulQ6K128x128    *vk.ComputePipeline
	coopMMVQQ4K             *vk.ComputePipeline
	coopMMVQQ6K             *vk.ComputePipeline
	coopMMVQGateUpSwiGLUQ4K *vk.ComputePipeline
	flashAttnPrefill        *vk.ComputePipeline
	repackQ4KSoA            *vk.ComputePipeline
	repackQ6KSoA            *vk.ComputePipeline
	named                   []*vk.ComputePipeline
}

// NewPipelines compiles all production compute pipelines on ctx.
func NewPipelines(ctx *vk.Context) (*Pipelines, error) {
	p := &Pipelines{ctx: ctx}
	if err := initPipelinesCore(ctx, p); err != nil {
		p.Close()
		return nil, err
	}
	if err := initPipelinesAttnFFN(ctx, p); err != nil {
		p.Close()
		return nil, err
	}
	if err := initPipelinesBatchCore(ctx, p); err != nil {
		p.Close()
		return nil, err
	}
	if err := initPipelinesBatchAttnFFN(ctx, p); err != nil {
		p.Close()
		return nil, err
	}
	if err := initPipelinesPrefill(ctx, p); err != nil {
		p.Close()
		return nil, err
	}
	if err := initPipelinesRepack(ctx, p); err != nil {
		p.Close()
		return nil, err
	}
	return p, nil
}

func initPipelinesCore(ctx *vk.Context, p *Pipelines) error {
	var copyPC spirv.CopyF32PC
	var embPC spirv.EmbedQ4KPC
	var normPC spirv.RMSNormPC
	var postPC spirv.PostNormAddRMSNormPC
	var q4PC spirv.MatVecQ4KPC
	var q6PC spirv.MatVecQ6KPC

	var err error
	if p.copyF32, err = ctx.CreateComputePipeline(spirv.BuildCopyF32(), uint32(unsafe.Sizeof(copyPC)), 32); err != nil {
		return fmt.Errorf("create copy_f32: %w", err)
	}
	p.copyF32.Name = "copy_f32"
	ctx.SetPipelineName(p.copyF32, "copy_f32")
	p.named = append(p.named, p.copyF32)

	if p.embedQ4K, err = ctx.CreateComputePipeline(spirv.BuildEmbedLookupQ4K(), uint32(unsafe.Sizeof(embPC)), 32); err != nil {
		return fmt.Errorf("create embed_q4k: %w", err)
	}
	p.embedQ4K.Name = "embed_q4k"
	ctx.SetPipelineName(p.embedQ4K, "embed_q4k")
	p.named = append(p.named, p.embedQ4K)

	if p.rmsnorm, err = ctx.CreateComputePipeline(spirv.BuildRMSNorm(), uint32(unsafe.Sizeof(normPC)), 32); err != nil {
		return fmt.Errorf("create rmsnorm: %w", err)
	}
	p.rmsnorm.Name = "rmsnorm"
	ctx.SetPipelineName(p.rmsnorm, "rmsnorm")
	p.named = append(p.named, p.rmsnorm)

	if p.postNormAddRMSNorm, err = ctx.CreateComputePipeline(spirv.BuildPostNormAddRMSNorm(), uint32(unsafe.Sizeof(postPC)), 32); err != nil {
		return fmt.Errorf("create post_norm_add_rmsnorm: %w", err)
	}
	p.postNormAddRMSNorm.Name = "post_norm_add_rmsnorm"
	ctx.SetPipelineName(p.postNormAddRMSNorm, "post_norm_add_rmsnorm")
	p.named = append(p.named, p.postNormAddRMSNorm)

	if p.matvecQ4K, err = ctx.CreateComputePipeline(spirv.BuildMatVecQ4K(), uint32(unsafe.Sizeof(q4PC)), 32); err != nil {
		return fmt.Errorf("create matvec_q4k: %w", err)
	}
	p.matvecQ4K.Name = "matvec_q4k"
	ctx.SetPipelineName(p.matvecQ4K, "matvec_q4k")
	p.named = append(p.named, p.matvecQ4K)

	if p.matvecQ6K, err = ctx.CreateComputePipeline(spirv.BuildMatVecQ6K(), uint32(unsafe.Sizeof(q6PC)), 32); err != nil {
		return fmt.Errorf("create matvec_q6k: %w", err)
	}
	p.matvecQ6K.Name = "matvec_q6k"
	ctx.SetPipelineName(p.matvecQ6K, "matvec_q6k")
	p.named = append(p.named, p.matvecQ6K)
	return nil
}

func initPipelinesAttnFFN(ctx *vk.Context, p *Pipelines) error {
	var qkPC spirv.QKNormRoPEKVPC
	var attnPC spirv.AttentionGQAPC
	var swiPC spirv.SwiGLUPC
	var guSwiPC spirv.GateUpSwiGLUQ4KPC
	var a1PC spirv.ArgmaxStage1PC
	var a2PC spirv.ArgmaxStage2PC

	var err error
	if p.qkNormRoPEKV, err = ctx.CreateComputePipeline(spirv.BuildQKNormRoPEKV(), uint32(unsafe.Sizeof(qkPC)), 32); err != nil {
		return fmt.Errorf("create qk_norm_rope_kv: %w", err)
	}
	p.qkNormRoPEKV.Name = "qk_norm_rope_kv"
	ctx.SetPipelineName(p.qkNormRoPEKV, "qk_norm_rope_kv")
	p.named = append(p.named, p.qkNormRoPEKV)

	if p.attentionGQA, err = ctx.CreateComputePipeline(spirv.BuildAttentionGQA(), uint32(unsafe.Sizeof(attnPC)), 32); err != nil {
		return fmt.Errorf("create attention_gqa: %w", err)
	}
	p.attentionGQA.Name = "attention_gqa"
	ctx.SetPipelineName(p.attentionGQA, "attention_gqa")
	p.named = append(p.named, p.attentionGQA)

	if p.swiglu, err = ctx.CreateComputePipeline(spirv.BuildSwiGLU(), uint32(unsafe.Sizeof(swiPC)), 32); err != nil {
		return fmt.Errorf("create swiglu: %w", err)
	}
	p.swiglu.Name = "swiglu"
	ctx.SetPipelineName(p.swiglu, "swiglu")
	p.named = append(p.named, p.swiglu)

	if p.gateUpSwiGLUQ4K, err = ctx.CreateComputePipeline(spirv.BuildGateUpSwiGLUQ4K(), uint32(unsafe.Sizeof(guSwiPC)), 32); err != nil {
		return fmt.Errorf("create gate_up_swiglu_q4k: %w", err)
	}
	p.gateUpSwiGLUQ4K.Name = "gate_up_swiglu_q4k"
	ctx.SetPipelineName(p.gateUpSwiGLUQ4K, "gate_up_swiglu_q4k")
	p.named = append(p.named, p.gateUpSwiGLUQ4K)

	if p.argmaxStage1, err = ctx.CreateComputePipeline(spirv.BuildArgmaxStage1(), uint32(unsafe.Sizeof(a1PC)), 32); err != nil {
		return fmt.Errorf("create argmax_stage1: %w", err)
	}
	p.argmaxStage1.Name = "argmax_stage1"
	ctx.SetPipelineName(p.argmaxStage1, "argmax_stage1")
	p.named = append(p.named, p.argmaxStage1)

	if p.argmaxStage2, err = ctx.CreateComputePipeline(spirv.BuildArgmaxStage2(), uint32(unsafe.Sizeof(a2PC)), 32); err != nil {
		return fmt.Errorf("create argmax_stage2: %w", err)
	}
	p.argmaxStage2.Name = "argmax_stage2"
	ctx.SetPipelineName(p.argmaxStage2, "argmax_stage2")
	p.named = append(p.named, p.argmaxStage2)
	return nil
}

func initPipelinesBatchCore(ctx *vk.Context, p *Pipelines) error {
	var embPC spirv.EmbedQ4KBatchPC
	var normPC spirv.RMSNormPC
	var postPC spirv.PostNormAddRMSNormPC
	var q4PC spirv.MatVecQ4KBatchPC
	var q6PC spirv.MatVecQ6KBatchPC

	var err error
	if p.embedQ4KBatch, err = ctx.CreateComputePipeline(spirv.BuildEmbedLookupQ4KBatch(), uint32(unsafe.Sizeof(embPC)), 32); err != nil {
		return fmt.Errorf("create embed_q4k_batch: %w", err)
	}
	p.embedQ4KBatch.Name = "embed_q4k_batch"
	ctx.SetPipelineName(p.embedQ4KBatch, "embed_q4k_batch")
	p.named = append(p.named, p.embedQ4KBatch)

	if p.rmsnormBatch, err = ctx.CreateComputePipeline(spirv.BuildRMSNormBatch(), uint32(unsafe.Sizeof(normPC)), 32); err != nil {
		return fmt.Errorf("create rmsnorm_batch: %w", err)
	}
	p.rmsnormBatch.Name = "rmsnorm_batch"
	ctx.SetPipelineName(p.rmsnormBatch, "rmsnorm_batch")
	p.named = append(p.named, p.rmsnormBatch)

	if p.postNormAddRMSNormBatch, err = ctx.CreateComputePipeline(spirv.BuildPostNormAddRMSNormBatch(), uint32(unsafe.Sizeof(postPC)), 32); err != nil {
		return fmt.Errorf("create post_norm_add_rmsnorm_batch: %w", err)
	}
	p.postNormAddRMSNormBatch.Name = "post_norm_add_rmsnorm_batch"
	ctx.SetPipelineName(p.postNormAddRMSNormBatch, "post_norm_add_rmsnorm_batch")
	p.named = append(p.named, p.postNormAddRMSNormBatch)

	if p.matvecQ4KBatch, err = ctx.CreateComputePipeline(spirv.BuildMatVecQ4KBatch(), uint32(unsafe.Sizeof(q4PC)), 32); err != nil {
		return fmt.Errorf("create matvec_q4k_batch: %w", err)
	}
	p.matvecQ4KBatch.Name = "matvec_q4k_batch"
	ctx.SetPipelineName(p.matvecQ4KBatch, "matvec_q4k_batch")
	p.named = append(p.named, p.matvecQ4KBatch)

	if p.matvecQ6KBatch, err = ctx.CreateComputePipeline(spirv.BuildMatVecQ6KBatch(), uint32(unsafe.Sizeof(q6PC)), 32); err != nil {
		return fmt.Errorf("create matvec_q6k_batch: %w", err)
	}
	p.matvecQ6KBatch.Name = "matvec_q6k_batch"
	ctx.SetPipelineName(p.matvecQ6KBatch, "matvec_q6k_batch")
	p.named = append(p.named, p.matvecQ6KBatch)
	return nil
}

func initPipelinesBatchAttnFFN(ctx *vk.Context, p *Pipelines) error {
	var qkPC spirv.QKNormRoPEKVBatchPC
	var attnPC spirv.AttentionGQABatchPC
	var swiPC spirv.SwiGLUPC
	var guSwiPC spirv.GateUpSwiGLUQ4KBatchPC
	var a1PC spirv.ArgmaxStage1PC
	var a2PC spirv.ArgmaxStage2PC

	var err error
	if p.qkNormRoPEKVBatch, err = ctx.CreateComputePipeline(spirv.BuildQKNormRoPEKVBatch(), uint32(unsafe.Sizeof(qkPC)), 32); err != nil {
		return fmt.Errorf("create qk_norm_rope_kv_batch: %w", err)
	}
	p.qkNormRoPEKVBatch.Name = "qk_norm_rope_kv_batch"
	ctx.SetPipelineName(p.qkNormRoPEKVBatch, "qk_norm_rope_kv_batch")
	p.named = append(p.named, p.qkNormRoPEKVBatch)

	if p.attentionGQABatch, err = ctx.CreateComputePipeline(spirv.BuildAttentionGQABatch(), uint32(unsafe.Sizeof(attnPC)), 32); err != nil {
		return fmt.Errorf("create attention_gqa_batch: %w", err)
	}
	p.attentionGQABatch.Name = "attention_gqa_batch"
	ctx.SetPipelineName(p.attentionGQABatch, "attention_gqa_batch")
	p.named = append(p.named, p.attentionGQABatch)

	if p.swigluBatch, err = ctx.CreateComputePipeline(spirv.BuildSwiGLUBatch(), uint32(unsafe.Sizeof(swiPC)), 32); err != nil {
		return fmt.Errorf("create swiglu_batch: %w", err)
	}
	p.swigluBatch.Name = "swiglu_batch"
	ctx.SetPipelineName(p.swigluBatch, "swiglu_batch")
	p.named = append(p.named, p.swigluBatch)

	if p.gateUpSwiGLUQ4KBatch, err = ctx.CreateComputePipeline(spirv.BuildGateUpSwiGLUQ4KBatch(), uint32(unsafe.Sizeof(guSwiPC)), 32); err != nil {
		return fmt.Errorf("create gate_up_swiglu_q4k_batch: %w", err)
	}
	p.gateUpSwiGLUQ4KBatch.Name = "gate_up_swiglu_q4k_batch"
	ctx.SetPipelineName(p.gateUpSwiGLUQ4KBatch, "gate_up_swiglu_q4k_batch")
	p.named = append(p.named, p.gateUpSwiGLUQ4KBatch)

	if p.argmaxStage1Batch, err = ctx.CreateComputePipeline(spirv.BuildArgmaxStage1Batch(), uint32(unsafe.Sizeof(a1PC)), 32); err != nil {
		return fmt.Errorf("create argmax_stage1_batch: %w", err)
	}
	p.argmaxStage1Batch.Name = "argmax_stage1_batch"
	ctx.SetPipelineName(p.argmaxStage1Batch, "argmax_stage1_batch")
	p.named = append(p.named, p.argmaxStage1Batch)

	if p.argmaxStage2Batch, err = ctx.CreateComputePipeline(spirv.BuildArgmaxStage2Batch(), uint32(unsafe.Sizeof(a2PC)), 32); err != nil {
		return fmt.Errorf("create argmax_stage2_batch: %w", err)
	}
	p.argmaxStage2Batch.Name = "argmax_stage2_batch"
	ctx.SetPipelineName(p.argmaxStage2Batch, "argmax_stage2_batch")
	p.named = append(p.named, p.argmaxStage2Batch)
	return nil
}

func initPipelinesPrefill(ctx *vk.Context, p *Pipelines) error {
	if !ctx.Info.HasCoopMatrix {
		return nil
	}
	var cmPC spirv.CoopMatMulPC
	var err error
	if p.coopMatMulQ4K, err = ctx.CreateComputePipeline(spirv.BuildCoopMatMulQ4K(), uint32(unsafe.Sizeof(cmPC)), 32); err != nil {
		return fmt.Errorf("create coop_matmul_q4k: %w", err)
	}
	p.coopMatMulQ4K.Name = "coop_matmul_q4k"
	ctx.SetPipelineName(p.coopMatMulQ4K, "coop_matmul_q4k")
	p.named = append(p.named, p.coopMatMulQ4K)

	if p.coopMatMulQ6K, err = ctx.CreateComputePipeline(spirv.BuildCoopMatMulQ6K(), uint32(unsafe.Sizeof(cmPC)), 32); err != nil {
		return fmt.Errorf("create coop_matmul_q6k: %w", err)
	}
	p.coopMatMulQ6K.Name = "coop_matmul_q6k"
	ctx.SetPipelineName(p.coopMatMulQ6K, "coop_matmul_q6k")
	p.named = append(p.named, p.coopMatMulQ6K)

	if p.coopMatMulQ4K128x128, err = ctx.CreateComputePipeline(spirv.BuildCoopMatMulQ4K128x128(), uint32(unsafe.Sizeof(cmPC)), 32); err != nil {
		return fmt.Errorf("create coop_matmul_q4k_128x128: %w", err)
	}
	p.coopMatMulQ4K128x128.Name = "coop_matmul_q4k_128x128"
	ctx.SetPipelineName(p.coopMatMulQ4K128x128, "coop_matmul_q4k_128x128")
	p.named = append(p.named, p.coopMatMulQ4K128x128)

	if p.coopMatMulQ6K128x128, err = ctx.CreateComputePipeline(spirv.BuildCoopMatMulQ6K128x128(), uint32(unsafe.Sizeof(cmPC)), 32); err != nil {
		return fmt.Errorf("create coop_matmul_q6k_128x128: %w", err)
	}
	p.coopMatMulQ6K128x128.Name = "coop_matmul_q6k_128x128"
	ctx.SetPipelineName(p.coopMatMulQ6K128x128, "coop_matmul_q6k_128x128")
	p.named = append(p.named, p.coopMatMulQ6K128x128)

	if p.coopMMVQQ4K, err = ctx.CreateComputePipeline(spirv.BuildCoopMMVQQ4K(), uint32(unsafe.Sizeof(cmPC)), 32); err != nil {
		return fmt.Errorf("create coop_mmvq_q4k: %w", err)
	}
	p.coopMMVQQ4K.Name = "coop_mmvq_q4k"
	ctx.SetPipelineName(p.coopMMVQQ4K, "coop_mmvq_q4k")
	p.named = append(p.named, p.coopMMVQQ4K)

	if p.coopMMVQQ6K, err = ctx.CreateComputePipeline(spirv.BuildCoopMMVQQ6K(), uint32(unsafe.Sizeof(cmPC)), 32); err != nil {
		return fmt.Errorf("create coop_mmvq_q6k: %w", err)
	}
	p.coopMMVQQ6K.Name = "coop_mmvq_q6k"
	ctx.SetPipelineName(p.coopMMVQQ6K, "coop_mmvq_q6k")
	p.named = append(p.named, p.coopMMVQQ6K)

	if p.coopMMVQGateUpSwiGLUQ4K, err = ctx.CreateComputePipeline(spirv.BuildCoopMMVQGateUpSwiGLUQ4K(), uint32(unsafe.Sizeof(cmPC)), 32); err != nil {
		return fmt.Errorf("create coop_mmvq_gate_up_swiglu_q4k: %w", err)
	}
	p.coopMMVQGateUpSwiGLUQ4K.Name = "coop_mmvq_gate_up_swiglu_q4k"
	ctx.SetPipelineName(p.coopMMVQGateUpSwiGLUQ4K, "coop_mmvq_gate_up_swiglu_q4k")
	p.named = append(p.named, p.coopMMVQGateUpSwiGLUQ4K)

	var faPC spirv.FlashAttnPrefillPC
	if p.flashAttnPrefill, err = ctx.CreateComputePipeline(spirv.BuildFlashAttnPrefill(), uint32(unsafe.Sizeof(faPC)), 32); err != nil {
		return fmt.Errorf("create flash_attn_prefill: %w", err)
	}
	p.flashAttnPrefill.Name = "flash_attn_prefill"
	ctx.SetPipelineName(p.flashAttnPrefill, "flash_attn_prefill")
	p.named = append(p.named, p.flashAttnPrefill)
	return nil
}

func initPipelinesRepack(ctx *vk.Context, p *Pipelines) error {
	var rpPC spirv.RepackSoAPC
	var err error
	if p.repackQ4KSoA, err = ctx.CreateComputePipeline(spirv.BuildRepackQ4KSoA(), uint32(unsafe.Sizeof(rpPC)), 32); err != nil {
		return fmt.Errorf("create repack_q4k_soa: %w", err)
	}
	p.repackQ4KSoA.Name = "repack_q4k_soa"
	ctx.SetPipelineName(p.repackQ4KSoA, "repack_q4k_soa")
	p.named = append(p.named, p.repackQ4KSoA)

	if p.repackQ6KSoA, err = ctx.CreateComputePipeline(spirv.BuildRepackQ6KSoA(), uint32(unsafe.Sizeof(rpPC)), 32); err != nil {
		return fmt.Errorf("create repack_q6k_soa: %w", err)
	}
	p.repackQ6KSoA.Name = "repack_q6k_soa"
	ctx.SetPipelineName(p.repackQ6KSoA, "repack_q6k_soa")
	p.named = append(p.named, p.repackQ6KSoA)
	return nil
}

// Close destroys all compiled compute pipelines.
func (p *Pipelines) Close() {
	if p == nil || p.ctx == nil {
		return
	}
	for _, pipe := range p.named {
		p.ctx.DestroyComputePipeline(pipe)
	}
	p.named = nil
	p.copyF32 = nil
	p.embedQ4K = nil
	p.rmsnorm = nil
	p.postNormAddRMSNorm = nil
	p.matvecQ4K = nil
	p.matvecQ6K = nil
	p.qkNormRoPEKV = nil
	p.attentionGQA = nil
	p.swiglu = nil
	p.gateUpSwiGLUQ4K = nil
	p.argmaxStage1 = nil
	p.argmaxStage2 = nil
	p.embedQ4KBatch = nil
	p.rmsnormBatch = nil
	p.postNormAddRMSNormBatch = nil
	p.matvecQ4KBatch = nil
	p.matvecQ6KBatch = nil
	p.qkNormRoPEKVBatch = nil
	p.attentionGQABatch = nil
	p.swigluBatch = nil
	p.gateUpSwiGLUQ4KBatch = nil
	p.argmaxStage1Batch = nil
	p.argmaxStage2Batch = nil
	p.coopMatMulQ4K = nil
	p.coopMatMulQ6K = nil
	p.coopMatMulQ4K128x128 = nil
	p.coopMatMulQ6K128x128 = nil
	p.coopMMVQQ4K = nil
	p.coopMMVQQ6K = nil
	p.coopMMVQGateUpSwiGLUQ4K = nil
	p.flashAttnPrefill = nil
	p.repackQ4KSoA = nil
	p.repackQ6KSoA = nil
}

// DispatchCopyF32 records an FP32 copy dispatch via Buffer Device Address.
func (p *Pipelines) DispatchCopyF32(cb *vk.CommandBuffer, srcAddr, dstAddr uint64, n uint32) {
	pc := spirv.CopyF32PC{AddrSrc: srcAddr, AddrDst: dstAddr, N: n}
	gx := (n + 255) / 256
	if gx == 0 {
		return
	}
	p.ctx.CmdBindDispatch(cb, p.copyF32, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{gx, 1, 1})
}
