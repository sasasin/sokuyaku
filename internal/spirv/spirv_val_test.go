package spirv

import (
	"encoding/binary"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
)

type prodKernelCase struct {
	name   string
	build  func() []uint32
	sample any
}

func allProdKernelCases() []prodKernelCase {
	return []prodKernelCase{
		{"copy_f32", BuildCopyF32, CopyF32PC{}},
		{"embed_q4k", BuildEmbedLookupQ4K, EmbedQ4KPC{}},
		{"rmsnorm", BuildRMSNorm, RMSNormPC{}},
		{"post_norm_add_rmsnorm", BuildPostNormAddRMSNorm, PostNormAddRMSNormPC{}},
		{"matvec_q4k", BuildMatVecQ4K, MatVecQ4KPC{}},
		{"matvec_q6k", BuildMatVecQ6K, MatVecQ6KPC{}},
		{"qk_norm_rope_kv", BuildQKNormRoPEKV, QKNormRoPEKVPC{}},
		{"attention_gqa", BuildAttentionGQA, AttentionGQAPC{}},
		{"swiglu", BuildSwiGLU, SwiGLUPC{}},
		{"gate_up_swiglu_q4k", BuildGateUpSwiGLUQ4K, GateUpSwiGLUQ4KPC{}},
		{"argmax_stage1", BuildArgmaxStage1, ArgmaxStage1PC{}},
		{"argmax_stage2", BuildArgmaxStage2, ArgmaxStage2PC{}},
		{"embed_q4k_batch", BuildEmbedLookupQ4KBatch, EmbedQ4KBatchPC{}},
		{"rmsnorm_batch", BuildRMSNormBatch, RMSNormPC{}},
		{"post_norm_add_rmsnorm_batch", BuildPostNormAddRMSNormBatch, PostNormAddRMSNormPC{}},
		{"matvec_q4k_batch", BuildMatVecQ4KBatch, MatVecQ4KBatchPC{}},
		{"matvec_q6k_batch", BuildMatVecQ6KBatch, MatVecQ6KBatchPC{}},
		{"qk_norm_rope_kv_batch", BuildQKNormRoPEKVBatch, QKNormRoPEKVBatchPC{}},
		{"attention_gqa_batch", BuildAttentionGQABatch, AttentionGQABatchPC{}},
		{"swiglu_batch", BuildSwiGLUBatch, SwiGLUPC{}},
		{"gate_up_swiglu_q4k_batch", BuildGateUpSwiGLUQ4KBatch, GateUpSwiGLUQ4KBatchPC{}},
		{"argmax_stage1_batch", BuildArgmaxStage1Batch, ArgmaxStage1PC{}},
		{"argmax_stage2_batch", BuildArgmaxStage2Batch, ArgmaxStage2PC{}},
		{"coop_matmul_q4k", BuildCoopMatMulQ4K, CoopMatMulPC{}},
		{"coop_matmul_q6k", BuildCoopMatMulQ6K, CoopMatMulPC{}},
		{"coop_matmul_q4k_128x128", BuildCoopMatMulQ4K128x128, CoopMatMulPC{}},
		{"coop_matmul_q6k_128x128", BuildCoopMatMulQ6K128x128, CoopMatMulPC{}},
		{"coop_mmvq_q4k", BuildCoopMMVQQ4K, CoopMatMulPC{}},
		{"coop_mmvq_q6k", BuildCoopMMVQQ6K, CoopMatMulPC{}},
		{"coop_mmvq_gate_up_swiglu_q4k", BuildCoopMMVQGateUpSwiGLUQ4K, CoopMatMulPC{}},
		{"flash_attn_prefill", BuildFlashAttnPrefill, FlashAttnPrefillPC{}},
		{"repack_q4k_soa", BuildRepackQ4KSoA, RepackSoAPC{}},
		{"repack_q6k_soa", BuildRepackQ6KSoA, RepackSoAPC{}},
	}
}

func TestAllKernelsPassSpirvVal(t *testing.T) {
	spirvVal, err := exec.LookPath("spirv-val")
	if err != nil {
		t.Skip("spirv-val not installed")
	}

	tmpDir := t.TempDir()
	for _, tc := range allProdKernelCases() {
		t.Run(tc.name, func(t *testing.T) {
			words := tc.build()
			buf := make([]byte, len(words)*4)
			for i, w := range words {
				binary.LittleEndian.PutUint32(buf[i*4:i*4+4], w)
			}
			spvPath := filepath.Join(tmpDir, tc.name+".spv")
			if err := os.WriteFile(spvPath, buf, 0o600); err != nil {
				t.Fatalf("write %s: %v", spvPath, err)
			}
			cmd := exec.CommandContext(t.Context(), spirvVal,
				"--relax-block-layout",
				"--workgroup-scalar-block-layout",
				"--target-env", "vulkan1.4",
				spvPath,
			)
			if out, err := cmd.CombinedOutput(); err != nil {
				t.Fatalf("spirv-val failed for %s: %v\n%s", tc.name, err, string(out))
			}
		})
	}
}
