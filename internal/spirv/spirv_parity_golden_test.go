package spirv

// spirvParityGolden stores SHA-256 digests of all production SPIR-V kernels.
// Regenerate only for intentional kernel changes with:
//
//	SOKUYAKU_UPDATE_SPIRV_GOLDEN=1 go test -run ^TestKernelSPIRVBinaryParity$ ./internal/spirv
var spirvParityGolden = map[string]string{
	"argmax_stage1":   "7a62120780d06e2aa837e280d2943ead72e6b29253ad2b6de2e7d5ae1b2666db",
	"argmax_stage2":   "de001d8453e6349c113cf05d042eab4144dc1657260409268aae037199689660",
	"attention_gqa":   "6d2b0639251ce4db560f5c0072736dbe165555b6d6724b08c803e818efd8b2c4",
	"copy_f32":        "5ee9e139fda885717acbee279522a1784c98d9d1fd48e30e705c0a925a502705",
	"embed_q4k":       "271dc5e5c71b88c627d0a5feead06edb14517258690afd59e2f824e8d97bad64",
	"matvec_q4k":      "a770af573461277c3f06a255770f5db58c1af0fae5c5530b5b7246875153ada9",
	"matvec_q6k":      "49a43083ce780f6f628000014a99c307b51c2cd7e5c3ba3d430ff617936215bf",
	"post_norm_add":   "a7b9f7024ee955e91acc93a5fc02be991aa894d596cb9d6279e70e0acaefd7fa",
	"qk_norm_rope_kv": "7008ae854031e993b72696c5e0e709f721e2c0600da248ba0de746b51175422e",
	"rmsnorm":         "a9290a4c97c132aa7429c23c4363bcfe0d9f9e1f9c604808b15ca32f2143bc6c",
	"swiglu":          "30109ef76a3cb63c22b1e2b32a337e111bd307a43a374e38b79ff4f7064c7928",
}
