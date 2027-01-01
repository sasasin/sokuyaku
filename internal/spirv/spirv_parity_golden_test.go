package spirv

// spirvParityGolden stores SHA-256 digests of all production SPIR-V kernels.
// Regenerate only for intentional kernel changes with:
//
//	SOKUYAKU_UPDATE_SPIRV_GOLDEN=1 go test -run ^TestKernelSPIRVBinaryParity$ ./internal/spirv
var spirvParityGolden = map[string]string{
	"argmax_stage1":         "7a62120780d06e2aa837e280d2943ead72e6b29253ad2b6de2e7d5ae1b2666db",
	"argmax_stage1_batch":   "4b004feb28e2ac34771d58bd1764bec8850f3380ba0553387540971f56b084eb",
	"argmax_stage2":         "de001d8453e6349c113cf05d042eab4144dc1657260409268aae037199689660",
	"argmax_stage2_batch":   "135fd1f08abdb1f79129744f5583de3beb52261e6e576b2003c50e90d8cd1af4",
	"attention_gqa":         "6d2b0639251ce4db560f5c0072736dbe165555b6d6724b08c803e818efd8b2c4",
	"attention_gqa_batch":   "aa1a1a3a1ee38eb796a67a95187e41fee43991e1bcaf2065757d4a82fec4cd19",
	"copy_f32":              "5ee9e139fda885717acbee279522a1784c98d9d1fd48e30e705c0a925a502705",
	"embed_q4k":             "271dc5e5c71b88c627d0a5feead06edb14517258690afd59e2f824e8d97bad64",
	"embed_q4k_batch":       "2edba4b142dae8df3b1540c5e51c646cb460d54a93396e1229ba8c56fafee9d9",
	"matvec_q4k":            "a770af573461277c3f06a255770f5db58c1af0fae5c5530b5b7246875153ada9",
	"matvec_q4k_batch":      "176c67158d235de1093102557189d4f649ad501e1c4eb6f347e9bf45116f0146",
	"matvec_q6k":            "49a43083ce780f6f628000014a99c307b51c2cd7e5c3ba3d430ff617936215bf",
	"matvec_q6k_batch":      "d9f98b08b79af2dbc9cf68ee0172238633d3b070e894d41307b74a9142069155",
	"post_norm_add":         "a7b9f7024ee955e91acc93a5fc02be991aa894d596cb9d6279e70e0acaefd7fa",
	"post_norm_add_batch":   "8151615ffef0f17a71b84ba9d736d984ea85c7e89bfe6673f589b3cc03196d07",
	"qk_norm_rope_kv":       "7008ae854031e993b72696c5e0e709f721e2c0600da248ba0de746b51175422e",
	"qk_norm_rope_kv_batch": "e7485dbd95c61ae6179da4c3554210304e05bf47e83644e3c9ce3f438d2229e4",
	"rmsnorm":               "a9290a4c97c132aa7429c23c4363bcfe0d9f9e1f9c604808b15ca32f2143bc6c",
	"rmsnorm_batch":         "390d9083b2ea91fb3bb37682d0efac895ed6c68441ca8d074f2f50231eabea69",
	"swiglu":                "30109ef76a3cb63c22b1e2b32a337e111bd307a43a374e38b79ff4f7064c7928",
	"swiglu_batch":          "a24f23d4a2a66da3c66746713736536acf7701f1e9bd625f9bc265aaa8403611",
}
