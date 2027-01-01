package spirv

// spirvParityGolden stores SHA-256 digests of all production SPIR-V kernels.
// Regenerate only for intentional kernel changes with:
//
//	SOKUYAKU_UPDATE_SPIRV_GOLDEN=1 go test -run ^TestKernelSPIRVBinaryParity$ ./internal/spirv
var spirvParityGolden = map[string]string{
	"argmax_stage1":               "7a62120780d06e2aa837e280d2943ead72e6b29253ad2b6de2e7d5ae1b2666db",
	"argmax_stage1_batch":         "4b004feb28e2ac34771d58bd1764bec8850f3380ba0553387540971f56b084eb",
	"argmax_stage2":               "de001d8453e6349c113cf05d042eab4144dc1657260409268aae037199689660",
	"argmax_stage2_batch":         "135fd1f08abdb1f79129744f5583de3beb52261e6e576b2003c50e90d8cd1af4",
	"attention_gqa":               "5263f69e843b084b69bc1cb4ce07f03d2be2caaeebebf85fb1580cafd7ce9893",
	"attention_gqa_batch":         "5c975f7e1b5104bbdb87c09baa6d2f360b9b66f8fd08a1425cb581bb8b43185b",
	"coop_matmul_q4k":             "fca4dc02c5137ed16577c004cca616324ab96e2418a26a7251330ea85fd14059",
	"coop_matmul_q6k":             "0f89b3f582806d3d6226280a2bf673aec80f3522c7aa0f5d639002db8e8d64f1",
	"copy_f32":                    "5ee9e139fda885717acbee279522a1784c98d9d1fd48e30e705c0a925a502705",
	"embed_q4k":                   "271dc5e5c71b88c627d0a5feead06edb14517258690afd59e2f824e8d97bad64",
	"embed_q4k_batch":             "2edba4b142dae8df3b1540c5e51c646cb460d54a93396e1229ba8c56fafee9d9",
	"matvec_q4k":                  "f042f72b082d94aee199eb5e70d76c4b7c7e6319a4b0c4c22e59148bf7abf50d",
	"matvec_q4k_batch":            "b37e12efacc82f508c827a3aef4d3d7753c21be77a9a7c328a50353320041af7",
	"matvec_q6k":                  "f8e91e7cc934097ed0e2580050e0a0bd122978c114689bd9132aab2b4735b222",
	"matvec_q6k_batch":            "edd70d1b8f49714e7a84c7188c449f69a4df52c701d5d46fc341f28585a77ff3",
	"post_norm_add_rmsnorm":       "3a2577e19884c0136f2058e56f62226086bc345bbf994ba85cd1c8315a8cffc7",
	"post_norm_add_rmsnorm_batch": "3ea56640f87fbebca5643cd3dac9a0147ffd77de84899029d312cb12d61a8dd5",
	"qk_norm_rope_kv":             "7008ae854031e993b72696c5e0e709f721e2c0600da248ba0de746b51175422e",
	"qk_norm_rope_kv_batch":       "e7485dbd95c61ae6179da4c3554210304e05bf47e83644e3c9ce3f438d2229e4",
	"rmsnorm":                     "a9290a4c97c132aa7429c23c4363bcfe0d9f9e1f9c604808b15ca32f2143bc6c",
	"rmsnorm_batch":               "390d9083b2ea91fb3bb37682d0efac895ed6c68441ca8d074f2f50231eabea69",
	"swiglu":                      "30109ef76a3cb63c22b1e2b32a337e111bd307a43a374e38b79ff4f7064c7928",
	"swiglu_batch":                "a24f23d4a2a66da3c66746713736536acf7701f1e9bd625f9bc265aaa8403611",
}
