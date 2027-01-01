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
	"attention_gqa":               "e2a57c040cfafc2960ef38559edbc98be29a4dad588494e8a8c96dc546945dc8",
	"attention_gqa_batch":         "9a5728242e13645245bbc0c30bd18ba7e8eaa41c1418eda038391b11432d4218",
	"coop_matmul_q4k":             "8028fbddc21202ef5293e76dfe1fa5c235bd21c184ef2aa017ecc25b8b9ad07e",
	"coop_matmul_q6k":             "a212bc55ada5f42b22958dcc45b7c08fee24dd28df10eaebfc557c8ab51bd21b",
	"copy_f32":                    "5ee9e139fda885717acbee279522a1784c98d9d1fd48e30e705c0a925a502705",
	"embed_q4k":                   "271dc5e5c71b88c627d0a5feead06edb14517258690afd59e2f824e8d97bad64",
	"embed_q4k_batch":             "2edba4b142dae8df3b1540c5e51c646cb460d54a93396e1229ba8c56fafee9d9",
	"gate_up_swiglu_q4k":          "38c12cb5615fcf39c30193da81cc82ae00157f6c99ff0e480a456774a7a52a2a",
	"matvec_q4k":                  "305f524207fef0ad829a5a2d2d6f00175dabc19016fc50670dc210b8f1f24a84",
	"matvec_q4k_batch":            "b37e12efacc82f508c827a3aef4d3d7753c21be77a9a7c328a50353320041af7",
	"matvec_q6k":                  "6cd63cfaaf0f6b93054bbfb3409017f52c6b01680c05c319794c62873a79b76b",
	"matvec_q6k_batch":            "edd70d1b8f49714e7a84c7188c449f69a4df52c701d5d46fc341f28585a77ff3",
	"post_norm_add_rmsnorm":       "3a2577e19884c0136f2058e56f62226086bc345bbf994ba85cd1c8315a8cffc7",
	"post_norm_add_rmsnorm_batch": "3ea56640f87fbebca5643cd3dac9a0147ffd77de84899029d312cb12d61a8dd5",
	"qk_norm_rope_kv":             "b6345ac3c23da71d7211642effe5fea31e733d3a0c968043108a0e5402b6c1c1",
	"qk_norm_rope_kv_batch":       "5c9d2df5dbde94d872ebb9eb4df482571784fd6f3a147d279ba18c09bf3e69f0",
	"rmsnorm":                     "a9290a4c97c132aa7429c23c4363bcfe0d9f9e1f9c604808b15ca32f2143bc6c",
	"rmsnorm_batch":               "390d9083b2ea91fb3bb37682d0efac895ed6c68441ca8d074f2f50231eabea69",
	"swiglu":                      "30109ef76a3cb63c22b1e2b32a337e111bd307a43a374e38b79ff4f7064c7928",
	"swiglu_batch":                "a24f23d4a2a66da3c66746713736536acf7701f1e9bd625f9bc265aaa8403611",
}
