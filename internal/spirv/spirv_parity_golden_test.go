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
	"attention_gqa":               "719eb5f120d1e438dc9f39222728c95f3a933aabd3eadda95ea7de95dd97f92f",
	"attention_gqa_batch":         "471711d8f2bb4ceb1d43b6e23a83094abb3644fc0eefbdc518eafe4c02777bab",
	"coop_matmul_q4k":             "742e7cd717c999a23b16f04de00f5539ba3c6348c4154fadaab612c0991afc13",
	"coop_matmul_q6k":             "09568d39e136dd722bfddcad50c3a17716d1a2d9dd41120adbce14a1f9a9c72c",
	"coop_mmvq_q4k":               "e8b4873d0662e909967a9d6f70ef8b7e65f30076ba445a904997621750dffd06",
	"coop_mmvq_q6k":               "59b0beb6251c470cdde6369b1c4bb2403e690e8ffb023d92904ddc915d41c4c4",
	"copy_f32":                    "5ee9e139fda885717acbee279522a1784c98d9d1fd48e30e705c0a925a502705",
	"embed_q4k":                   "3785406946c2a405f1ffec3c2ce5e950463342c9f9f8ec96412f7b480080e950",
	"embed_q4k_batch":             "2edba4b142dae8df3b1540c5e51c646cb460d54a93396e1229ba8c56fafee9d9",
	"gate_up_swiglu_q4k":          "28d71bcabbbf8ce32a57847732c333e03af22972724a9b60c11c0ef213aa4dd0",
	"gate_up_swiglu_q4k_batch":    "7babab838f05ef79f80a0d49ffe4645477c3692fa77dd2956bf16af8d8cda367",
	"matvec_q4k":                  "ada9619b1c26622021b757205b29256af06eea965f5ccc1c51e6f933e3afa9cc",
	"matvec_q4k_batch":            "60dad74958cd698a8882ae3606341410db39997f73d70d42a25075c075bd2bfc",
	"matvec_q6k":                  "30619bc3c4e38d6a08f97f1c0e4180fb18bf2796db43bd9779060b56694fc7ac",
	"matvec_q6k_batch":            "9da2e6ed3127d2f54db01de88fc07da6e8fc04226b55e7d22048dd1d2fae67f9",
	"post_norm_add_rmsnorm":       "4779e36d5ba06fc84c97b6df1f2004215b72ea80c4d241542bde320a429dc762",
	"post_norm_add_rmsnorm_batch": "d4ef5b800e8977c1e77b9ddb0a722c2cba4ea42a6ec6f2384042d2ab5ab5134a",
	"qk_norm_rope_kv":             "c5e14193358ddc0d1a8e7f16d24817ebeb0bd7a80abb4150dce9f3846f16688c",
	"qk_norm_rope_kv_batch":       "5c9d2df5dbde94d872ebb9eb4df482571784fd6f3a147d279ba18c09bf3e69f0",
	"repack_q4k_soa":              "62d0b0bf742f4345d815efa1047dad05b16f8a2a35090e275be5319db57f9cfe",
	"repack_q6k_soa":              "56566c128d89a4a5b3df5c761f7ab42d55b477e8c1098b2a7142ef51dd4b2a1b",
	"rmsnorm":                     "a403a2c783dd9c4b2933f7fa03465f2489795d2b48aa48f2a678a53b4598a61a",
	"rmsnorm_batch":               "2c494254e16a21b1e4711e3dc41b63189a6a76046c8b7483852b8e9137ca466e",
	"swiglu":                      "30109ef76a3cb63c22b1e2b32a337e111bd307a43a374e38b79ff4f7064c7928",
	"swiglu_batch":                "a24f23d4a2a66da3c66746713736536acf7701f1e9bd625f9bc265aaa8403611",
}
