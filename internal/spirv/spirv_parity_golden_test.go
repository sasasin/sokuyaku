package spirv

// spirvParityGolden stores SHA-256 digests of all production SPIR-V kernels.
// Regenerate only for intentional kernel changes with:
//
//	SOKUYAKU_UPDATE_SPIRV_GOLDEN=1 go test -run ^TestKernelSPIRVBinaryParity$ ./internal/spirv
var spirvParityGolden = map[string]string{
	"argmax_stage1":                "6bedb0f66d4a391c384b0423f37226b52893813be83ad096371e21c541727640",
	"argmax_stage1_batch":          "a407659e9716190cfa6dda090798c62fe9b2489267c042366e8e7b86ba09c06f",
	"argmax_stage2":                "8bc61fea1530518fc22e2a323b0017582e2d0997b96adc0e1db439fab0728280",
	"argmax_stage2_batch":          "2af6bcb0ef390ce78b5035c9ae1ce7e8d11e33b985a91650ba0109138ac87e57",
	"attention_gqa":                "77cae9b4b9d7805ab1d21a9b8483fb63e44a6de41d7a3193d0dbbe3510431728",
	"attention_gqa_batch":          "c63bad2989c0cb96573c4ef6b9b05190d6b928d33dd6fa15a6e9be3fb2dedbae",
	"coop_matmul_q4k":              "af4d9b65803339136b9d85eae66bd29329e5388bd21a9c24bd00967e979225df",
	"coop_matmul_q4k_128x128":      "eaf5cf140e3864ead710cef75c9602bff09808421d1ac52f4a2c7f7ec63838ea",
	"coop_matmul_q6k":              "a23456252d9792c2eaff092a84403ef7e8c090c78f1a8fda31af9dcb9c263403",
	"coop_matmul_q6k_128x128":      "aa5930fc9dcc510ff06a42089c3c73f5e659f933217273dda2db9fbdc112e590",
	"coop_mmvq_gate_up_swiglu_q4k": "19df1f73affee10363b6b00d21dd92d90ff995ff158d42d625a986808fffb5dc",
	"coop_mmvq_q4k":                "f9c3cc5e04c3271345e035b0be7bbf7c8f5f8a44c4106d0011a7b095d8655ac9",
	"coop_mmvq_q6k":                "f25506c62f338285f7d257784a5675eb55facfdba11e62533ee79a95f6d09972",
	"copy_f32":                     "e006aea033f3c3484e26b0f42fcb964715073baf6101c2d37e4f39d3740f9ee2",
	"embed_q4k":                    "36c9ab27361b3f36da90f50064a17e8c70ded683b6202171db9d481e5ea4d574",
	"embed_q4k_batch":              "547182ab1254edb49736833f9be2e56e088dc5b0701a5dcbd0bd60d0f2762d15",
	"flash_attn_prefill":           "8816b346266a453e62aea29cf168a81559945d096031bf0b2f4cc2db77666829",
	"gate_up_swiglu_q4k":           "f2cbfab8dbb7536660c2fea783aa44e7e19fd4cbf1fce8f90827c6efb48f8bbe",
	"gate_up_swiglu_q4k_batch":     "0123e18eb7ca322576130f331e1d502aca527c9a0a7baad985e0e4534990fe27",
	"matvec_q4k":                   "827fa7198a6a897315c2c9b20023722ecce8485e00050ab5b0c0fdc79254f589",
	"matvec_q4k_batch":             "9cab87df25a98c3958efe42bc64e5cf68d6c8c52d08e937b0ffed6a2c7d706ba",
	"matvec_q6k":                   "7623ae5f5502b7c697b2e7727dda9a4385f93cd60c5dd5576b640b84acd58253",
	"matvec_q6k_batch":             "5748c2e15ea262b4c10c567804f3587ccf233f6577c6c2d9bc69a316e518891a",
	"post_norm_add_rmsnorm":        "8e0b15fdfbfcda211ec89ef7f752a0b4654727b792985c24cc491c453acd8a41",
	"post_norm_add_rmsnorm_batch":  "49f415d28300cbb4e1648a6196892531ccdb6fdf20fd7c771eea222e4c797894",
	"qk_norm_rope_kv":              "bcb04e99bc7263f373c4ce8cb1d0a2f2380aad8abc41870072b74222e3375dd0",
	"qk_norm_rope_kv_batch":        "6645f1bca8829a10285213a20c969c8ddbe4130a185480a24687d62b1dee6e24",
	"repack_q4k_soa":               "4e0783098161dc2890636cc01526c3cf9a4d32712a77af54ddf3736cc811f2dd",
	"repack_q6k_soa":               "dccb06faebe8ba93d666559e8fc347e25f598f9f074498e4c1951b545c111a69",
	"rmsnorm":                      "18dc804c37512570e44de8bfe35477b06138f784fa1cf07539924e04678a14e6",
	"rmsnorm_batch":                "85efa5ffdff766d4747cae7812bbbc3340c6c3a3249e2d8d484f2c46f8e3ce43",
	"swiglu":                       "b89554217dc004778122672dbd01b48126f9a0c419fd1f9bddbaeebc20569105",
	"swiglu_batch":                 "14ef822de33d5625caa2e9cc3f3200c644ffc8d283d12281ae63cb0987a4fa3d",
}
