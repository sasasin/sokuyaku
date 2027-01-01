package spirv

// spirvParityGolden stores SHA-256 digests of all production SPIR-V kernels.
// Regenerate only for intentional kernel changes with:
//
//	SOKUYAKU_UPDATE_SPIRV_GOLDEN=1 go test -run ^TestKernelSPIRVBinaryParity$ ./internal/spirv
var spirvParityGolden = map[string]string{
	"argmax_stage1":               "6bedb0f66d4a391c384b0423f37226b52893813be83ad096371e21c541727640",
	"argmax_stage1_batch":         "a407659e9716190cfa6dda090798c62fe9b2489267c042366e8e7b86ba09c06f",
	"argmax_stage2":               "8bc61fea1530518fc22e2a323b0017582e2d0997b96adc0e1db439fab0728280",
	"argmax_stage2_batch":         "2af6bcb0ef390ce78b5035c9ae1ce7e8d11e33b985a91650ba0109138ac87e57",
	"attention_gqa":               "77cae9b4b9d7805ab1d21a9b8483fb63e44a6de41d7a3193d0dbbe3510431728",
	"attention_gqa_batch":         "e9fb90e782ce33fd149dc7b696c7ab2c0742d28fd16e58c044c8dc2ed05aa6a2",
	"coop_matmul_q4k":             "98189207b82cc6eb379b838e91cadb0c82281a25754287d22bbce450445747fc",
	"coop_matmul_q4k_128x128":     "38b570d9de665d6755b2b8ed416d5f0c0373c11653493efd8c0e68f469fab766",
	"coop_matmul_q6k":             "5d22816696e38a0762cb9571c50add636dcac577540303b18c3484021d9927a9",
	"coop_matmul_q6k_128x128":     "03fd7cb8eba3b73e690bb0f11c9a470db2e3181fed681f0ee2d8021c7b8d54e6",
	"coop_mmvq_q4k":               "da89c2129d0958c33a932f73fe25ae6656457713ad3860ebf8a601f33f80d3e3",
	"coop_mmvq_q6k":               "1c70da460261272b4cdba284ad4747990f1582c26c55c3724a26080701c56469",
	"copy_f32":                    "e006aea033f3c3484e26b0f42fcb964715073baf6101c2d37e4f39d3740f9ee2",
	"embed_q4k":                   "36c9ab27361b3f36da90f50064a17e8c70ded683b6202171db9d481e5ea4d574",
	"embed_q4k_batch":             "547182ab1254edb49736833f9be2e56e088dc5b0701a5dcbd0bd60d0f2762d15",
	"flash_attn_prefill":          "c2265805f6905a61fe2bdaa3cf37b1583fc70dbf2ab0c9e5342a07693533c761",
	"gate_up_swiglu_q4k":          "f2cbfab8dbb7536660c2fea783aa44e7e19fd4cbf1fce8f90827c6efb48f8bbe",
	"gate_up_swiglu_q4k_batch":    "a2f548f1cc633656e33aa5f210971966dd0ac8eac9125fa4475841e496969122",
	"matvec_q4k":                  "827fa7198a6a897315c2c9b20023722ecce8485e00050ab5b0c0fdc79254f589",
	"matvec_q4k_batch":            "e93bc254216fc00f079add3668e01d4eb6f76fdd7f462d071d2318cf5d21680b",
	"matvec_q6k":                  "7623ae5f5502b7c697b2e7727dda9a4385f93cd60c5dd5576b640b84acd58253",
	"matvec_q6k_batch":            "d0b88bdd4c283f87c92a6ec0006b1a93f87e0914d7b342034b8015355609b4ad",
	"post_norm_add_rmsnorm":       "8e0b15fdfbfcda211ec89ef7f752a0b4654727b792985c24cc491c453acd8a41",
	"post_norm_add_rmsnorm_batch": "49f415d28300cbb4e1648a6196892531ccdb6fdf20fd7c771eea222e4c797894",
	"qk_norm_rope_kv":             "bcb04e99bc7263f373c4ce8cb1d0a2f2380aad8abc41870072b74222e3375dd0",
	"qk_norm_rope_kv_batch":       "6645f1bca8829a10285213a20c969c8ddbe4130a185480a24687d62b1dee6e24",
	"repack_q4k_soa":              "4e0783098161dc2890636cc01526c3cf9a4d32712a77af54ddf3736cc811f2dd",
	"repack_q6k_soa":              "dccb06faebe8ba93d666559e8fc347e25f598f9f074498e4c1951b545c111a69",
	"rmsnorm":                     "18dc804c37512570e44de8bfe35477b06138f784fa1cf07539924e04678a14e6",
	"rmsnorm_batch":               "85efa5ffdff766d4747cae7812bbbc3340c6c3a3249e2d8d484f2c46f8e3ce43",
	"swiglu":                      "b89554217dc004778122672dbd01b48126f9a0c419fd1f9bddbaeebc20569105",
	"swiglu_batch":                "4c11360d691f6edfbe5b84eb35495951fc7d7a0b5e41d7f5cc3f78a102014d02",
}
