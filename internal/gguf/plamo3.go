package gguf

import "fmt"

// PLaMo3Config holds architecture and tokenizer hyperparameters extracted from a GGUF file.
type PLaMo3Config struct {
	Architecture    string
	Name            string
	BlockCount      int
	ContextLength   int
	EmbeddingLength int
	FFNLength       int
	HeadCount       int
	HeadCountKV     int
	KeyLength       int
	ValueLength     int
	VocabSize       int
	SlidingWindow   int
	SWPattern       int
	RMSNormEps      float64
	RopeFreqBase    float64
	RopeFreqBaseSWA float64
	RopeScaleType   string
	RopeScaleFactor float64
	RopeOrigCtxLen  int
	RopeYaRNBetaF   float64
	RopeYaRNBetaS   float64
	RopeYaRNTrunc   bool
	TokenizerModel  string
	BOSTokenID      int32
	EOSTokenID      int32
	PadTokenID      int32
	UnkTokenID      int32
	EOTTokenID      int32
	EOMTokenID      int32
	AddBOS          bool
	BreakSpaces     int
	BreakRepeated   int
}

// IsFullAttention reports whether layer idx uses global full attention instead of SWA.
func (c PLaMo3Config) IsFullAttention(layerIdx int) bool {
	if c.SWPattern <= 0 || c.SlidingWindow <= 0 {
		return true
	}
	return (layerIdx+1)%c.SWPattern == 0
}

func requireUint(gf *File, key string) (uint64, error) {
	v, ok := gf.Uint64(key)
	if !ok {
		return 0, fmt.Errorf("missing required GGUF key %q", key)
	}
	return v, nil
}

func requireFloat(gf *File, key string) (float64, error) {
	v, ok := gf.Float64(key)
	if !ok {
		return 0, fmt.Errorf("missing required GGUF key %q", key)
	}
	return v, nil
}

func populatePLaMo3Dims(gf *File, cfg *PLaMo3Config) error {
	keys := []struct {
		key string
		dst *int
	}{
		{"plamo3.block_count", &cfg.BlockCount},
		{"plamo3.context_length", &cfg.ContextLength},
		{"plamo3.embedding_length", &cfg.EmbeddingLength},
		{"plamo3.feed_forward_length", &cfg.FFNLength},
		{"plamo3.attention.head_count", &cfg.HeadCount},
		{"plamo3.attention.head_count_kv", &cfg.HeadCountKV},
		{"plamo3.attention.key_length", &cfg.KeyLength},
		{"plamo3.attention.value_length", &cfg.ValueLength},
		{"plamo3.vocab_size", &cfg.VocabSize},
	}
	for _, it := range keys {
		v, err := requireUint(gf, it.key)
		if err != nil {
			return err
		}
		*it.dst = int(v)
	}
	if v, ok := gf.Uint64("plamo3.attention.sliding_window"); ok {
		cfg.SlidingWindow = int(v)
	}
	if v, ok := gf.Uint64("plamo3.attention.sliding_window_pattern"); ok {
		cfg.SWPattern = int(v)
	}
	return nil
}

func populatePLaMo3RoPE(gf *File, cfg *PLaMo3Config) error {
	var err error
	if cfg.RMSNormEps, err = requireFloat(gf, "plamo3.attention.layer_norm_rms_epsilon"); err != nil {
		return err
	}
	if cfg.RopeFreqBase, err = requireFloat(gf, "plamo3.rope.freq_base"); err != nil {
		return err
	}
	if v, ok := gf.Float64("plamo3.rope.freq_base_swa"); ok {
		cfg.RopeFreqBaseSWA = v
	}
	if v, ok := gf.String("plamo3.rope.scaling.type"); ok {
		cfg.RopeScaleType = v
	}
	if v, ok := gf.Float64("plamo3.rope.scaling.factor"); ok {
		cfg.RopeScaleFactor = v
	}
	if v, ok := gf.Uint64("plamo3.rope.scaling.original_context_length"); ok {
		cfg.RopeOrigCtxLen = int(v)
	}
	if v, ok := gf.Float64("plamo3.rope.scaling.yarn_beta_fast"); ok {
		cfg.RopeYaRNBetaF = v
	}
	if v, ok := gf.Float64("plamo3.rope.scaling.yarn_beta_slow"); ok {
		cfg.RopeYaRNBetaS = v
	}
	if v, ok := gf.Bool("plamo3.rope.scaling.yarn_truncate"); ok {
		cfg.RopeYaRNTrunc = v
	}
	return nil
}

func populatePLaMo3Tokenizer(gf *File, cfg *PLaMo3Config) {
	if v, ok := gf.String("tokenizer.ggml.model"); ok {
		cfg.TokenizerModel = v
	}
	idKeys := []struct {
		key string
		dst *int32
	}{
		{"tokenizer.ggml.bos_token_id", &cfg.BOSTokenID},
		{"tokenizer.ggml.eos_token_id", &cfg.EOSTokenID},
		{"tokenizer.ggml.padding_token_id", &cfg.PadTokenID},
		{"tokenizer.ggml.unknown_token_id", &cfg.UnkTokenID},
		{"tokenizer.ggml.eot_token_id", &cfg.EOTTokenID},
		{"tokenizer.ggml.eom_token_id", &cfg.EOMTokenID},
	}
	for _, it := range idKeys {
		if v, ok := gf.Uint64(it.key); ok {
			*it.dst = int32(v)
		}
	}
	if v, ok := gf.Bool("tokenizer.ggml.add_bos_token"); ok {
		cfg.AddBOS = v
	}
	if v, ok := gf.Uint64("tokenizer.ggml.break_around_consecutive_spaces_threshold"); ok {
		cfg.BreakSpaces = int(v)
	}
	if v, ok := gf.Uint64("tokenizer.ggml.break_around_repeated_chars_threshold"); ok {
		cfg.BreakRepeated = int(v)
	}
}

// ExtractPLaMo3Config validates and extracts PLaMo-3 hyperparameters from gf.
func ExtractPLaMo3Config(gf *File) (PLaMo3Config, error) {
	arch, ok := gf.String("general.architecture")
	if !ok || arch != "plamo3" {
		return PLaMo3Config{}, fmt.Errorf("unsupported architecture %q (want \"plamo3\")", arch)
	}
	cfg := PLaMo3Config{Architecture: arch}
	if name, ok := gf.String("general.name"); ok {
		cfg.Name = name
	}
	if err := populatePLaMo3Dims(gf, &cfg); err != nil {
		return PLaMo3Config{}, err
	}
	if err := populatePLaMo3RoPE(gf, &cfg); err != nil {
		return PLaMo3Config{}, err
	}
	populatePLaMo3Tokenizer(gf, &cfg)
	return cfg, nil
}
