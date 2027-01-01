package benchdata

// Case defines one reproducible translation benchmark and golden-reference prompt.
type Case struct {
	ID         string `json:"id"`
	Category   string `json:"category"`
	SourceLang string `json:"source_lang,omitempty"`
	TargetLang string `json:"target_lang"`
	Form       string `json:"form,omitempty"`
	SourceText string `json:"source_text"`
	MaxTokens  int    `json:"max_tokens"`
}

// GoldenEntry records reference tokenization and greedy llama-server output for one Case.
type GoldenEntry struct {
	ID         string  `json:"id"`
	Prompt     string  `json:"prompt"`
	TokenIDs   []int32 `json:"token_ids"`
	OutputText string  `json:"output_text"`
	PromptToks int     `json:"prompt_tokens"`
	GenToks    int     `json:"gen_tokens"`
}

// GoldenFile stores the reproducible reference set for a specific model quantization.
type GoldenFile struct {
	Model          string        `json:"model"`
	Quant          string        `json:"quant"`
	Generator      string        `json:"generator"`
	StopTokens     []string      `json:"stop_tokens"`
	TokenizerCases []TokenCase   `json:"tokenizer_cases"`
	Entries        []GoldenEntry `json:"entries"`
}

// TokenCase exercises PLaMo-3 tokenizer edge cases (spaces, repeats, special tags, multilingual).
type TokenCase struct {
	ID       string  `json:"id"`
	Text     string  `json:"text"`
	TokenIDs []int32 `json:"token_ids"`
}

// BuildPFML3Prompt renders the raw PFML3 prompt without leading BOS token.
func BuildPFML3Prompt(c Case) string {
	p := "<|plamo:tag|>dataset<|plamo:msg|>translation<|plamo:tag|>input"
	if c.SourceLang != "" {
		p += "<|plamo:key|>lang<|plamo:val|>" + c.SourceLang
	}
	p += "<|plamo:msg|>" + c.SourceText
	p += "<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>" + c.TargetLang
	if c.Form != "" {
		p += "<|plamo:key|>form<|plamo:val|>" + c.Form
	}
	p += "<|plamo:msg|>"
	return p
}

// Corpus returns the fixed translation benchmark and golden-verification cases.
func Corpus() []Case {
	return []Case{
		{
			ID:         "en_ja_probe",
			Category:   "probe",
			SourceLang: "en",
			TargetLang: "ja",
			Form:       "polite",
			SourceText: "Hi.",
			MaxTokens:  32,
		},
		{
			ID:         "en_ja_short",
			Category:   "short",
			SourceLang: "en",
			TargetLang: "ja",
			Form:       "plain",
			SourceText: "The sensor did not respond within the timeout window.",
			MaxTokens:  128,
		},
		{
			ID:         "en_ja_tech_code",
			Category:   "tech",
			SourceLang: "en",
			TargetLang: "ja",
			Form:       "plain",
			SourceText: "Run `go test -short -count=1 ./...` before opening a pull request. If `Overflow=true` appears in the profiler output, discard the benchmark run.",
			MaxTokens:  256,
		},
		{
			ID:         "en_ja_medium",
			Category:   "medium",
			SourceLang: "en",
			TargetLang: "ja",
			Form:       "polite",
			SourceText: "Sliding window attention bounds the key-value cache size for most transformer layers while keeping periodic global attention layers to preserve long-range context. Because the memory footprint scales linearly with the active batch size rather than the full history, a single desktop GPU can serve multiple concurrent translation requests with low latency.",
			MaxTokens:  384,
		},
		{
			ID:         "en_ja_long",
			Category:   "long",
			SourceLang: "en",
			TargetLang: "ja",
			Form:       "plain",
			SourceText: "Software performance engineering starts with reliable measurement rather than intuition. First, establish a reproducible baseline under fixed hardware conditions, keeping power caps and background load constant. Second, instrument both GPU dispatch execution and host-side processing such as tokenization, request scheduling, and HTTP streaming. When a bottleneck is identified, design a minimal change aimed directly at the dominant stage and re-run the exact same workload to confirm the improvement. Equally important, verify numerical fidelity and output quality after every optimization so that faster execution never silently degrades correctness. Finally, remove dead kernels, unused buffers, and obsolete experimental flags at the end of each cycle to keep the codebase lean and maintainable.",
			MaxTokens:  512,
		},
		{
			ID:         "ja_en_short",
			Category:   "ja_en",
			SourceLang: "ja",
			TargetLang: "en",
			SourceText: "会議は来週の月曜日の午後に変更されました。",
			MaxTokens:  128,
		},
		{
			ID:         "auto_fr_ja",
			Category:   "auto_detect",
			TargetLang: "ja",
			Form:       "polite",
			SourceText: "La traduction locale protège la confidentialité des documents sensibles.",
			MaxTokens:  128,
		},
		{
			ID:         "auto_zh_ja",
			Category:   "auto_detect",
			TargetLang: "ja",
			Form:       "plain",
			SourceText: "本系统无需依赖外部云服务，即可在本地高速完成多语言翻译。",
			MaxTokens:  128,
		},
	}
}

// TokenizerEdgeInputs returns strings covering PLaMo-3 tokenizer edge cases.
func TokenizerEdgeInputs() []struct {
	ID   string
	Text string
} {
	return []struct {
		ID   string
		Text string
	}{
		{"ascii_basic", "Hello, world! 12345"},
		{"ja_mixed", "日本語とEnglishの混在テキストです。"},
		{"spaces_run", "a b  c   d    e"},
		{"repeat_chars", "aaaaa bbbb ---- ==== \n\n\n\n"},
		{"special_tags", "<|plamo:tag|>dataset<|plamo:msg|>translation<|plamo:tag|>input<|plamo:msg|>Hi.<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>ja<|plamo:msg|>"},
		{"unicode_emoji", "café naïve 東京 🚀 𠮟る"},
		{"boundary_char", "left\uee00right"},
	}
}
