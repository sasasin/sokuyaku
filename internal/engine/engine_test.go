package engine

import (
	"context"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/sasasin/sokuyaku/internal/benchdata"
	"github.com/sasasin/sokuyaku/internal/gguf"
	"github.com/sasasin/sokuyaku/internal/modelpath"
	"github.com/sasasin/sokuyaku/internal/oracle"
	"github.com/sasasin/sokuyaku/internal/pfml3"
)

func cosineSim(a, b []float32) float64 {
	var dot, na, nb float64
	for i := range a {
		av, bv := float64(a[i]), float64(b[i])
		dot += av * bv
		na += av * av
		nb += bv * bv
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return dot / (math.Sqrt(na) * math.Sqrt(nb))
}

func argmaxIdx(v []float32) int32 {
	best := 0
	bv := v[0]
	for i := 1; i < len(v); i++ {
		if v[i] > bv {
			bv = v[i]
			best = i
		}
	}
	return int32(best)
}

func loadGolden08B(t *testing.T) benchdata.GoldenFile {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join("..", "benchdata", "golden_0.8b.json"))
	if err != nil {
		t.Fatalf("read golden_0.8b.json: %v", err)
	}
	var g benchdata.GoldenFile
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatalf("unmarshal golden_0.8b.json: %v", err)
	}
	return g
}

func TestReal08BMatchesCPUOracle(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU vs CPU oracle test in -short mode")
	}
	modelPath, err := modelpath.Resolve(modelpath.Options{Size: "0.8b"})
	if err != nil {
		t.Skipf("0.8b model not cached: %v", err)
	}
	eng, err := LoadModel(Options{ModelPath: modelPath, MaxContext: 2048})
	if err != nil {
		t.Fatalf("LoadModel: %v", err)
	}
	defer eng.Close()

	// Exercise CopyF32OnGPU pipeline.
	if err := eng.CopyF32OnGPU(eng.scratch.h, eng.scratch.normed, uint32(eng.Config.EmbeddingLength)); err != nil {
		t.Fatalf("CopyF32OnGPU: %v", err)
	}

	gf, err := gguf.Open(modelPath, gguf.OpenOptions{Mmap: true})
	if err != nil {
		t.Fatalf("gguf.Open: %v", err)
	}
	defer func() { _ = gf.Close() }()
	om, err := oracle.LoadModel(gf, 2048)
	if err != nil {
		t.Fatalf("oracle.LoadModel: %v", err)
	}
	sess := om.NewSession()

	g := loadGolden08B(t)
	toks := g.Entries[1].TokenIDs // en_ja_short
	var cpuLogits []float32
	var gpuTop int32
	for pos, tok := range toks {
		cpuLogits, err = sess.ForwardToken(tok, pos)
		if err != nil {
			t.Fatalf("oracle pos %d: %v", pos, err)
		}
		gpuTop, err = eng.ForwardStep(tok, pos, pos == len(toks)-1)
		if err != nil {
			t.Fatalf("gpu pos %d: %v", pos, err)
		}
	}
	gpuLogits := eng.LastLogits()
	cos := cosineSim(cpuLogits, gpuLogits)
	cpuTop := argmaxIdx(cpuLogits)
	gpuHostTop := argmaxIdx(gpuLogits)
	t.Logf("[ORACLE_CHECK] model=0.8b cos=%.8f cpu_top=%d gpu_top=%d gpu_argmax=%d", cos, cpuTop, gpuHostTop, gpuTop)
	if cos < 0.9999 {
		t.Fatalf("cosine similarity %.8f < 0.9999", cos)
	}
	if cpuTop != gpuTop || gpuHostTop != gpuTop {
		t.Fatalf("top1 mismatch: cpu=%d gpu_host=%d gpu_argmax=%d", cpuTop, gpuHostTop, gpuTop)
	}
}

func runePrefixMatchRatio(a, b string) float64 {
	ra, rb := []rune(a), []rune(b)
	n := max(len(ra), len(rb))
	if n == 0 {
		return 1.0
	}
	m := min(len(ra), len(rb))
	same := 0
	for i := range m {
		if ra[i] != rb[i] {
			break
		}
		same++
	}
	return float64(same) / float64(n)
}

func TestReal08BGoldenGreedy(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU golden greedy test in -short mode")
	}
	modelPath, err := modelpath.Resolve(modelpath.Options{Size: "0.8b"})
	if err != nil {
		t.Skipf("0.8b model not cached: %v", err)
	}
	eng, err := LoadModel(Options{ModelPath: modelPath, MaxContext: 2048})
	if err != nil {
		t.Fatalf("LoadModel: %v", err)
	}
	defer eng.Close()

	g := loadGolden08B(t)
	for _, e := range g.Entries {
		res, err := eng.Generate(context.Background(), GenerateRequest{
			PromptIDs: e.TokenIDs,
			MaxTokens: max(e.GenToks+16, 64),
		})
		if err != nil {
			t.Fatalf("%s Generate: %v", e.ID, err)
		}
		got := pfml3.CleanOutput(eng.Tokenizer.Decode(res.Tokens, true))
		t.Logf("[%s] finish=%s toks=%d got=%q", e.ID, res.FinishReason, len(res.Tokens), got)
		if res.FinishReason != "stop" {
			t.Errorf("%s finish_reason=%q, want stop", e.ID, res.FinishReason)
		}
		if e.ID == "en_ja_long" {
			// llama.cpp CPU uses Q8_K activation quantization whereas this engine uses FP32
			// (cos=1.00000000 vs pure FP32 CPU oracle), so a late near-tie token may differ slightly.
			ratio := runePrefixMatchRatio(got, e.OutputText)
			if ratio < 0.90 {
				t.Errorf("%s prefix match ratio %.3f < 0.90:\n  got =%q\n  want=%q", e.ID, ratio, got, e.OutputText)
			}
			t.Logf("[%s] prefix match ratio vs llama.cpp Q8_K CPU: %.3f", e.ID, ratio)
			continue
		}
		if got != e.OutputText {
			t.Errorf("%s mismatch:\n  got =%q\n  want=%q", e.ID, got, e.OutputText)
		}
	}
}

func TestSWABoundaryWrap(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping SWA wrap test in -short mode")
	}
	modelPath, err := modelpath.Resolve(modelpath.Options{Size: "0.8b"})
	if err != nil {
		t.Skipf("0.8b model not cached: %v", err)
	}
	eng, err := LoadModel(Options{ModelPath: modelPath, MaxContext: 2100})
	if err != nil {
		t.Fatalf("LoadModel: %v", err)
	}
	defer eng.Close()

	tok := eng.Tokenizer.BOSID()
	for pos := range 2060 {
		next, err := eng.ForwardStep(tok, pos, pos == 2059)
		if err != nil {
			t.Fatalf("pos %d: %v", pos, err)
		}
		tok = next
	}
	logits := eng.LastLogits()
	for i, v := range logits {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("non-finite logit at %d after SWA wrap: %v", i, v)
		}
	}
	t.Logf("SWA wrap check passed at pos=2059 (next tok=%d)", tok)
}

func TestLoadTokenizerReuseAndEffectiveCtxKV08B(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU effectiveCtx test in -short mode")
	}
	modelPath, err := modelpath.Resolve(modelpath.Options{Size: "0.8b"})
	if err != nil {
		t.Skipf("0.8b model not cached: %v", err)
	}
	tok, tokMS, err := LoadTokenizer(modelPath)
	if err != nil {
		t.Fatalf("LoadTokenizer: %v", err)
	}
	t.Logf("[PRELOAD_TOK] model=0.8b tok_ms=%.2f", tokMS)

	g := loadGolden08B(t)
	prompt := g.Entries[1].TokenIDs

	fullEng, err := LoadModel(Options{ModelPath: modelPath, MaxContext: 16384})
	if err != nil {
		t.Fatalf("LoadModel(full): %v", err)
	}
	fullKV := fullEng.LoadProfile().KVBytes
	fullRes, err := fullEng.Generate(context.Background(), GenerateRequest{PromptIDs: prompt, MaxTokens: 64})
	fullEng.Close()
	if err != nil {
		t.Fatalf("full Generate: %v", err)
	}

	effCtx := 2560
	smallEng, err := LoadModel(Options{ModelPath: modelPath, MaxContext: effCtx, Tokenizer: tok})
	if err != nil {
		t.Fatalf("LoadModel(small): %v", err)
	}
	defer smallEng.Close()
	prof := smallEng.LoadProfile()
	if prof.EffectiveCtx != effCtx {
		t.Fatalf("EffectiveCtx=%d, want %d", prof.EffectiveCtx, effCtx)
	}
	ratio := float64(prof.KVBytes) / float64(fullKV)
	t.Logf("[AUTO_CTX_KV] model=0.8b full_kv=%d small_kv=%d ratio=%.3f saved=%.1f%%", fullKV, prof.KVBytes, ratio, (1-ratio)*100)
	if ratio >= 0.65 {
		t.Fatalf("expected significant KV VRAM savings at ctx=%d vs 16384: full=%d small=%d (ratio=%.3f)", effCtx, fullKV, prof.KVBytes, ratio)
	}
	smallRes, err := smallEng.Generate(context.Background(), GenerateRequest{PromptIDs: prompt, MaxTokens: 64})
	if err != nil {
		t.Fatalf("small Generate: %v", err)
	}
	fullTxt := pfml3.CleanOutput(tok.Decode(fullRes.Tokens, true))
	smallTxt := pfml3.CleanOutput(tok.Decode(smallRes.Tokens, true))
	if smallTxt != fullTxt {
		t.Fatalf("output mismatch:\nfull =%q\nsmall=%q", fullTxt, smallTxt)
	}
}

func TestFlashAttnPrefillParity(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping FlashAttention prefill parity test in -short mode")
	}
	modelPath, err := modelpath.Resolve(modelpath.Options{Size: "0.8b"})
	if err != nil {
		t.Skipf("0.8b model not cached: %v", err)
	}
	eng, err := LoadModel(Options{ModelPath: modelPath, MaxContext: 4096})
	if err != nil {
		t.Fatalf("LoadModel: %v", err)
	}
	defer eng.Close()
	if !eng.HasCoopMat() {
		t.Skip("cooperative matrix unavailable")
	}

	g := loadGolden08B(t)
	base := g.Entries[4].TokenIDs
	for _, length := range []int{146, 512, 2048, 4096} {
		prompt := makeRepeatedPrompt(base, length)
		wantTop, err := eng.ForwardPrefill(prompt, 0, 0, true, true)
		if err != nil {
			t.Fatalf("ForwardPrefill(%d): %v", length, err)
		}
		gotLogits := append([]float32(nil), eng.LastLogits()...)

		var refTop int32
		for pos, tok := range prompt {
			refTop, err = eng.ForwardStep(tok, pos, pos == len(prompt)-1)
			if err != nil {
				t.Fatalf("ForwardStep(%d, pos=%d): %v", length, pos, err)
			}
		}
		refLogits := eng.LastLogits()
		cos := cosineSim(refLogits, gotLogits)
		t.Logf("[FLASH_ATTN_PARITY] len=%d cos=%.8f prefill_top=%d step_top=%d", length, cos, wantTop, refTop)
		if cos < 0.9999 {
			t.Fatalf("len=%d cosine similarity %.8f < 0.9999", length, cos)
		}
		if wantTop != refTop {
			t.Fatalf("len=%d argmax mismatch: prefill=%d step=%d", length, wantTop, refTop)
		}
	}
}
