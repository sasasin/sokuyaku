package engine

import (
	"context"
	"math"
	"os"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/sasasin/sokuyaku/internal/modelpath"
	"github.com/sasasin/sokuyaku/internal/pfml3"
)

func verifyModelPrefillParity(t *testing.T, eng *Engine, size string, base []int32) {
	t.Helper()
	if !eng.HasCoopMat() {
		return
	}
	prompt512 := makeRepeatedPrompt(base, 512)
	wantTop, err := eng.ForwardPrefill(prompt512, 0, 0, true, true)
	if err != nil {
		t.Fatalf("%s ForwardPrefill(512): %v", size, err)
	}
	gotLogits := append([]float32(nil), eng.LastLogits()...)

	var refTop int32
	for pos, tok := range prompt512 {
		refTop, err = eng.ForwardStep(tok, pos, pos == len(prompt512)-1)
		if err != nil {
			t.Fatalf("%s ForwardStep(512, pos=%d): %v", size, pos, err)
		}
	}
	cos := cosineSim(eng.LastLogits(), gotLogits)
	t.Logf("[PREFILL_PARITY] model=%s len=512 cos=%.8f prefill_top=%d step_top=%d", size, cos, wantTop, refTop)
	if cos < 0.9995 {
		t.Fatalf("%s prefill(512) cosine similarity %.8f < 0.9995", size, cos)
	}
	if wantTop != refTop {
		t.Fatalf("%s prefill(512) argmax mismatch: prefill=%d step=%d", size, wantTop, refTop)
	}

	prompt4096 := makeRepeatedPrompt(base, 4096)
	t0 := time.Now()
	top4096, err := eng.ForwardPrefill(prompt4096, 0, 0, true, true)
	if err != nil {
		t.Fatalf("%s ForwardPrefill(4096): %v", size, err)
	}
	ms := float64(time.Since(t0).Microseconds()) / 1000.0
	for i, v := range eng.LastLogits() {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("%s ForwardPrefill(4096) non-finite logit at %d: %v", size, i, v)
		}
	}
	tps := 0.0
	if ms > 0 {
		tps = 4096.0 * 1000.0 / ms
	}
	t.Logf("[PREFILL_4096] model=%s top=%d ms=%.2f prefill_4096_tps=%.2f", size, top4096, ms, tps)
}

func runModelFullGate(t *testing.T, size string) {
	t.Helper()
	if testing.Short() {
		t.Skip("skipping multi-model GPU test in -short mode")
	}
	if os.Getenv("SOKUYAKU_FULL_GATE") != "1" {
		t.Skip("skipping 2b/8b full gate (run via: go run ./tools/verify gate --full)")
	}
	modelPath, err := modelpath.Resolve(modelpath.Options{Size: size})
	if err != nil {
		t.Skipf("%s model not cached: %v", size, err)
	}
	eng, err := LoadModel(Options{ModelPath: modelPath, MaxContext: 4096, MaxBatch: MaxBatchLimit, EnablePrefixCache: true})
	if err != nil {
		t.Fatalf("LoadModel(%s): %v", size, err)
	}
	defer eng.Close()

	lp := eng.LoadProfile()
	loadMS := lp.ModelOpenMS + lp.TokenizerBuildMS + lp.PipelineBuildMS + lp.WeightUploadMS

	g := loadGolden08B(t)
	longCase := g.Entries[4] // en_ja_long
	// Warmup
	_, err = eng.Generate(context.Background(), GenerateRequest{PromptIDs: g.Entries[0].TokenIDs, MaxTokens: 8})
	if err != nil {
		t.Fatalf("warmup(%s): %v", size, err)
	}

	verifyModelPrefillParity(t, eng, size, longCase.TokenIDs)
	// B=1 quality & perf on en_ja_long
	resLong, err := eng.Generate(context.Background(), GenerateRequest{PromptIDs: longCase.TokenIDs, MaxTokens: 160})
	if err != nil {
		t.Fatalf("B=1 long(%s): %v", size, err)
	}
	outText := pfml3.CleanOutput(eng.Tokenizer.Decode(resLong.Tokens, true))
	if strings.TrimSpace(outText) == "" || strings.Contains(outText, "<|plamo:") {
		t.Fatalf("%s en_ja_long invalid output: %q", size, outText)
	}
	prefillTPS := float64(len(longCase.TokenIDs)) * 1000.0 / resLong.PrefillMS
	decodeTPS := float64(len(resLong.Tokens)) * 1000.0 / resLong.DecodeMS

	// B=1 vs B=8 parity across 8 prompts (capped at 32 tokens for crisp runtime on 8B)
	cases := g.Entries[:8]
	want := make([][]int32, len(cases))
	for i, tc := range cases {
		res, err := eng.Generate(context.Background(), GenerateRequest{PromptIDs: tc.TokenIDs, MaxTokens: 32})
		if err != nil {
			t.Fatalf("B=1 [%s](%s): %v", tc.ID, size, err)
		}
		want[i] = res.Tokens
	}
	sched := NewBatchScheduler(eng)
	defer sched.Close()
	got := make([][]int32, len(cases))
	errs := make([]error, len(cases))
	var wg sync.WaitGroup
	t0 := time.Now()
	for i, tc := range cases {
		wg.Add(1)
		go func(idx int, prompt []int32) {
			defer wg.Done()
			res, err := sched.Generate(context.Background(), GenerateRequest{PromptIDs: prompt, MaxTokens: 32})
			if err != nil {
				errs[idx] = err
				return
			}
			got[idx] = res.Tokens
		}(i, tc.TokenIDs)
	}
	wg.Wait()
	wallMS := float64(time.Since(t0).Microseconds()) / 1000.0

	var totalGen int
	for i, tc := range cases {
		if errs[i] != nil {
			t.Fatalf("B=8 [%s](%s): %v", tc.ID, size, errs[i])
		}
		if !slices.Equal(got[i], want[i]) {
			t.Fatalf("B=8 [%s](%s) mismatch vs B=1:\n  got =%v\n  want=%v", tc.ID, size, got[i], want[i])
		}
		totalGen += len(got[i])
	}
	aggTPS := float64(totalGen) * 1000.0 / wallMS
	t.Logf("[BENCH_%s] load_ms=%.2f (open=%.1f tok=%.1f pipe=%.1f up=%.1f) prefill_tps=%.2f decode_tps_b1=%.2f ttft_ms=%.2f b8_wall_ms=%.2f b8_agg_decode_tps=%.2f gen_long=%d",
		strings.ToUpper(size), loadMS, lp.ModelOpenMS, lp.TokenizerBuildMS, lp.PipelineBuildMS, lp.WeightUploadMS,
		prefillTPS, decodeTPS, resLong.TTFTMS, wallMS, aggTPS, len(resLong.Tokens))
}

func TestFullGate2B(t *testing.T) { runModelFullGate(t, "2b") }
func TestFullGate8B(t *testing.T) { runModelFullGate(t, "8b") }
