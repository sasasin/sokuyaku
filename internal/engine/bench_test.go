package engine

import (
	"context"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/sasasin/sokuyaku/internal/modelpath"
	"github.com/sasasin/sokuyaku/internal/profile"
)

type benchEntry struct {
	ID       string
	TokenIDs []int32
}

func makeRepeatedPrompt(base []int32, length int) []int32 {
	out := make([]int32, length)
	for i := range length {
		out[i] = base[i%len(base)]
	}
	return out
}

func runBenchPrefill(t *testing.T, eng *Engine, base []int32, length int) float64 {
	t.Helper()
	if !eng.HasCoopMat() {
		return 0
	}
	prompt := makeRepeatedPrompt(base, length)
	// Warmup once to ensure shaders/caches are settled for this length.
	if _, err := eng.ForwardPrefill(prompt, 0, 0, false, true); err != nil {
		t.Fatalf("prefill warmup(%d): %v", length, err)
	}
	t0 := time.Now()
	if _, err := eng.ForwardPrefill(prompt, 0, 0, false, true); err != nil {
		t.Fatalf("prefill bench(%d): %v", length, err)
	}
	ms := float64(time.Since(t0).Microseconds()) / 1000.0
	if ms <= 0 {
		return 0
	}
	return float64(length) * 1000.0 / ms
}

func runBenchBatch(t *testing.T, eng *Engine, entries []benchEntry, maxToks int) (wallMS, aggDecodeTPS, avgTTFT, maxTTFT float64) {
	t.Helper()
	sched := NewBatchScheduler(eng)
	defer sched.Close()

	results := make([]*GenerateResult, len(entries))
	errs := make([]error, len(entries))
	var wg sync.WaitGroup
	t0 := time.Now()
	for i, tc := range entries {
		wg.Add(1)
		go func(idx int, prompt []int32) {
			defer wg.Done()
			results[idx], errs[idx] = sched.Generate(context.Background(), GenerateRequest{
				PromptIDs: prompt,
				MaxTokens: maxToks,
			})
		}(i, tc.TokenIDs)
	}
	wg.Wait()
	wallMS = float64(time.Since(t0).Microseconds()) / 1000.0

	var totalGen int
	var sumTTFT float64
	for i, res := range results {
		if errs[i] != nil {
			t.Fatalf("B=%d [%s]: %v", len(entries), entries[i].ID, errs[i])
		}
		totalGen += len(res.Tokens)
		sumTTFT += res.TTFTMS
		if res.TTFTMS > maxTTFT {
			maxTTFT = res.TTFTMS
		}
	}
	avgTTFT = sumTTFT / float64(len(results))
	if wallMS > 0 {
		aggDecodeTPS = float64(totalGen) * 1000.0 / wallMS
	}
	return wallMS, aggDecodeTPS, avgTTFT, maxTTFT
}

func runModelBench(t *testing.T, size string, b8MaxToks int) {
	t.Helper()
	if testing.Short() {
		t.Skip("skipping GPU bench in -short mode")
	}
	modelPath, err := modelpath.Resolve(modelpath.Options{Size: size})
	if err != nil {
		t.Skipf("%s model not cached: %v", size, err)
	}
	eng, err := LoadModel(Options{ModelPath: modelPath, MaxContext: 4096, MaxBatch: MaxBatchLimit})
	if err != nil {
		t.Fatalf("LoadModel(%s): %v", size, err)
	}
	defer eng.Close()

	lp := eng.LoadProfile()
	loadMS := lp.TotalMS
	if loadMS <= 0 {
		loadMS = lp.ModelOpenMS + lp.TokenizerBuildMS + lp.PipelineBuildMS + lp.WeightUploadMS
	}

	g := loadGolden08B(t)
	longCase := g.Entries[4] // en_ja_long (146 prompt toks, ~144 gen toks)

	if _, err = eng.Generate(context.Background(), GenerateRequest{PromptIDs: longCase.TokenIDs, MaxTokens: 8}); err != nil {
		t.Fatalf("warmup(%s): %v", size, err)
	}
	if gp := eng.GPUProfiler(); gp != nil {
		gp.Reset()
	}

	var sp profile.SessionProfile
	res, err := eng.Generate(context.Background(), GenerateRequest{
		PromptIDs: longCase.TokenIDs,
		MaxTokens: 160,
		Profile:   &sp,
	})
	if err != nil {
		t.Fatalf("bench generate(%s): %v", size, err)
	}
	prefillTPS := float64(len(longCase.TokenIDs)) * 1000.0 / res.PrefillMS
	decodeTPS := float64(len(res.Tokens)) * 1000.0 / res.DecodeMS
	if gp := eng.GPUProfiler(); gp != nil {
		gp.SetWallMS(res.PrefillMS + res.DecodeMS)
		t.Logf("\n%s", gp.FormatSummary(size+" B=1 en_ja_long", 16))
		if stats, err := eng.Pipelines().CollectStaticStats(); err == nil {
			t.Logf("\n=== RADV Static Pipeline Stats (%s) ===\n%s", size, FormatPipelineStatsTable(stats))
		} else {
			t.Logf("CollectStaticStats unavailable: %v", err)
		}
	}

	prefill512TPS := runBenchPrefill(t, eng, longCase.TokenIDs, 512)
	prefill2048TPS := runBenchPrefill(t, eng, longCase.TokenIDs, 2048)
	prefill4096TPS := runBenchPrefill(t, eng, longCase.TokenIDs, 4096)

	b8Entries := make([]benchEntry, 8)
	b8Uniform := make([]benchEntry, 8)
	b16Entries := make([]benchEntry, 16)
	b16Uniform := make([]benchEntry, 16)
	for i := range 8 {
		b8Entries[i] = benchEntry{ID: g.Entries[i].ID, TokenIDs: g.Entries[i].TokenIDs}
		b8Uniform[i] = benchEntry{ID: longCase.ID, TokenIDs: longCase.TokenIDs}
	}
	for i := range 16 {
		b16Entries[i] = benchEntry{ID: g.Entries[i%8].ID, TokenIDs: g.Entries[i%8].TokenIDs}
		b16Uniform[i] = benchEntry{ID: longCase.ID, TokenIDs: longCase.TokenIDs}
	}
	b8Wall, b8AggTPS, b8AvgTTFT, b8MaxTTFT := runBenchBatch(t, eng, b8Entries, b8MaxToks)
	if gp := eng.GPUProfiler(); gp != nil {
		gp.Reset()
	}
	uniToks := min(64, b8MaxToks)
	if eng.GPUProfiler() != nil {
		uniToks = min(16, uniToks)
	}
	b8UniWall, b8UniTPS, _, _ := runBenchBatch(t, eng, b8Uniform, uniToks)
	if gp := eng.GPUProfiler(); gp != nil {
		gp.SetWallMS(b8UniWall)
		t.Logf("\n%s", gp.FormatSummary(size+" B=8 uniform", 16))
	}
	b16Wall, b16AggTPS, b16AvgTTFT, _ := runBenchBatch(t, eng, b16Entries, b8MaxToks)
	if gp := eng.GPUProfiler(); gp != nil {
		gp.Reset()
	}
	b16UniWall, b16UniTPS, _, _ := runBenchBatch(t, eng, b16Uniform, uniToks)
	if gp := eng.GPUProfiler(); gp != nil {
		gp.SetWallMS(b16UniWall)
		t.Logf("\n%s", gp.FormatSummary(size+" B=16 uniform", 16))
	}

	tag := "[BENCH_" + strings.ToUpper(size) + "]"
	if size == "0.8b" {
		tag = "[BENCH_RESULT]"
	}
	t.Logf("%s load_ms=%.2f prefill_tps=%.2f prefill_512_tps=%.2f prefill_2048_tps=%.2f prefill_4096_tps=%.2f decode_tps_b1=%.2f ttft_ms=%.2f b8_wall_ms=%.2f b8_agg_decode_tps=%.2f b8_uniform_decode_tps=%.2f b8_avg_ttft_ms=%.2f b8_max_ttft_ms=%.2f b16_wall_ms=%.2f b16_agg_decode_tps=%.2f b16_uniform_decode_tps=%.2f b16_avg_ttft_ms=%.2f",
		tag, loadMS, prefillTPS, prefill512TPS, prefill2048TPS, prefill4096TPS, decodeTPS, res.TTFTMS,
		b8Wall, b8AggTPS, b8UniTPS, b8AvgTTFT, b8MaxTTFT,
		b16Wall, b16AggTPS, b16UniTPS, b16AvgTTFT)
	t.Logf("load breakdown (%s): open=%.1fms tok=%.1fms pipe=%.1fms upload=%.1fms | gen=%d toks finish=%s",
		size, lp.ModelOpenMS, lp.TokenizerBuildMS, lp.PipelineBuildMS, lp.WeightUploadMS, len(res.Tokens), res.FinishReason)
}

func TestBench08B(t *testing.T) { runModelBench(t, "0.8b", 160) }
func TestBench2B(t *testing.T)  { runModelBench(t, "2b", 64) }
func TestBench8B(t *testing.T)  { runModelBench(t, "8b", 64) }
