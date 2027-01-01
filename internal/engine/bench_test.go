package engine

import (
	"context"
	"sync"
	"testing"
	"time"

	"github.com/sasasin/sokuyaku/internal/modelpath"
	"github.com/sasasin/sokuyaku/internal/profile"
)

func runBenchB8(t *testing.T, eng *Engine, entries []struct {
	ID       string
	TokenIDs []int32
}) (wallMS, aggDecodeTPS, avgTTFT, maxTTFT float64) {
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
				MaxTokens: 160,
			})
		}(i, tc.TokenIDs)
	}
	wg.Wait()
	wallMS = float64(time.Since(t0).Microseconds()) / 1000.0

	var totalGen int
	var sumTTFT float64
	for i, res := range results {
		if errs[i] != nil {
			t.Fatalf("B=8 [%s]: %v", entries[i].ID, errs[i])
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

func TestBench08B(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU bench in -short mode")
	}
	modelPath, err := modelpath.Resolve(modelpath.Options{Size: "0.8b"})
	if err != nil {
		t.Skipf("0.8b model not cached: %v", err)
	}
	eng, err := LoadModel(Options{ModelPath: modelPath, MaxContext: 4096, MaxBatch: MaxBatchLimit})
	if err != nil {
		t.Fatalf("LoadModel: %v", err)
	}
	defer eng.Close()

	lp := eng.LoadProfile()
	loadMS := lp.ModelOpenMS + lp.TokenizerBuildMS + lp.PipelineBuildMS + lp.WeightUploadMS

	g := loadGolden08B(t)
	longCase := g.Entries[4] // en_ja_long (146 prompt toks, ~145 gen toks)

	// Warmup
	_, err = eng.Generate(context.Background(), GenerateRequest{PromptIDs: g.Entries[0].TokenIDs, MaxTokens: 8})
	if err != nil {
		t.Fatalf("warmup: %v", err)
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
		t.Fatalf("bench generate: %v", err)
	}
	prefillTPS := float64(len(longCase.TokenIDs)) * 1000.0 / res.PrefillMS
	decodeTPS := float64(len(res.Tokens)) * 1000.0 / res.DecodeMS
	if gp := eng.GPUProfiler(); gp != nil {
		gp.SetWallMS(res.PrefillMS + res.DecodeMS)
		t.Logf("\n%s", gp.FormatSummary("0.8b B=1 en_ja_long", 12))
	}

	b8Entries := make([]struct {
		ID       string
		TokenIDs []int32
	}, 8)
	for i := range 8 {
		b8Entries[i].ID = g.Entries[i].ID
		b8Entries[i].TokenIDs = g.Entries[i].TokenIDs
	}
	b8Wall, b8AggTPS, b8AvgTTFT, b8MaxTTFT := runBenchB8(t, eng, b8Entries)

	t.Logf("[BENCH_RESULT] load_ms=%.2f prefill_tps=%.2f decode_tps_b1=%.2f ttft_ms=%.2f b8_wall_ms=%.2f b8_agg_decode_tps=%.2f b8_avg_ttft_ms=%.2f b8_max_ttft_ms=%.2f",
		loadMS, prefillTPS, decodeTPS, res.TTFTMS, b8Wall, b8AggTPS, b8AvgTTFT, b8MaxTTFT)
	t.Logf("load breakdown: open=%.1fms tok=%.1fms pipe=%.1fms upload=%.1fms | gen=%d toks finish=%s",
		lp.ModelOpenMS, lp.TokenizerBuildMS, lp.PipelineBuildMS, lp.WeightUploadMS, len(res.Tokens), res.FinishReason)
}
