package engine

import (
	"context"
	"testing"

	"github.com/sasasin/sokuyaku/internal/modelpath"
	"github.com/sasasin/sokuyaku/internal/profile"
)

func TestBench08B(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU bench in -short mode")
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
	t.Logf("[BENCH_RESULT] load_ms=%.2f prefill_tps=%.2f decode_tps_b1=%.2f ttft_ms=%.2f",
		loadMS, prefillTPS, decodeTPS, res.TTFTMS)
	t.Logf("load breakdown: open=%.1fms tok=%.1fms pipe=%.1fms upload=%.1fms | gen=%d toks finish=%s",
		lp.ModelOpenMS, lp.TokenizerBuildMS, lp.PipelineBuildMS, lp.WeightUploadMS, len(res.Tokens), res.FinishReason)
	if gp := eng.GPUProfiler(); gp != nil {
		gp.SetWallMS(res.PrefillMS + res.DecodeMS)
		t.Logf("\n%s", gp.FormatSummary("0.8b B=1 en_ja_long", 12))
	}
}
