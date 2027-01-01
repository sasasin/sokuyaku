package engine

import (
	"context"
	"os"
	"slices"
	"testing"
	"time"

	"github.com/sasasin/sokuyaku/internal/modelpath"
)

func TestSpeculativeBatchSchedulerExactMatch08B(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU SpeculativeBatchScheduler test in -short mode")
	}
	modelPath, err := modelpath.Resolve(modelpath.Options{Size: "0.8b"})
	if err != nil {
		t.Skipf("0.8b model not cached: %v", err)
	}
	se, err := LoadSpeculativeModel(
		Options{ModelPath: modelPath, MaxContext: 2048, MaxBatch: 16, EnablePrefixCache: true},
		Options{ModelPath: modelPath, MaxContext: 2048, MaxBatch: 16, EnablePrefixCache: true},
	)
	if err != nil {
		t.Fatalf("LoadSpeculativeModel: %v", err)
	}
	defer se.Close()

	g := loadGolden08B(t)
	base := g.Entries[:8]
	want := make([][]int32, len(base))
	for i, tc := range base {
		res, err := se.Target().Generate(context.Background(), GenerateRequest{PromptIDs: tc.TokenIDs, MaxTokens: 48})
		if err != nil {
			t.Fatalf("B=1 [%s]: %v", tc.ID, err)
		}
		want[i] = res.Tokens
	}

	sched := NewSpeculativeBatchScheduler(se)
	defer sched.Close()

	for _, nSeq := range []int{1, 8, 16} {
		se.ResetStats()
		reqs := make([]GenerateRequest, nSeq)
		for i := range nSeq {
			srcIdx := i % len(base)
			if nSeq == 1 {
				srcIdx = 4 // en_ja_long so multi-token self-drafting is exercised
			}
			reqs[i] = GenerateRequest{PromptIDs: base[srcIdx].TokenIDs, MaxTokens: 48}
		}
		got, err := sched.GenerateAll(context.Background(), reqs)
		if err != nil {
			t.Fatalf("SpecBatch B=%d: %v", nSeq, err)
		}
		for i := range nSeq {
			srcIdx := i % len(base)
			if nSeq == 1 {
				srcIdx = 4
			}
			if !slices.Equal(got[i].Tokens, want[srcIdx]) {
				t.Fatalf("SpecBatch B=%d [%d/%s] mismatch vs B=1:\n  got =%v\n  want=%v", nSeq, i, base[srcIdx].ID, got[i].Tokens, want[srcIdx])
			}
		}
		st := sched.Stats()
		if st.DraftTokens == 0 || st.AcceptanceRate() != 1.0 {
			t.Fatalf("SpecBatch B=%d self-draft acceptance=%f, want 1.0 (%+v)", nSeq, st.AcceptanceRate(), st)
		}
		t.Logf("[SPEC_BATCH_08B] B=%d exact_match=true accept=%.1f%% mean_tok_rnd=%.2f", nSeq, st.AcceptanceRate()*100, st.MeanTokensPerRound())
	}

	// Cancellation & slot recovery check.
	ctx, cancel := context.WithCancel(context.Background())
	_, err = sched.Generate(ctx, GenerateRequest{
		PromptIDs: base[4].TokenIDs,
		MaxTokens: 48,
		OnToken: func(_ int32) bool {
			cancel()
			return true
		},
	})
	if err == nil {
		t.Fatal("expected cancellation error")
	}
	res, err := sched.Generate(context.Background(), GenerateRequest{PromptIDs: base[1].TokenIDs, MaxTokens: 24})
	if err != nil || !slices.Equal(res.Tokens, want[1][:len(res.Tokens)]) {
		t.Fatalf("post-cancel generate failed or mismatched: err=%v got=%v", err, res)
	}
}

func runSpecBatchPairCase(t *testing.T, baseSched *BatchScheduler, specSched *SpeculativeBatchScheduler, targetSize, caseName string, reqs []GenerateRequest) {
	t.Helper()
	t0 := time.Now()
	baseRes, err := baseSched.GenerateAll(context.Background(), reqs)
	baseMS := float64(time.Since(t0).Microseconds()) / 1000.0
	if err != nil {
		t.Fatalf("%s base %s: %v", targetSize, caseName, err)
	}

	specSched.Speculative().ResetStats()
	t1 := time.Now()
	specRes, err := specSched.GenerateAll(context.Background(), reqs)
	specMS := float64(time.Since(t1).Microseconds()) / 1000.0
	if err != nil {
		t.Fatalf("%s spec %s: %v", targetSize, caseName, err)
	}
	totalGen := 0
	for i := range reqs {
		if !slices.Equal(specRes[i].Tokens, baseRes[i].Tokens) {
			t.Fatalf("%s %s [%d] mismatch:\n  spec=%v\n  base=%v", targetSize, caseName, i, specRes[i].Tokens, baseRes[i].Tokens)
		}
		totalGen += len(specRes[i].Tokens)
	}
	baseTPS := float64(totalGen) * 1000.0 / baseMS
	specTPS := float64(totalGen) * 1000.0 / specMS
	st := specSched.Stats()
	t.Logf("[SPEC_BATCH] pair=0.8b->%s case=%s base_wall_ms=%.2f base_tps=%.2f spec_wall_ms=%.2f spec_tps=%.2f speedup=%.2fx accept=%.1f%% mean_tok_rnd=%.2f",
		targetSize, caseName, baseMS, baseTPS, specMS, specTPS, baseMS/specMS, st.AcceptanceRate()*100, st.MeanTokensPerRound())
}

func TestSpeculativeBatchScheduler2BAnd8BParityAndSpeed(t *testing.T) {
	if testing.Short() || os.Getenv("SOKUYAKU_FULL_GATE") != "1" {
		t.Skip("skipping 2b/8b SpeculativeBatchScheduler test (run with SOKUYAKU_FULL_GATE=1)")
	}
	draftPath, err := modelpath.Resolve(modelpath.Options{Size: "0.8b"})
	if err != nil {
		t.Skipf("0.8b draft model not cached: %v", err)
	}
	g := loadGolden08B(t)
	buildReqs := func(n int, uniform bool) []GenerateRequest {
		reqs := make([]GenerateRequest, n)
		for i := range n {
			p := g.Entries[i%8].TokenIDs
			if uniform {
				p = g.Entries[4].TokenIDs
			}
			reqs[i] = GenerateRequest{PromptIDs: p, MaxTokens: 64}
		}
		return reqs
	}

	for _, size := range []string{"2b", "8b"} {
		t.Run(size, func(t *testing.T) {
			targetPath, err := modelpath.Resolve(modelpath.Options{Size: size})
			if err != nil {
				t.Skipf("%s target model not cached: %v", size, err)
			}
			se, err := LoadSpeculativeModel(
				Options{ModelPath: targetPath, MaxContext: 2048, MaxBatch: 16, EnablePrefixCache: true},
				Options{ModelPath: draftPath, MaxContext: 2048, MaxBatch: 16, EnablePrefixCache: true},
			)
			if err != nil {
				t.Fatalf("LoadSpeculativeModel(%s): %v", size, err)
			}
			defer se.Close()

			baseSched := NewBatchScheduler(se.Target())
			specSched := NewSpeculativeBatchScheduler(se)
			defer baseSched.Close()
			defer specSched.Close()

			runSpecBatchPairCase(t, baseSched, specSched, size, "b8_mixed", buildReqs(8, false))
			runSpecBatchPairCase(t, baseSched, specSched, size, "b16_mixed", buildReqs(16, false))
			runSpecBatchPairCase(t, baseSched, specSched, size, "b16_uniform", buildReqs(16, true))
		})
	}
}
