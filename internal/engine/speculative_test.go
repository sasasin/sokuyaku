package engine

import (
	"context"
	"os"
	"slices"
	"testing"

	"github.com/sasasin/sokuyaku/internal/modelpath"
)

func TestSpeculativeSelf08BExactMatch(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU speculative self test in -short mode")
	}
	modelPath, err := modelpath.Resolve(modelpath.Options{Size: "0.8b"})
	if err != nil {
		t.Skipf("0.8b model not cached: %v", err)
	}
	se, err := LoadSpeculativeModel(
		Options{ModelPath: modelPath, MaxContext: 4096, MaxBatch: 1, MaxVerify: MaxVerifyLimit},
		Options{ModelPath: modelPath, MaxContext: 4096},
	)
	if err != nil {
		t.Fatalf("LoadSpeculativeModel(0.8b/0.8b): %v", err)
	}
	defer se.Close()

	g := loadGolden08B(t)
	for _, idx := range []int{1, 4, 5} {
		tc := g.Entries[idx]
		want, err := se.Target().Generate(context.Background(), GenerateRequest{PromptIDs: tc.TokenIDs, MaxTokens: 160})
		if err != nil {
			t.Fatalf("target.Generate(%s): %v", tc.ID, err)
		}
		se.ResetStats()
		got, err := se.Generate(context.Background(), GenerateRequest{PromptIDs: tc.TokenIDs, MaxTokens: 160})
		if err != nil {
			t.Fatalf("spec.Generate(%s): %v", tc.ID, err)
		}
		if !slices.Equal(got.Tokens, want.Tokens) {
			t.Fatalf("%s token mismatch:\n  got =%v\n  want=%v", tc.ID, got.Tokens, want.Tokens)
		}
		if got.FinishReason != want.FinishReason {
			t.Fatalf("%s finish mismatch: got=%q want=%q", tc.ID, got.FinishReason, want.FinishReason)
		}
		st := se.Stats()
		if st.DraftTokens > 0 && st.AcceptanceRate() < 1.0 {
			t.Fatalf("%s self-draft acceptance rate = %.4f, want 1.0", tc.ID, st.AcceptanceRate())
		}
		t.Logf("[SPEC_SELF] %s toks=%d rounds=%d accept=%.1f%% mean_tok/rnd=%.2f",
			tc.ID, len(got.Tokens), st.Rounds, st.AcceptanceRate()*100, st.MeanTokensPerRound())
	}

	// Verify MaxTokens truncation, OnToken early stop, and ctx cancellation.
	wantCap, err := se.Target().Generate(context.Background(), GenerateRequest{PromptIDs: g.Entries[4].TokenIDs, MaxTokens: 17})
	if err != nil {
		t.Fatal(err)
	}
	gotCap, err := se.Generate(context.Background(), GenerateRequest{PromptIDs: g.Entries[4].TokenIDs, MaxTokens: 17})
	if err != nil || !slices.Equal(gotCap.Tokens, wantCap.Tokens) || gotCap.FinishReason != "length" {
		t.Fatalf("MaxTokens=17 mismatch: got=%v(%s) want=%v(%s) err=%v", gotCap.Tokens, gotCap.FinishReason, wantCap.Tokens, wantCap.FinishReason, err)
	}

	stopCount := 0
	gotStop, err := se.Generate(context.Background(), GenerateRequest{
		PromptIDs: g.Entries[4].TokenIDs,
		MaxTokens: 64,
		OnToken: func(_ int32) bool {
			stopCount++
			return stopCount < 9
		},
	})
	if err != nil || len(gotStop.Tokens) != 9 || gotStop.FinishReason != "stop" {
		t.Fatalf("OnToken stop mismatch: len=%d finish=%q err=%v", len(gotStop.Tokens), gotStop.FinishReason, err)
	}

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	seen := 0
	if _, err := se.Generate(ctx, GenerateRequest{
		PromptIDs: g.Entries[4].TokenIDs,
		MaxTokens: 64,
		OnToken: func(_ int32) bool {
			seen++
			if seen == 4 {
				cancel()
			}
			return true
		},
	}); err == nil {
		t.Fatal("expected cancellation error")
	}
}

func TestSpeculative2BAnd8BParityAndSpeed(t *testing.T) {
	if testing.Short() || os.Getenv("SOKUYAKU_FULL_GATE") != "1" {
		t.Skip("skipping 2b/8b speculative test (run with SOKUYAKU_FULL_GATE=1)")
	}
	draftPath, err := modelpath.Resolve(modelpath.Options{Size: "0.8b"})
	if err != nil {
		t.Skipf("0.8b draft model not cached: %v", err)
	}
	g := loadGolden08B(t)
	for _, size := range []string{"2b", "8b"} {
		t.Run(size, func(t *testing.T) {
			targetPath, err := modelpath.Resolve(modelpath.Options{Size: size})
			if err != nil {
				t.Skipf("%s model not cached: %v", size, err)
			}
			se, err := LoadSpeculativeModel(
				Options{ModelPath: targetPath, MaxContext: 4096, MaxBatch: 1, MaxVerify: MaxVerifyLimit},
				Options{ModelPath: draftPath, MaxContext: 4096},
			)
			if err != nil {
				t.Fatalf("LoadSpeculativeModel(0.8b->%s): %v", size, err)
			}
			defer se.Close()

			// Warmup both engines.
			if _, err := se.Generate(context.Background(), GenerateRequest{PromptIDs: g.Entries[0].TokenIDs, MaxTokens: 8}); err != nil {
				t.Fatalf("warmup: %v", err)
			}

			for _, idx := range []int{0, 1, 2, 3, 4} {
				tc := g.Entries[idx]
				want, err := se.Target().Generate(context.Background(), GenerateRequest{PromptIDs: tc.TokenIDs, MaxTokens: 160})
				if err != nil {
					t.Fatalf("target(%s): %v", tc.ID, err)
				}
				se.ResetStats()
				got, err := se.Generate(context.Background(), GenerateRequest{PromptIDs: tc.TokenIDs, MaxTokens: 160})
				if err != nil {
					t.Fatalf("spec(%s): %v", tc.ID, err)
				}
				if !slices.Equal(got.Tokens, want.Tokens) {
					t.Fatalf("%s 0.8b->%s mismatch:\n  got =%v\n  want=%v", tc.ID, size, got.Tokens, want.Tokens)
				}
				st := se.Stats()
				baseTPS := float64(len(want.Tokens)) * 1000.0 / want.DecodeMS
				specTPS := float64(len(got.Tokens)) * 1000.0 / got.DecodeMS
				t.Logf("[SPEC_BENCH] target=%s case=%s toks=%d base_tps=%.2f spec_tps=%.2f speedup=%.2fx accept=%.1f%% mean_tok/rnd=%.2f rounds=%d bonus=%d",
					size, tc.ID, len(got.Tokens), baseTPS, specTPS, specTPS/baseTPS, st.AcceptanceRate()*100, st.MeanTokensPerRound(), st.Rounds, st.BonusTokens)
			}
		})
	}
}
