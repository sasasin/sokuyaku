package engine

import (
	"context"
	"slices"
	"sync"
	"testing"

	"github.com/sasasin/sokuyaku/internal/modelpath"
)

func TestBatch1vsBatch8ExactMatch(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU batch parity test in -short mode")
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

	g := loadGolden08B(t)
	cases := g.Entries[:8]
	want := make([][]int32, len(cases))
	for i, tc := range cases {
		res, err := eng.Generate(context.Background(), GenerateRequest{PromptIDs: tc.TokenIDs, MaxTokens: 48})
		if err != nil {
			t.Fatalf("B=1 [%s]: %v", tc.ID, err)
		}
		want[i] = res.Tokens
	}

	sched := NewBatchScheduler(eng)
	defer sched.Close()

	got := make([][]int32, len(cases))
	errs := make([]error, len(cases))
	var wg sync.WaitGroup
	for i, tc := range cases {
		wg.Add(1)
		go func(idx int, prompt []int32) {
			defer wg.Done()
			res, err := sched.Generate(context.Background(), GenerateRequest{PromptIDs: prompt, MaxTokens: 48})
			if err != nil {
				errs[idx] = err
				return
			}
			got[idx] = res.Tokens
		}(i, tc.TokenIDs)
	}
	wg.Wait()

	for i, tc := range cases {
		if errs[i] != nil {
			t.Fatalf("B=8 [%s]: %v", tc.ID, errs[i])
		}
		if !slices.Equal(got[i], want[i]) {
			t.Fatalf("B=8 [%s] mismatch vs B=1:\n  got =%v\n  want=%v", tc.ID, got[i], want[i])
		}
	}
	t.Logf("B=1 vs B=8 exact token-for-token match across %d concurrent sequences", len(cases))
}

func TestBatch1vsBatch16ExactMatch(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU batch parity test in -short mode")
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

	g := loadGolden08B(t)
	base := g.Entries[:8]
	want := make([][]int32, len(base))
	for i, tc := range base {
		res, err := eng.Generate(context.Background(), GenerateRequest{PromptIDs: tc.TokenIDs, MaxTokens: 48})
		if err != nil {
			t.Fatalf("B=1 [%s]: %v", tc.ID, err)
		}
		want[i] = res.Tokens
	}

	sched := NewBatchScheduler(eng)
	defer sched.Close()

	const nSeq = 16
	reqs := make([]GenerateRequest, nSeq)
	for i := range nSeq {
		reqs[i] = GenerateRequest{PromptIDs: base[i%len(base)].TokenIDs, MaxTokens: 48}
	}
	got, err := sched.GenerateAll(context.Background(), reqs)
	if err != nil {
		t.Fatalf("GenerateAll B=16: %v", err)
	}
	for i := range nSeq {
		if !slices.Equal(got[i].Tokens, want[i%len(base)]) {
			t.Fatalf("B=16 [%d/%s] mismatch vs B=1:\n  got =%v\n  want=%v", i, base[i%len(base)].ID, got[i].Tokens, want[i%len(base)])
		}
	}
	t.Logf("B=1 vs B=16 exact token-for-token match across %d concurrent sequences", nSeq)
}

func TestBatchSchedulerCancellation(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU batch cancel test in -short mode")
	}
	modelPath, err := modelpath.Resolve(modelpath.Options{Size: "0.8b"})
	if err != nil {
		t.Skipf("0.8b model not cached: %v", err)
	}
	eng, err := LoadModel(Options{ModelPath: modelPath, MaxContext: 4096, MaxBatch: 4})
	if err != nil {
		t.Fatalf("LoadModel: %v", err)
	}
	defer eng.Close()

	sched := NewBatchScheduler(eng)
	defer sched.Close()

	g := loadGolden08B(t)
	ctx, cancel := context.WithCancel(context.Background())
	_, err = sched.Generate(ctx, GenerateRequest{
		PromptIDs: g.Entries[0].TokenIDs,
		MaxTokens: 32,
		OnToken: func(_ int32) bool {
			cancel()
			return true
		},
	})
	if err == nil {
		t.Fatal("expected cancellation error")
	}
	// Verify slot was cleanly returned and subsequent request succeeds.
	res, err := sched.Generate(context.Background(), GenerateRequest{
		PromptIDs: g.Entries[0].TokenIDs,
		MaxTokens: 16,
	})
	if err != nil || len(res.Tokens) == 0 {
		t.Fatalf("post-cancel generate failed: res=%v err=%v", res, err)
	}
}

func TestBatchSchedulerGenerateAll(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU GenerateAll test in -short mode")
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

	g := loadGolden08B(t)
	cases := g.Entries[:8]
	want := make([][]int32, len(cases))
	for i, tc := range cases {
		res, err := eng.Generate(context.Background(), GenerateRequest{PromptIDs: tc.TokenIDs, MaxTokens: 48})
		if err != nil {
			t.Fatalf("B=1 [%s]: %v", tc.ID, err)
		}
		want[i] = res.Tokens
	}

	sched := NewBatchScheduler(eng)
	defer sched.Close()

	reqs := make([]GenerateRequest, len(cases))
	for i, tc := range cases {
		reqs[i] = GenerateRequest{PromptIDs: tc.TokenIDs, MaxTokens: 48}
	}
	got, err := sched.GenerateAll(context.Background(), reqs)
	if err != nil {
		t.Fatalf("GenerateAll: %v", err)
	}
	if len(got) != len(cases) {
		t.Fatalf("GenerateAll len = %d, want %d", len(got), len(cases))
	}
	for i, tc := range cases {
		if !slices.Equal(got[i].Tokens, want[i]) {
			t.Fatalf("GenerateAll [%s] mismatch vs B=1:\n  got =%v\n  want=%v", tc.ID, got[i].Tokens, want[i])
		}
	}

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	cancelReqs := make([]GenerateRequest, 4)
	for i := range cancelReqs {
		cancelReqs[i] = GenerateRequest{
			PromptIDs: g.Entries[i].TokenIDs,
			MaxTokens: 32,
			OnToken: func(_ int32) bool {
				cancel()
				return true
			},
		}
	}
	if _, err := sched.GenerateAll(ctx, cancelReqs); err == nil {
		t.Fatal("expected cancellation error from GenerateAll")
	}
}
