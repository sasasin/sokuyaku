package engine

import (
	"context"
	"slices"
	"sync"
	"testing"
	"time"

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
	eng, err := LoadModel(Options{ModelPath: modelPath, MaxContext: 4096, MaxBatch: 16})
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
	eng, err := LoadModel(Options{ModelPath: modelPath, MaxContext: 4096, MaxBatch: 16})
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

func TestAttentionGQAGroupedLongContext08B(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping long-context GPU attention test in -short mode")
	}
	modelPath, err := modelpath.Resolve(modelpath.Options{Size: "0.8b"})
	if err != nil {
		t.Skipf("0.8b model not cached: %v", err)
	}
	eng, err := LoadModel(Options{ModelPath: modelPath, MaxContext: 4096, MaxBatch: 16})
	if err != nil {
		t.Fatalf("LoadModel: %v", err)
	}
	defer eng.Close()

	g := loadGolden08B(t)
	prompt := makeRepeatedPrompt(g.Entries[4].TokenIDs, 2048)
	const nSeq = 16
	const genToks = 8

	firstTok, err := eng.ForwardPrefill(prompt, 0, 0, false, true)
	if err != nil {
		t.Fatalf("B=1 ForwardPrefill: %v", err)
	}
	want := make([]int32, genToks)
	cur := firstTok
	for i := range genToks {
		want[i] = cur
		if i+1 < genToks {
			cur, err = eng.ForwardStep(cur, len(prompt)+i, false)
			if err != nil {
				t.Fatalf("B=1 ForwardStep[%d]: %v", i, err)
			}
		}
	}

	// Prefill all 16 slots at identical length 2048, then compare B=16 decode steps.
	for slot := range nSeq {
		if _, err := eng.ForwardPrefill(prompt, 0, slot, false, slot == 0); err != nil {
			t.Fatalf("B=16 ForwardPrefill slot=%d: %v", slot, err)
		}
	}
	items := make([]BatchItem, nSeq)
	for slot := range nSeq {
		items[slot] = BatchItem{Token: firstTok, Pos: len(prompt), Slot: slot}
	}
	t0 := time.Now()
	for step := range genToks - 1 {
		nextToks, err := eng.ForwardBatchStepEx(items, false, true)
		if err != nil {
			t.Fatalf("B=16 step %d: %v", step, err)
		}
		for slot := range nSeq {
			if nextToks[slot] != want[step+1] {
				t.Fatalf("long-ctx B=16 slot=%d step=%d got=%d want=%d", slot, step, nextToks[slot], want[step+1])
			}
			items[slot] = BatchItem{Token: nextToks[slot], Pos: len(prompt) + step + 1, Slot: slot}
		}
	}
	stepUS := float64(time.Since(t0).Microseconds()) / float64(genToks-1)
	t.Logf("[ATTN_GQA_LONG] model=0.8b pos=2048 B=16 step_us=%.1f (exact match across %d slots)", stepUS, nSeq)
}

func TestChunkedPrefillMixedExactMatch08B(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping mixed chunked prefill GPU test in -short mode")
	}
	modelPath, err := modelpath.Resolve(modelpath.Options{Size: "0.8b"})
	if err != nil {
		t.Skipf("0.8b model not cached: %v", err)
	}
	eng, err := LoadModel(Options{ModelPath: modelPath, MaxContext: 4096, MaxBatch: 16, EnablePrefixCache: true})
	if err != nil {
		t.Fatalf("LoadModel: %v", err)
	}
	defer eng.Close()

	g := loadGolden08B(t)
	longPrompt := makeRepeatedPrompt(g.Entries[4].TokenIDs, 600)
	prompts := [][]int32{
		g.Entries[1].TokenIDs,
		g.Entries[4].TokenIDs,
		longPrompt,
		g.Entries[2].TokenIDs,
	}
	want := make([][]int32, len(prompts))
	for i, p := range prompts {
		res, err := eng.Generate(context.Background(), GenerateRequest{PromptIDs: p, MaxTokens: 32})
		if err != nil {
			t.Fatalf("B=1 [%d]: %v", i, err)
		}
		want[i] = res.Tokens
	}

	sched := NewBatchScheduler(eng)
	defer sched.Close()

	started := make(chan struct{})
	longDone := make(chan struct{})
	var longRes *GenerateResult
	var longErr error
	var wg sync.WaitGroup
	var once sync.Once
	resCh := make([]*GenerateResult, len(prompts))
	errCh := make([]error, len(prompts))

	wg.Add(1)
	go func() {
		defer wg.Done()
		resCh[0], errCh[0] = sched.Generate(context.Background(), GenerateRequest{
			PromptIDs: prompts[0],
			MaxTokens: 32,
			OnToken: func(_ int32) bool {
				once.Do(func() { close(started) })
				return true
			},
		})
	}()

	<-started
	for i := 1; i < len(prompts); i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			res, err := sched.Generate(context.Background(), GenerateRequest{PromptIDs: prompts[idx], MaxTokens: 32})
			if idx == 2 {
				longRes, longErr = res, err
				close(longDone)
			}
			resCh[idx], errCh[idx] = res, err
		}(i)
	}
	wg.Wait()
	<-longDone
	if longErr != nil || longRes == nil {
		t.Fatalf("long prompt failed: %v", longErr)
	}
	for i := range prompts {
		if errCh[i] != nil {
			t.Fatalf("mixed [%d]: %v", i, errCh[i])
		}
		if !slices.Equal(resCh[i].Tokens, want[i]) {
			t.Fatalf("mixed [%d] mismatch vs B=1:\n  got =%v\n  want=%v", i, resCh[i].Tokens, want[i])
		}
	}
	t.Logf("chunked prefill mixed exact match across %d concurrent requests (including 600-tok > prefillMaxT)", len(prompts))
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
	eng, err := LoadModel(Options{ModelPath: modelPath, MaxContext: 4096, MaxBatch: 16})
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

func TestBatch1vsBatch32And64ExactMatch(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU large-batch parity test in -short mode")
	}
	modelPath, err := modelpath.Resolve(modelpath.Options{Size: "0.8b"})
	if err != nil {
		t.Skipf("0.8b model not cached: %v", err)
	}
	eng, err := LoadModel(Options{ModelPath: modelPath, MaxContext: 2048, MaxBatch: MaxBatchLimit})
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

	for _, nSeq := range []int{17, 32, 64} {
		reqs := make([]GenerateRequest, nSeq)
		for i := range nSeq {
			reqs[i] = GenerateRequest{PromptIDs: base[i%len(base)].TokenIDs, MaxTokens: 48}
		}
		got, err := sched.GenerateAll(context.Background(), reqs)
		if err != nil {
			t.Fatalf("GenerateAll B=%d: %v", nSeq, err)
		}
		for i := range nSeq {
			if !slices.Equal(got[i].Tokens, want[i%len(base)]) {
				t.Fatalf("B=%d [%d/%s] mismatch vs B=1:\n  got =%v\n  want=%v", nSeq, i, base[i%len(base)].ID, got[i].Tokens, want[i%len(base)])
			}
		}
		t.Logf("B=1 vs B=%d exact token-for-token match across %d concurrent sequences", nSeq, nSeq)
	}

	longCase := g.Entries[4]
	uniToks := 32
	if eng.GPUProfiler() != nil {
		uniToks = 16
	}
	for _, nSeq := range []int{32, 64} {
		reqs := make([]GenerateRequest, nSeq)
		for i := range nSeq {
			reqs[i] = GenerateRequest{PromptIDs: longCase.TokenIDs, MaxTokens: uniToks}
		}
		if gp := eng.GPUProfiler(); gp != nil {
			gp.Reset()
		}
		t0 := time.Now()
		res, err := sched.GenerateAll(context.Background(), reqs)
		wallMS := float64(time.Since(t0).Microseconds()) / 1000.0
		if err != nil {
			t.Fatalf("uniform B=%d: %v", nSeq, err)
		}
		var totalGen int
		for _, r := range res {
			totalGen += len(r.Tokens)
		}
		uniTPS := float64(totalGen) * 1000.0 / wallMS
		t.Logf("[LARGE_BATCH_08B] B=%d wall_ms=%.2f uni_tps=%.2f gen=%d", nSeq, wallMS, uniTPS, totalGen)
		if gp := eng.GPUProfiler(); gp != nil {
			gp.SetWallMS(wallMS)
			label := "0.8b B=32 uniform"
			if nSeq == 64 {
				label = "0.8b B=64 uniform"
			}
			t.Logf("\n%s", gp.FormatSummary(label, 16))
		}
	}
}
