package engine

import (
	"os"
	"slices"
	"testing"
	"time"

	"github.com/sasasin/sokuyaku/internal/modelpath"
)

func collectStepRef(t *testing.T, eng *Engine, startPos int, toks []int32) (tops []int32, logits [][]float32) {
	t.Helper()
	tops = make([]int32, len(toks))
	logits = make([][]float32, len(toks))
	for i, tok := range toks {
		top, err := eng.ForwardStepEx(tok, startPos+i, true, true)
		if err != nil {
			t.Fatalf("ForwardStepEx(pos=%d): %v", startPos+i, err)
		}
		tops[i] = top
		logits[i] = append([]float32(nil), eng.LastLogits()...)
	}
	return tops, logits
}

func assertVerifyMatchesStep(t *testing.T, eng *Engine, label string, startPos int, toks []int32, minCos float64) {
	t.Helper()
	refTops, refLogits := collectStepRef(t, eng, startPos, toks)
	gotTops, err := eng.ForwardVerify(toks, startPos, 0, true)
	if err != nil {
		t.Fatalf("%s ForwardVerify(len=%d): %v", label, len(toks), err)
	}
	if !slices.Equal(gotTops, refTops) {
		t.Fatalf("%s argmax mismatch (len=%d): got=%v want=%v", label, len(toks), gotTops, refTops)
	}
	worstCos := 1.0
	for i := range toks {
		cos := cosineSim(refLogits[i], eng.VerifyLogits(i))
		if cos < worstCos {
			worstCos = cos
		}
		if cos < minCos {
			t.Fatalf("%s pos=%d cos=%.8f < %.4f", label, startPos+i, cos, minCos)
		}
	}
	t.Logf("[VERIFY_PARITY] %s start=%d M=%d worst_cos=%.8f tops=%v", label, startPos, len(toks), worstCos, gotTops)
}

func TestForwardVerifyParityAndRollback08B(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU ForwardVerify test in -short mode")
	}
	modelPath, err := modelpath.Resolve(modelpath.Options{Size: "0.8b"})
	if err != nil {
		t.Skipf("0.8b model not cached: %v", err)
	}
	eng, err := LoadModel(Options{ModelPath: modelPath, MaxContext: 4096, MaxBatch: 1, MaxVerify: MaxVerifyLimit})
	if err != nil {
		t.Fatalf("LoadModel: %v", err)
	}
	defer eng.Close()

	// Argument validation checks.
	if _, err := eng.ForwardVerify(nil, 0, 0, false); err == nil {
		t.Fatal("expected error for empty verify slice")
	}
	if _, err := eng.ForwardVerify(make([]int32, MaxVerifyLimit+1), 0, 0, false); err == nil {
		t.Fatal("expected error for oversized verify slice")
	}
	if _, err := eng.ForwardVerify([]int32{1}, 0, 1, false); err == nil {
		t.Fatal("expected error for out-of-range slot")
	}
	if err := eng.RollbackKV(1, 0); err == nil {
		t.Fatal("expected error for invalid rollback slot")
	}
	if err := eng.RollbackKV(0, 4097); err == nil {
		t.Fatal("expected error for invalid rollback validLen")
	}

	g := loadGolden08B(t)
	prompt := g.Entries[4].TokenIDs
	firstTok, err := eng.ForwardPrefill(prompt, 0, 0, false, true)
	if err != nil {
		t.Fatalf("ForwardPrefill: %v", err)
	}
	// Build a 12-token reference continuation from ForwardStep.
	seq := make([]int32, 12)
	cur := firstTok
	for i := range seq {
		seq[i] = cur
		cur, err = eng.ForwardStep(cur, len(prompt)+i, true)
		if err != nil {
			t.Fatalf("ForwardStep ref[%d]: %v", i, err)
		}
	}

	// 1. Batch verify parity across M = 1, 2, 4, 6, 8.
	startPos := len(prompt)
	for _, m := range []int{1, 2, 4, 6, 8} {
		assertVerifyMatchesStep(t, eng, "0.8b", startPos, seq[:m], 0.9999)
	}

	// 2. Reject mid-draft + O(1) rollback + continue matches clean baseline.
	refTops, refLogits := collectStepRef(t, eng, startPos, seq[:8])
	badDraft := append([]int32(nil), seq[:2]...)
	badDraft = append(badDraft, 42, 43, 44, 45)
	if _, err := eng.ForwardVerify(badDraft, startPos, 0, false); err != nil {
		t.Fatalf("ForwardVerify badDraft: %v", err)
	}
	if err := eng.RollbackKV(0, startPos+2); err != nil {
		t.Fatalf("RollbackKV: %v", err)
	}
	contTops, err := eng.ForwardVerify(seq[2:8], startPos+2, 0, true)
	if err != nil {
		t.Fatalf("ForwardVerify continuation: %v", err)
	}
	if !slices.Equal(contTops, refTops[2:8]) {
		t.Fatalf("post-rollback mismatch: got=%v want=%v", contTops, refTops[2:8])
	}
	for i := range 6 {
		if cos := cosineSim(refLogits[2+i], eng.VerifyLogits(i)); cos < 0.9999 {
			t.Fatalf("post-rollback[%d] cos=%.8f < 0.9999", i, cos)
		}
	}

	// 3. SWA window (2048) and ring wrap (2560) boundary verify + reject + rollback.
	for _, boundaryStart := range []int{2045, 2557} {
		longPrompt := makeRepeatedPrompt(prompt, boundaryStart)
		bTok, err := eng.ForwardPrefill(longPrompt, 0, 0, false, true)
		if err != nil {
			t.Fatalf("ForwardPrefill(%d): %v", boundaryStart, err)
		}
		bSeq := make([]int32, 8)
		c := bTok
		for i := range bSeq {
			bSeq[i] = c
			c, err = eng.ForwardStep(c, boundaryStart+i, true)
			if err != nil {
				t.Fatalf("ForwardStep boundary=%d i=%d: %v", boundaryStart, i, err)
			}
		}
		bRefTops, bRefLogits := collectStepRef(t, eng, boundaryStart, bSeq)
		bBad := []int32{bSeq[0], bSeq[1], 77, 78, 79, 80, 81, 82}
		if _, err := eng.ForwardVerify(bBad, boundaryStart, 0, false); err != nil {
			t.Fatalf("ForwardVerify boundary=%d bad: %v", boundaryStart, err)
		}
		if err := eng.RollbackKV(0, boundaryStart+2); err != nil {
			t.Fatalf("RollbackKV boundary=%d: %v", boundaryStart, err)
		}
		bCont, err := eng.ForwardVerify(bSeq[2:8], boundaryStart+2, 0, true)
		if err != nil {
			t.Fatalf("ForwardVerify boundary=%d cont: %v", boundaryStart, err)
		}
		if !slices.Equal(bCont, bRefTops[2:8]) {
			t.Fatalf("boundary=%d post-rollback mismatch: got=%v want=%v", boundaryStart, bCont, bRefTops[2:8])
		}
		for i := range 6 {
			if cos := cosineSim(bRefLogits[2+i], eng.VerifyLogits(i)); cos < 0.9999 {
				t.Fatalf("boundary=%d post-rollback[%d] cos=%.8f < 0.9999", boundaryStart, i, cos)
			}
		}
		t.Logf("[VERIFY_SWA] start=%d post-rollback exact match (6 toks)", boundaryStart)
	}
}

func TestForwardVerifyParity2BAnd8B(t *testing.T) {
	if testing.Short() || os.Getenv("SOKUYAKU_FULL_GATE") != "1" {
		t.Skip("skipping 2b/8b ForwardVerify parity test (run with SOKUYAKU_FULL_GATE=1)")
	}
	g := loadGolden08B(t)
	prompt := g.Entries[4].TokenIDs
	for _, size := range []string{"2b", "8b"} {
		t.Run(size, func(t *testing.T) {
			modelPath, err := modelpath.Resolve(modelpath.Options{Size: size})
			if err != nil {
				t.Skipf("%s model not cached: %v", size, err)
			}
			eng, err := LoadModel(Options{ModelPath: modelPath, MaxContext: 4096, MaxBatch: 1, MaxVerify: MaxVerifyLimit})
			if err != nil {
				t.Fatalf("LoadModel(%s): %v", size, err)
			}
			defer eng.Close()

			firstTok, err := eng.ForwardPrefill(prompt, 0, 0, false, true)
			if err != nil {
				t.Fatalf("%s ForwardPrefill: %v", size, err)
			}
			seq := make([]int32, 8)
			cur := firstTok
			for i := range seq {
				seq[i] = cur
				cur, err = eng.ForwardStep(cur, len(prompt)+i, true)
				if err != nil {
					t.Fatalf("%s ForwardStep[%d]: %v", size, i, err)
				}
			}
			startPos := len(prompt)
			for _, m := range []int{4, 8} {
				assertVerifyMatchesStep(t, eng, size, startPos, seq[:m], 0.9995)
			}
			for _, m := range []int{1, 4, 6, 8} {
				// Warmup once, then measure fast prerecorded verify call (wantLogits=false).
				if _, err := eng.ForwardVerify(seq[:m], startPos, 0, false); err != nil {
					t.Fatalf("%s warmup verify M=%d: %v", size, m, err)
				}
				const reps = 5
				t0 := time.Now()
				for range reps {
					if _, err := eng.ForwardVerify(seq[:m], startPos, 0, false); err != nil {
						t.Fatalf("%s bench verify M=%d: %v", size, m, err)
					}
				}
				avgMS := float64(time.Since(t0).Microseconds()) / float64(reps*1000)
				t.Logf("[VERIFY_LAT] model=%s M=%d avg_ms=%.3f tok_per_round_ms=%.3f", size, m, avgMS, avgMS/float64(m))
			}
		})
	}
}
