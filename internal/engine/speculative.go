package engine

import (
	"context"
	"fmt"
	"sync"
	"time"

	"github.com/sasasin/sokuyaku/internal/profile"
)

// SpeculativeStats tracks cumulative draft acceptance metrics across generations.
type SpeculativeStats struct {
	Rounds         int64
	DraftTokens    int64
	AcceptedTokens int64
	BonusTokens    int64
	EmittedTokens  int64
}

// AcceptanceRate returns AcceptedTokens / DraftTokens (0 when no draft tokens were proposed).
func (st SpeculativeStats) AcceptanceRate() float64 {
	if st.DraftTokens <= 0 {
		return 0
	}
	return float64(st.AcceptedTokens) / float64(st.DraftTokens)
}

// MeanTokensPerRound returns EmittedTokens / Rounds (0 when no rounds executed).
func (st SpeculativeStats) MeanTokensPerRound() float64 {
	if st.Rounds <= 0 {
		return 0
	}
	return float64(st.EmittedTokens) / float64(st.Rounds)
}

// SpeculativeEngine accelerates greedy decoding on target (e.g. 8b or 2b) using a
// co-resident smaller draft model (e.g. 0.8b) while guaranteeing target-identical output.
type SpeculativeEngine struct {
	target      *Engine
	draft       *Engine
	ownsEngines bool
	genMu       sync.Mutex
	mu          sync.Mutex
	stats       SpeculativeStats
}

// NewSpeculativeEngine wraps already-loaded target and draft engines with shared vocabulary checks.
func NewSpeculativeEngine(target, draft *Engine) (*SpeculativeEngine, error) {
	if target == nil || draft == nil {
		return nil, fmt.Errorf("target and draft engines must not be nil")
	}
	if target.MaxVerify < 2 {
		return nil, fmt.Errorf("target MaxVerify must be >= 2 for speculative decoding, got %d", target.MaxVerify)
	}
	if target.Config.VocabSize != draft.Config.VocabSize {
		return nil, fmt.Errorf("vocab size mismatch: target=%d draft=%d", target.Config.VocabSize, draft.Config.VocabSize)
	}
	if target.Tokenizer.BOSID() != draft.Tokenizer.BOSID() ||
		target.Tokenizer.EOTID() != draft.Tokenizer.EOTID() ||
		target.Tokenizer.EOMID() != draft.Tokenizer.EOMID() {
		return nil, fmt.Errorf("special token IDs mismatch between target and draft tokenizers")
	}
	return &SpeculativeEngine{target: target, draft: draft}, nil
}

// LoadSpeculativeModel loads target and draft models onto VRAM and owns both lifecycles.
func LoadSpeculativeModel(targetOpts, draftOpts Options) (*SpeculativeEngine, error) {
	if targetOpts.MaxBatch <= 0 {
		targetOpts.MaxBatch = 1
	}
	if targetOpts.MaxVerify <= 1 {
		if targetOpts.MaxBatch > 1 {
			targetOpts.MaxVerify = max(maxFP32Batch, min(targetOpts.MaxBatch*6, MaxVerifyBatchLimit))
		} else {
			targetOpts.MaxVerify = maxFP32Batch
		}
	}
	if draftOpts.MaxBatch <= 0 {
		draftOpts.MaxBatch = targetOpts.MaxBatch
	}
	if draftOpts.MaxVerify <= 1 {
		draftOpts.MaxVerify = 1
	}
	if draftOpts.MaxContext <= 0 {
		draftOpts.MaxContext = targetOpts.MaxContext
	}
	if draftOpts.GPUSpec == "" {
		draftOpts.GPUSpec = targetOpts.GPUSpec
	}
	target, err := LoadModel(targetOpts)
	if err != nil {
		return nil, fmt.Errorf("load target model: %w", err)
	}
	draft, err := LoadModel(draftOpts)
	if err != nil {
		target.Close()
		return nil, fmt.Errorf("load draft model: %w", err)
	}
	se, err := NewSpeculativeEngine(target, draft)
	if err != nil {
		draft.Close()
		target.Close()
		return nil, err
	}
	se.ownsEngines = true
	return se, nil
}

// Target returns the verification target Engine.
func (s *SpeculativeEngine) Target() *Engine { return s.target }

// Draft returns the smaller drafting Engine.
func (s *SpeculativeEngine) Draft() *Engine { return s.draft }

// Stats returns a snapshot of cumulative speculative decoding statistics.
func (s *SpeculativeEngine) Stats() SpeculativeStats {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.stats
}

// ResetStats zeroes cumulative speculative decoding statistics.
func (s *SpeculativeEngine) ResetStats() {
	s.mu.Lock()
	s.stats = SpeculativeStats{}
	s.mu.Unlock()
}

// LoadProfile returns combined load timings across target and draft engines.
func (s *SpeculativeEngine) LoadProfile() profile.LoadProfile {
	if s == nil {
		return profile.LoadProfile{}
	}
	tp := s.target.LoadProfile()
	dp := s.draft.LoadProfile()
	return profile.LoadProfile{
		ModelOpenMS:      tp.ModelOpenMS + dp.ModelOpenMS,
		TokenizerBuildMS: tp.TokenizerBuildMS + dp.TokenizerBuildMS,
		WeightUploadMS:   tp.WeightUploadMS + dp.WeightUploadMS,
		PipelineBuildMS:  tp.PipelineBuildMS + dp.PipelineBuildMS,
		ModelBytes:       tp.ModelBytes + dp.ModelBytes,
		EffectiveCtx:     tp.EffectiveCtx,
		KVBytes:          tp.KVBytes + dp.KVBytes,
	}
}

// Close releases target and draft engines when constructed via LoadSpeculativeModel.
func (s *SpeculativeEngine) Close() {
	if s == nil || !s.ownsEngines {
		return
	}
	if s.draft != nil {
		s.draft.Close()
	}
	if s.target != nil {
		s.target.Close()
	}
}

func (s *SpeculativeEngine) addStats(delta SpeculativeStats) {
	s.mu.Lock()
	s.stats.Rounds += delta.Rounds
	s.stats.DraftTokens += delta.DraftTokens
	s.stats.AcceptedTokens += delta.AcceptedTokens
	s.stats.BonusTokens += delta.BonusTokens
	s.stats.EmittedTokens += delta.EmittedTokens
	s.mu.Unlock()
}

func nextDraftK(curK, accepted, proposed, maxK int) int {
	if proposed <= 0 {
		return curK
	}
	if accepted == proposed {
		return min(curK+2, maxK)
	}
	if accepted == 0 || accepted*2 < proposed {
		return max(1, curK-2)
	}
	return curK
}

type specLoopState struct {
	res              *GenerateResult
	stops            map[int32]bool
	req              GenerateRequest
	pos              int
	curTok           int32
	curK             int
	maxVerifyK       int
	draftSyncPending bool
	pendingDraftTok  int32
	draftBuf         []int32
	verifyBuf        []int32
	done             bool
}

func (st *specLoopState) emit(tok int32) bool {
	if st.stops[tok] {
		st.res.FinishReason = "stop"
		st.done = true
		return false
	}
	st.res.Tokens = append(st.res.Tokens, tok)
	if st.req.OnToken != nil && !st.req.OnToken(tok) {
		st.res.FinishReason = "stop"
		st.done = true
		return false
	}
	if len(st.res.Tokens) == st.req.MaxTokens {
		st.done = true
		return false
	}
	return true
}

func (s *SpeculativeEngine) runDraftPhase(st *specLoopState, kTarget int) (wroteLast bool, err error) {
	if st.draftSyncPending {
		if _, err := s.draft.ForwardStepEx(st.pendingDraftTok, st.pos-1, false, false); err != nil {
			return false, err
		}
		st.draftSyncPending = false
	}
	st.draftBuf = st.draftBuf[:0]
	dCur := st.curTok
	for j := range kTarget {
		dNext, err := s.draft.ForwardStep(dCur, st.pos+j, false)
		if err != nil {
			return false, err
		}
		if st.stops[dNext] {
			return true, nil
		}
		st.draftBuf = append(st.draftBuf, dNext)
		dCur = dNext
	}
	return false, nil
}

func (s *SpeculativeEngine) runSpecRound(st *specLoopState, kTarget int) error {
	wroteLast, err := s.runDraftPhase(st, kTarget)
	if err != nil {
		return err
	}
	st.verifyBuf = append(st.verifyBuf[:0], st.curTok)
	st.verifyBuf = append(st.verifyBuf, st.draftBuf...)

	verifyOut, err := s.target.ForwardVerify(st.verifyBuf, st.pos, 0, false)
	if err != nil {
		return err
	}

	k := len(st.draftBuf)
	accepted := 0
	for accepted < k && verifyOut[accepted] == st.draftBuf[accepted] {
		accepted++
	}
	emitted := int64(0)
	for i := range accepted {
		emitted++
		if !st.emit(st.draftBuf[i]) {
			s.addStats(SpeculativeStats{Rounds: 1, DraftTokens: int64(k), AcceptedTokens: int64(accepted), EmittedTokens: emitted})
			return nil
		}
	}
	nextTok := verifyOut[accepted]
	emitted++
	st.emit(nextTok)

	bonus := int64(0)
	if accepted == k {
		bonus = 1
	}
	s.addStats(SpeculativeStats{
		Rounds:         1,
		DraftTokens:    int64(k),
		AcceptedTokens: int64(accepted),
		BonusTokens:    bonus,
		EmittedTokens:  emitted,
	})
	if st.done {
		return nil
	}

	newPos := st.pos + accepted + 1
	if accepted < k {
		if err := s.target.RollbackKV(0, newPos); err != nil {
			return err
		}
		if err := s.draft.RollbackKV(0, newPos); err != nil {
			return err
		}
		st.draftSyncPending = false
	} else if k > 0 && !wroteLast {
		st.pendingDraftTok = st.draftBuf[k-1]
		st.draftSyncPending = true
	}
	st.pos = newPos
	st.curTok = nextTok
	st.curK = nextDraftK(st.curK, accepted, k, st.maxVerifyK)
	return nil
}

// Generate performs greedy decoding on target accelerated by speculative drafts from draft.
// Output tokens match target.Generate(ctx, req) exactly for identical inputs.
func (s *SpeculativeEngine) Generate(ctx context.Context, req GenerateRequest) (*GenerateResult, error) {
	s.genMu.Lock()
	defer s.genMu.Unlock()
	if len(req.PromptIDs) == 0 {
		return nil, fmt.Errorf("prompt tokens must not be empty")
	}
	if req.MaxTokens <= 0 {
		req.MaxTokens = 512
	}
	maxCtx := min(s.target.MaxCtx, s.draft.MaxCtx)
	if len(req.PromptIDs)+req.MaxTokens > maxCtx {
		return nil, fmt.Errorf("prompt (%d) + max_tokens (%d) exceeds max context (%d)", len(req.PromptIDs), req.MaxTokens, maxCtx)
	}
	stops := req.StopTokenIDs
	if stops == nil {
		stops = s.target.defaultStopIDs()
	}

	res := &GenerateResult{FinishReason: "length"}
	tStart := time.Now()
	firstTok, err := s.target.prefillPrompt(ctx, req.PromptIDs)
	if err != nil {
		if ctx.Err() != nil {
			res.FinishReason = "cancelled"
			recordGenProfile(req.Profile, len(req.PromptIDs), res)
		}
		return res, err
	}
	if _, err := s.draft.prefillPrompt(ctx, req.PromptIDs); err != nil {
		if ctx.Err() != nil {
			res.FinishReason = "cancelled"
			recordGenProfile(req.Profile, len(req.PromptIDs), res)
		}
		return res, err
	}
	res.PrefillMS = float64(time.Since(tStart).Microseconds()) / 1000.0
	res.TTFTMS = res.PrefillMS

	tDec := time.Now()
	maxVerifyK := s.target.MaxVerify - 1
	st := &specLoopState{
		res:        res,
		stops:      stops,
		req:        req,
		pos:        len(req.PromptIDs),
		curTok:     firstTok,
		curK:       min(5, maxVerifyK),
		maxVerifyK: maxVerifyK,
		draftBuf:   make([]int32, 0, maxVerifyK),
		verifyBuf:  make([]int32, 0, s.target.MaxVerify),
	}
	st.emit(firstTok)

	for !st.done {
		if ctx.Err() != nil {
			res.FinishReason = "cancelled"
			break
		}
		remaining := req.MaxTokens - len(res.Tokens)
		ctxRoom := maxCtx - st.pos - 1
		maxK := min(st.maxVerifyK, remaining-1, ctxRoom)
		if maxK <= 0 {
			nextTok, err := s.target.ForwardStep(st.curTok, st.pos, false)
			if err != nil {
				return nil, err
			}
			st.pos++
			st.curTok = nextTok
			st.emit(nextTok)
			continue
		}
		if err := s.runSpecRound(st, min(st.curK, maxK)); err != nil {
			return nil, err
		}
	}
	res.DecodeMS = float64(time.Since(tDec).Microseconds()) / 1000.0
	recordGenProfile(req.Profile, len(req.PromptIDs), res)
	if res.FinishReason == "cancelled" {
		return res, ctx.Err()
	}
	return res, nil
}
