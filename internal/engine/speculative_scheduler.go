package engine

import (
	"context"
	"fmt"
	"sync"
	"time"
)

type specSchedReq struct {
	idx              int
	ctx              context.Context
	req              GenerateRequest
	stops            map[int32]bool
	slot             int
	prefillIdx       int
	pos              int
	curTok           int32
	curK             int
	inDecode         bool
	prefixSaved      bool
	draftSyncPending bool
	pendingDraftTok  int32
	draftBuf         []int32
	wroteLast        bool
	res              *GenerateResult
	tStart           time.Time
	tDecode          time.Time
	done             chan schedOutcome
	specDone         bool
}

func (r *specSchedReq) emit(tok int32) bool {
	if r.stops[tok] {
		r.res.FinishReason = "stop"
		r.specDone = true
		return false
	}
	r.res.Tokens = append(r.res.Tokens, tok)
	if r.req.OnToken != nil && !r.req.OnToken(tok) {
		r.res.FinishReason = "stop"
		r.specDone = true
		return false
	}
	if len(r.res.Tokens) == r.req.MaxTokens {
		r.specDone = true
		return false
	}
	return true
}

// SpeculativeBatchScheduler multiplexes concurrent Generate calls across up to
// min(target.MaxBatch, draft.MaxBatch) KV slots using batched speculative drafting
// and single-dispatch multi-slot verification (ForwardVerifyBatch).
type SpeculativeBatchScheduler struct {
	se        *SpeculativeEngine
	maxSlots  int
	mu        sync.Mutex
	cond      *sync.Cond
	pending   []*specSchedReq
	freeSlots []int
	closed    bool
	wg        sync.WaitGroup
}

// NewSpeculativeBatchScheduler starts a batched speculative scheduling loop owning GPU dispatch on se.
func NewSpeculativeBatchScheduler(se *SpeculativeEngine) *SpeculativeBatchScheduler {
	maxSlots := max(1, min(se.target.MaxBatch, se.draft.MaxBatch))
	slots := make([]int, maxSlots)
	for i := range maxSlots {
		slots[i] = maxSlots - 1 - i
	}
	s := &SpeculativeBatchScheduler{
		se:        se,
		maxSlots:  maxSlots,
		freeSlots: slots,
	}
	s.cond = sync.NewCond(&s.mu)
	s.wg.Add(1)
	go s.loop()
	return s
}

// Speculative returns the underlying SpeculativeEngine managed by this scheduler.
func (s *SpeculativeBatchScheduler) Speculative() *SpeculativeEngine { return s.se }

// MaxBatch returns the maximum concurrent slot count supported by this scheduler.
func (s *SpeculativeBatchScheduler) MaxBatch() int { return s.maxSlots }

// MaxContext returns the usable context limit across target and draft engines.
func (s *SpeculativeBatchScheduler) MaxContext() int {
	return min(s.se.target.MaxCtx, s.se.draft.MaxCtx)
}

// Stats returns cumulative speculative acceptance statistics.
func (s *SpeculativeBatchScheduler) Stats() SpeculativeStats { return s.se.Stats() }

// Close stops the scheduler loop and waits for its goroutine to exit.
func (s *SpeculativeBatchScheduler) Close() {
	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return
	}
	s.closed = true
	s.cond.Broadcast()
	s.mu.Unlock()
	s.wg.Wait()
}

func (s *SpeculativeBatchScheduler) makeSpecReq(ctx context.Context, idx int, req GenerateRequest, done chan schedOutcome) (*specSchedReq, error) {
	if len(req.PromptIDs) == 0 {
		return nil, fmt.Errorf("prompt[%d] tokens must not be empty", idx)
	}
	if req.MaxTokens <= 0 {
		req.MaxTokens = 512
	}
	maxCtx := s.MaxContext()
	if len(req.PromptIDs)+req.MaxTokens > maxCtx {
		return nil, fmt.Errorf("prompt[%d] (%d) + max_tokens (%d) exceeds max context (%d)", idx, len(req.PromptIDs), req.MaxTokens, maxCtx)
	}
	stops := req.StopTokenIDs
	if stops == nil {
		stops = s.se.target.defaultStopIDs()
	}
	return &specSchedReq{
		idx:      idx,
		ctx:      ctx,
		req:      req,
		stops:    stops,
		draftBuf: make([]int32, 0, 8),
		res:      &GenerateResult{FinishReason: "length"},
		done:     done,
	}, nil
}

// Generate enqueues req and waits for completion or ctx cancellation.
func (s *SpeculativeBatchScheduler) Generate(ctx context.Context, req GenerateRequest) (*GenerateResult, error) {
	done := make(chan schedOutcome, 1)
	sr, err := s.makeSpecReq(ctx, 0, req, done)
	if err != nil {
		return nil, err
	}
	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return nil, fmt.Errorf("speculative scheduler closed")
	}
	s.pending = append(s.pending, sr)
	s.cond.Signal()
	s.mu.Unlock()

	out := <-done
	return out.res, out.err
}

// GenerateAll enqueues reqs atomically in one lock acquisition so slots fill together.
func (s *SpeculativeBatchScheduler) GenerateAll(ctx context.Context, reqs []GenerateRequest) ([]*GenerateResult, error) {
	if len(reqs) == 0 {
		return nil, nil
	}
	runCtx, cancel := context.WithCancel(ctx)
	defer cancel()
	done := make(chan schedOutcome, len(reqs))
	srs := make([]*specSchedReq, len(reqs))
	for i, req := range reqs {
		sr, err := s.makeSpecReq(runCtx, i, req, done)
		if err != nil {
			return nil, err
		}
		srs[i] = sr
	}

	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return nil, fmt.Errorf("speculative scheduler closed")
	}
	s.pending = append(s.pending, srs...)
	s.cond.Signal()
	s.mu.Unlock()

	results := make([]*GenerateResult, len(reqs))
	var firstErr error
	for range len(reqs) {
		out := <-done
		results[out.idx] = out.res
		if out.err != nil && firstErr == nil {
			firstErr = out.err
			cancel()
		}
	}
	if firstErr != nil {
		return nil, firstErr
	}
	return results, nil
}

func (s *SpeculativeBatchScheduler) finishReq(r *specSchedReq, err error) {
	if r.res.PrefillMS == 0 && !r.tStart.IsZero() {
		r.res.PrefillMS = float64(time.Since(r.tStart).Microseconds()) / 1000.0
		r.res.TTFTMS = r.res.PrefillMS
	}
	if r.inDecode && !r.tDecode.IsZero() {
		r.res.DecodeMS = float64(time.Since(r.tDecode).Microseconds()) / 1000.0
	}
	recordGenProfile(r.req.Profile, len(r.req.PromptIDs), r.res)
	r.done <- schedOutcome{idx: r.idx, res: r.res, err: err}
}

func (s *SpeculativeBatchScheduler) failAll(active []*specSchedReq, err error) []*specSchedReq {
	for _, r := range active {
		s.freeSlots = append(s.freeSlots, r.slot)
		s.finishReq(r, err)
	}
	return active[:0]
}

func (s *SpeculativeBatchScheduler) initAdmitted(r *specSchedReq) {
	r.prefillIdx = 0
	r.pos = 0
	r.prefixSaved = false
	r.draftSyncPending = false
	if len(r.req.PromptIDs) < 2 || s.se.target.prefixCache == nil || s.se.draft.prefixCache == nil {
		return
	}
	tIdx, tLen := s.se.target.matchPrefix(r.req.PromptIDs)
	dIdx, dLen := s.se.draft.matchPrefix(r.req.PromptIDs)
	if tIdx < 0 || dIdx < 0 {
		return
	}
	matchLen := min(tLen, dLen, len(r.req.PromptIDs)-1)
	if matchLen <= 0 {
		return
	}
	if err := s.se.target.copyPrefixLayers(tIdx, matchLen, r.slot, false); err != nil {
		return
	}
	if err := s.se.draft.copyPrefixLayers(dIdx, matchLen, r.slot, false); err != nil {
		return
	}
	r.prefillIdx = matchLen
	r.pos = matchLen
	r.prefixSaved = true
}

func (s *SpeculativeBatchScheduler) maybeSavePrefixes(active []*specSchedReq) {
	if s.se.target.prefixCache == nil || s.se.draft.prefixCache == nil {
		return
	}
	for _, r := range active {
		if r.prefixSaved || len(r.req.PromptIDs) < prefixCacheMinTok {
			continue
		}
		need := min(len(r.req.PromptIDs)-1, prefixCacheMaxTok)
		if r.prefillIdx >= need {
			pfx := r.req.PromptIDs[:len(r.req.PromptIDs)-1]
			s.se.target.storePrefix(pfx, r.slot)
			s.se.draft.storePrefix(pfx, r.slot)
			r.prefixSaved = true
		}
	}
}

func (s *SpeculativeBatchScheduler) pruneAndAdmit(active []*specSchedReq) ([]*specSchedReq, bool) {
	kept := active[:0]
	for _, r := range active {
		if r.ctx.Err() != nil {
			r.res.FinishReason = "cancelled"
			s.freeSlots = append(s.freeSlots, r.slot)
			s.finishReq(r, r.ctx.Err())
			continue
		}
		kept = append(kept, r)
	}
	active = kept

	s.mu.Lock()
	for len(active) == 0 && len(s.pending) == 0 && !s.closed {
		s.cond.Wait()
	}
	if s.closed && len(active) == 0 {
		for _, r := range s.pending {
			r.res.FinishReason = "cancelled"
			s.finishReq(r, fmt.Errorf("speculative scheduler closed"))
		}
		s.pending = nil
		s.mu.Unlock()
		return nil, true
	}
	var admitted []*specSchedReq
	for len(active)+len(admitted) < s.maxSlots && len(s.pending) > 0 {
		r := s.pending[0]
		s.pending[0] = nil
		s.pending = s.pending[1:]
		if r.ctx.Err() != nil {
			r.res.FinishReason = "cancelled"
			s.finishReq(r, r.ctx.Err())
			continue
		}
		n := len(s.freeSlots)
		r.slot = s.freeSlots[n-1]
		s.freeSlots = s.freeSlots[:n-1]
		r.tStart = time.Now()
		admitted = append(admitted, r)
	}
	s.mu.Unlock()
	for _, r := range admitted {
		s.initAdmitted(r)
	}
	return append(active, admitted...), false
}

func hasPendingPrefill(active []*specSchedReq) bool {
	for _, r := range active {
		if !r.inDecode {
			return true
		}
	}
	return false
}

func buildSpecPrefillChunk(active []*specSchedReq) (items []BatchItem, outIndices []int, outReqs []*specSchedReq) {
	budget := prefillMaxT
	outItems := make([]BatchItem, 0, len(active))
	outIndices = make([]int, 0, len(active))
	outReqs = make([]*specSchedReq, 0, len(active))
	for _, r := range active {
		if budget <= 0 || r.inDecode {
			continue
		}
		lastIdx := len(r.req.PromptIDs) - 1
		if r.prefillIdx == lastIdx {
			outIndices = append(outIndices, len(outItems))
			outItems = append(outItems, BatchItem{Token: r.req.PromptIDs[lastIdx], Pos: lastIdx, Slot: r.slot})
			outReqs = append(outReqs, r)
			r.prefillIdx = len(r.req.PromptIDs)
			budget--
		}
	}
	var prefixItems []BatchItem
	baseOff := len(outItems)
	for _, r := range active {
		if budget <= 0 || r.inDecode || r.prefillIdx >= len(r.req.PromptIDs) {
			continue
		}
		lastIdx := len(r.req.PromptIDs) - 1
		remTotal := len(r.req.PromptIDs) - r.prefillIdx
		if remTotal <= budget {
			for j := r.prefillIdx; j <= lastIdx; j++ {
				prefixItems = append(prefixItems, BatchItem{Token: r.req.PromptIDs[j], Pos: j, Slot: r.slot})
			}
			outIndices = append(outIndices, baseOff+len(prefixItems)-1)
			outReqs = append(outReqs, r)
			r.prefillIdx = len(r.req.PromptIDs)
			budget -= remTotal
			continue
		}
		take := min(budget, lastIdx-r.prefillIdx)
		for j := range take {
			prefixItems = append(prefixItems, BatchItem{Token: r.req.PromptIDs[r.prefillIdx+j], Pos: r.prefillIdx + j, Slot: r.slot})
		}
		r.prefillIdx += take
		r.pos = r.prefillIdx
		budget -= take
	}
	return append(outItems, prefixItems...), outIndices, outReqs
}

func (s *SpeculativeBatchScheduler) stepPrefillChunk(active []*specSchedReq) []*specSchedReq {
	items, outIndices, outReqs := buildSpecPrefillChunk(active)
	if len(items) == 0 {
		return active
	}
	if err := s.se.draft.ForwardPrefillRagged(items); err != nil {
		return s.failAll(active, err)
	}
	firstToks, err := s.se.target.ForwardMixedStepOut(items, outIndices)
	if err != nil {
		return s.failAll(active, err)
	}
	s.maybeSavePrefixes(active)

	doneSet := make(map[*specSchedReq]bool, len(outReqs))
	initK := min(5, max(1, s.se.target.MaxVerify-1))
	for i, r := range outReqs {
		r.inDecode = true
		r.pos = len(r.req.PromptIDs)
		r.res.PrefillMS = float64(time.Since(r.tStart).Microseconds()) / 1000.0
		r.res.TTFTMS = r.res.PrefillMS
		r.tDecode = time.Now()
		r.curK = initK
		r.draftSyncPending = false
		if !r.emit(firstToks[i]) {
			doneSet[r] = true
			s.freeSlots = append(s.freeSlots, r.slot)
			s.finishReq(r, nil)
			continue
		}
		r.curTok = firstToks[i]
	}
	if len(doneSet) == 0 {
		return active
	}
	kept := active[:0]
	for _, r := range active {
		if !doneSet[r] {
			kept = append(kept, r)
		}
	}
	return kept
}

func (s *SpeculativeBatchScheduler) syncDraftPending(active []*specSchedReq) error {
	var syncItems []BatchItem
	for _, r := range active {
		if r.draftSyncPending {
			syncItems = append(syncItems, BatchItem{Token: r.pendingDraftTok, Pos: r.pos - 1, Slot: r.slot})
		}
	}
	if len(syncItems) == 0 {
		return nil
	}
	if _, err := s.se.draft.ForwardBatchStepEx(syncItems, false, false); err != nil {
		return err
	}
	for _, r := range active {
		r.draftSyncPending = false
	}
	return nil
}

func (s *SpeculativeBatchScheduler) runBatchedDraft(active []*specSchedReq, kWant []int, maxRoundK int) error {
	for j := range maxRoundK {
		var draftItems []BatchItem
		var parts []*specSchedReq
		for i, r := range active {
			if j >= kWant[i] || r.wroteLast {
				continue
			}
			tok := r.curTok
			if j > 0 {
				tok = r.draftBuf[j-1]
			}
			draftItems = append(draftItems, BatchItem{Token: tok, Pos: r.pos + j, Slot: r.slot})
			parts = append(parts, r)
		}
		if len(draftItems) == 0 {
			return nil
		}
		draftNext, err := s.se.draft.ForwardBatchStepEx(draftItems, false, true)
		if err != nil {
			return err
		}
		for idx, r := range parts {
			if r.stops[draftNext[idx]] {
				r.wroteLast = true
				continue
			}
			r.draftBuf = append(r.draftBuf, draftNext[idx])
		}
	}
	return nil
}

func buildVerifyBatchItems(active []*specSchedReq) (items []BatchItem, offsets []int) {
	offsets = make([]int, len(active))
	for i, r := range active {
		offsets[i] = len(items)
		items = append(items, BatchItem{Token: r.curTok, Pos: r.pos, Slot: r.slot})
		for j, dTok := range r.draftBuf {
			items = append(items, BatchItem{Token: dTok, Pos: r.pos + 1 + j, Slot: r.slot})
		}
	}
	return items, offsets
}

func (s *SpeculativeBatchScheduler) acceptSlot(r *specSchedReq, vSlice []int32, maxKPerSlot int) (keep bool, err error) {
	k := len(r.draftBuf)
	accepted := 0
	for accepted < k && vSlice[accepted] == r.draftBuf[accepted] {
		accepted++
	}
	emitted := int64(0)
	for i := range accepted {
		emitted++
		if !r.emit(r.draftBuf[i]) {
			s.se.addStats(SpeculativeStats{Rounds: 1, DraftTokens: int64(k), AcceptedTokens: int64(accepted), EmittedTokens: emitted})
			return false, nil
		}
	}
	nextTok := vSlice[accepted]
	emitted++
	r.emit(nextTok)

	bonus := int64(0)
	if accepted == k {
		bonus = 1
	}
	s.se.addStats(SpeculativeStats{
		Rounds:         1,
		DraftTokens:    int64(k),
		AcceptedTokens: int64(accepted),
		BonusTokens:    bonus,
		EmittedTokens:  emitted,
	})
	if r.specDone {
		return false, nil
	}
	newPos := r.pos + accepted + 1
	if accepted < k {
		if err := s.se.target.RollbackKV(r.slot, newPos); err != nil {
			return false, err
		}
		if err := s.se.draft.RollbackKV(r.slot, newPos); err != nil {
			return false, err
		}
		r.draftSyncPending = false
	} else {
		switch {
		case r.wroteLast:
			r.draftSyncPending = false
		case k > 0:
			r.pendingDraftTok = r.draftBuf[k-1]
			r.draftSyncPending = true
		default:
			r.pendingDraftTok = r.curTok
			r.draftSyncPending = true
		}
	}
	r.pos = newPos
	r.curTok = nextTok
	r.curK = nextDraftK(r.curK, accepted, k, max(1, maxKPerSlot))
	return true, nil
}

func (s *SpeculativeBatchScheduler) stepSpecDecode(active []*specSchedReq) []*specSchedReq {
	if err := s.syncDraftPending(active); err != nil {
		return s.failAll(active, err)
	}
	b := len(active)
	maxCtx := s.MaxContext()
	maxKPerSlot := min(7, max(0, (s.se.target.MaxVerify-b)/b))
	kWant := make([]int, b)
	maxRoundK := 0
	for i, r := range active {
		rem := r.req.MaxTokens - len(r.res.Tokens)
		room := maxCtx - r.pos - 1
		kw := max(0, min(r.curK, rem-1, room, maxKPerSlot))
		kWant[i] = kw
		if kw > maxRoundK {
			maxRoundK = kw
		}
		r.draftBuf = r.draftBuf[:0]
		r.wroteLast = false
	}
	if err := s.runBatchedDraft(active, kWant, maxRoundK); err != nil {
		return s.failAll(active, err)
	}
	verifyItems, offsets := buildVerifyBatchItems(active)
	verifyOut, err := s.se.target.ForwardVerifyBatch(verifyItems, false)
	if err != nil {
		return s.failAll(active, err)
	}
	kept := active[:0]
	for i, r := range active {
		vSlice := verifyOut[offsets[i] : offsets[i]+len(r.draftBuf)+1]
		keep, err := s.acceptSlot(r, vSlice, maxKPerSlot)
		if err != nil {
			s.freeSlots = append(s.freeSlots, r.slot)
			s.finishReq(r, err)
			continue
		}
		if keep {
			kept = append(kept, r)
			continue
		}
		s.freeSlots = append(s.freeSlots, r.slot)
		s.finishReq(r, nil)
	}
	return kept
}

func (s *SpeculativeBatchScheduler) loop() {
	defer s.wg.Done()
	active := make([]*specSchedReq, 0, s.maxSlots)
	for {
		var stop bool
		active, stop = s.pruneAndAdmit(active)
		if stop {
			return
		}
		if len(active) == 0 {
			continue
		}
		if hasPendingPrefill(active) {
			active = s.stepPrefillChunk(active)
			continue
		}
		active = s.stepSpecDecode(active)
	}
}
