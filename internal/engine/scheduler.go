package engine

import (
	"context"
	"fmt"
	"sync"
	"time"
)

type schedOutcome struct {
	idx int
	res *GenerateResult
	err error
}

type schedReq struct {
	idx         int
	ctx         context.Context
	req         GenerateRequest
	stops       map[int32]bool
	slot        int
	prefillIdx  int
	pos         int
	nextTok     int32
	inDecode    bool
	prefixSaved bool
	res         *GenerateResult
	tStart      time.Time
	tDecode     time.Time
	done        chan schedOutcome
}

// BatchScheduler multiplexes concurrent Generate calls onto a single Engine using
// continuous batching across up to eng.MaxBatch KV slots.
type BatchScheduler struct {
	eng       *Engine
	mu        sync.Mutex
	cond      *sync.Cond
	pending   []*schedReq
	freeSlots []int
	closed    bool
	wg        sync.WaitGroup
}

// NewBatchScheduler starts a continuous-batching scheduler loop owning GPU dispatch on eng.
func NewBatchScheduler(eng *Engine) *BatchScheduler {
	slots := make([]int, eng.MaxBatch)
	for i := range eng.MaxBatch {
		slots[i] = eng.MaxBatch - 1 - i // pop yields 0, 1, 2, ...
	}
	s := &BatchScheduler{
		eng:       eng,
		freeSlots: slots,
	}
	s.cond = sync.NewCond(&s.mu)
	s.wg.Add(1)
	go s.loop()
	return s
}

// Engine returns the underlying Engine managed by this scheduler.
func (s *BatchScheduler) Engine() *Engine { return s.eng }

// Close stops the scheduler loop and waits for its goroutine to exit.
func (s *BatchScheduler) Close() {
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

// Generate enqueues req and waits for completion or ctx cancellation.
func (s *BatchScheduler) Generate(ctx context.Context, req GenerateRequest) (*GenerateResult, error) {
	if len(req.PromptIDs) == 0 {
		return nil, fmt.Errorf("prompt tokens must not be empty")
	}
	if req.MaxTokens <= 0 {
		req.MaxTokens = 512
	}
	if len(req.PromptIDs)+req.MaxTokens > s.eng.MaxCtx {
		return nil, fmt.Errorf("prompt (%d) + max_tokens (%d) exceeds max context (%d)", len(req.PromptIDs), req.MaxTokens, s.eng.MaxCtx)
	}
	stops := req.StopTokenIDs
	if stops == nil {
		stops = s.eng.defaultStopIDs()
	}
	sr := &schedReq{
		ctx:   ctx,
		req:   req,
		stops: stops,
		res:   &GenerateResult{FinishReason: "length"},
		done:  make(chan schedOutcome, 1),
	}

	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return nil, fmt.Errorf("scheduler closed")
	}
	s.pending = append(s.pending, sr)
	s.cond.Signal()
	s.mu.Unlock()

	out := <-sr.done
	return out.res, out.err
}

// GenerateAll enqueues reqs atomically in one lock acquisition so Wave 1 fills all
// available batch slots together and refills stay bubble-free.
func (s *BatchScheduler) GenerateAll(ctx context.Context, reqs []GenerateRequest) ([]*GenerateResult, error) {
	if len(reqs) == 0 {
		return nil, nil
	}
	srs := make([]*schedReq, len(reqs))
	runCtx, cancel := context.WithCancel(ctx)
	defer cancel()
	done := make(chan schedOutcome, len(reqs))

	for i, req := range reqs {
		if len(req.PromptIDs) == 0 {
			return nil, fmt.Errorf("prompt[%d] tokens must not be empty", i)
		}
		if req.MaxTokens <= 0 {
			req.MaxTokens = 512
		}
		if len(req.PromptIDs)+req.MaxTokens > s.eng.MaxCtx {
			return nil, fmt.Errorf("prompt[%d] (%d) + max_tokens (%d) exceeds max context (%d)", i, len(req.PromptIDs), req.MaxTokens, s.eng.MaxCtx)
		}
		stops := req.StopTokenIDs
		if stops == nil {
			stops = s.eng.defaultStopIDs()
		}
		srs[i] = &schedReq{
			idx:   i,
			ctx:   runCtx,
			req:   req,
			stops: stops,
			res:   &GenerateResult{FinishReason: "length"},
			done:  done,
		}
	}

	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return nil, fmt.Errorf("scheduler closed")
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

func (s *BatchScheduler) finishReq(r *schedReq, err error) {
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

func (s *BatchScheduler) initAdmitted(r *schedReq) {
	r.prefillIdx = 0
	r.pos = 0
	r.prefixSaved = false
	if len(r.req.PromptIDs) < 2 || s.eng.prefixCache == nil {
		return
	}
	if idx, matchLen := s.eng.matchPrefix(r.req.PromptIDs); idx >= 0 {
		if err := s.eng.copyPrefixLayers(idx, matchLen, r.slot, false); err == nil {
			r.prefillIdx = min(matchLen, len(r.req.PromptIDs)-1)
			r.pos = r.prefillIdx
			r.prefixSaved = true
		}
	}
}

func popMinSlot(free []int) (int, []int) {
	minIdx := 0
	for i := 1; i < len(free); i++ {
		if free[i] < free[minIdx] {
			minIdx = i
		}
	}
	slot := free[minIdx]
	last := len(free) - 1
	free[minIdx] = free[last]
	return slot, free[:last]
}

func (s *BatchScheduler) pruneAndAdmit(active []*schedReq) ([]*schedReq, bool) {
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
			s.finishReq(r, fmt.Errorf("scheduler closed"))
		}
		s.pending = nil
		s.mu.Unlock()
		return nil, true
	}
	var admitted []*schedReq
	for len(active)+len(admitted) < s.eng.MaxBatch && len(s.pending) > 0 {
		r := s.pending[0]
		s.pending[0] = nil
		s.pending = s.pending[1:]
		if r.ctx.Err() != nil {
			r.res.FinishReason = "cancelled"
			s.finishReq(r, r.ctx.Err())
			continue
		}
		r.slot, s.freeSlots = popMinSlot(s.freeSlots)
		r.tStart = time.Now()
		admitted = append(admitted, r)
	}
	s.mu.Unlock()
	for _, r := range admitted {
		s.initAdmitted(r)
	}
	return append(active, admitted...), false
}

func (s *BatchScheduler) hasPendingPrefix(active []*schedReq) bool {
	for _, r := range active {
		if !r.inDecode && r.prefillIdx < len(r.req.PromptIDs)-1 {
			return true
		}
	}
	return false
}

func (s *BatchScheduler) failAll(active []*schedReq, err error) []*schedReq {
	for _, r := range active {
		s.freeSlots = append(s.freeSlots, r.slot)
		s.finishReq(r, err)
	}
	return active[:0]
}

func (s *BatchScheduler) maybeSavePrefixes(active []*schedReq) {
	if s.eng.prefixCache == nil {
		return
	}
	for _, r := range active {
		if r.prefixSaved || len(r.req.PromptIDs) < prefixCacheMinTok {
			continue
		}
		need := min(len(r.req.PromptIDs)-1, prefixCacheMaxTok)
		if r.prefillIdx >= need {
			s.eng.storePrefix(r.req.PromptIDs[:len(r.req.PromptIDs)-1], r.slot)
			r.prefixSaved = true
		}
	}
}

func (s *BatchScheduler) buildMixedChunk(active []*schedReq) (allItems []BatchItem, outIndices []int, outReqs []*schedReq, inOut map[*schedReq]bool) {
	budget := prefillMaxT
	outItems := make([]BatchItem, 0, len(active))
	outIndices = make([]int, 0, len(active))
	outReqs = make([]*schedReq, 0, len(active))
	inOut = make(map[*schedReq]bool, len(active))
	for _, r := range active {
		if r.inDecode {
			outIndices = append(outIndices, len(outItems))
			outItems = append(outItems, BatchItem{Token: r.nextTok, Pos: r.pos, Slot: r.slot})
			outReqs = append(outReqs, r)
			inOut[r] = true
			budget--
			continue
		}
		if r.prefillIdx == len(r.req.PromptIDs)-1 {
			outIndices = append(outIndices, len(outItems))
			outItems = append(outItems, BatchItem{Token: r.req.PromptIDs[r.prefillIdx], Pos: r.pos, Slot: r.slot})
			outReqs = append(outReqs, r)
			inOut[r] = true
			budget--
		}
	}

	var prefixItems []BatchItem
	baseOff := len(outItems)
	for _, r := range active {
		if budget <= 0 || r.inDecode || r.prefillIdx >= len(r.req.PromptIDs)-1 {
			continue
		}
		lastIdx := len(r.req.PromptIDs) - 1
		remTotal := len(r.req.PromptIDs) - r.prefillIdx
		if remTotal <= budget {
			// Keep the entire remaining prompt contiguous so FlashAttention covers the full span.
			for j := r.prefillIdx; j <= lastIdx; j++ {
				prefixItems = append(prefixItems, BatchItem{Token: r.req.PromptIDs[j], Pos: j, Slot: r.slot})
			}
			outIndices = append(outIndices, baseOff+len(prefixItems)-1)
			outReqs = append(outReqs, r)
			inOut[r] = true
			r.prefillIdx = lastIdx
			r.pos = lastIdx
			budget -= remTotal
			continue
		}
		take := min(budget, lastIdx-r.prefillIdx)
		for j := range take {
			prefixItems = append(prefixItems, BatchItem{Token: r.req.PromptIDs[r.prefillIdx+j], Pos: r.prefillIdx + j, Slot: r.slot})
		}
		r.prefillIdx += take
		r.pos += take
		budget -= take
	}
	return append(outItems, prefixItems...), outIndices, outReqs, inOut
}

func (s *BatchScheduler) stepMixedChunk(active []*schedReq) []*schedReq {
	allItems, outIndices, outReqs, inOut := s.buildMixedChunk(active)
	nextToks, err := s.eng.ForwardMixedStepOut(allItems, outIndices)
	if err != nil {
		return s.failAll(active, err)
	}
	s.maybeSavePrefixes(active)

	kept := active[:0]
	for _, r := range active {
		if !inOut[r] {
			kept = append(kept, r)
		}
	}
	for i, r := range outReqs {
		if s.advanceReq(r, nextToks[i]) {
			kept = append(kept, r)
			continue
		}
		s.freeSlots = append(s.freeSlots, r.slot)
		s.finishReq(r, nil)
	}
	return kept
}

func (s *BatchScheduler) stepBatch(active []*schedReq, items []BatchItem) []*schedReq {
	items = items[:len(active)]
	needArgmax := false
	for i, r := range active {
		tok := r.nextTok
		if !r.inDecode {
			tok = r.req.PromptIDs[r.prefillIdx]
			if r.prefillIdx+1 == len(r.req.PromptIDs) {
				needArgmax = true
			}
		} else {
			needArgmax = true
		}
		items[i] = BatchItem{Token: tok, Pos: r.pos, Slot: r.slot}
	}
	nextToks, err := s.eng.ForwardBatchStepEx(items, false, needArgmax)
	if err != nil {
		return s.failAll(active, err)
	}
	kept := active[:0]
	for i, r := range active {
		if s.advanceReq(r, nextToks[i]) {
			kept = append(kept, r)
			continue
		}
		s.freeSlots = append(s.freeSlots, r.slot)
		s.finishReq(r, nil)
	}
	return kept
}

func (s *BatchScheduler) advanceReq(r *schedReq, tok int32) bool {
	r.pos++
	if !r.inDecode {
		r.prefillIdx++
		if r.prefillIdx < len(r.req.PromptIDs) {
			return true
		}
		r.inDecode = true
		r.res.PrefillMS = float64(time.Since(r.tStart).Microseconds()) / 1000.0
		r.res.TTFTMS = r.res.PrefillMS
		r.tDecode = time.Now()
	}
	if r.stops[tok] {
		r.res.FinishReason = "stop"
		return false
	}
	r.res.Tokens = append(r.res.Tokens, tok)
	if r.req.OnToken != nil && !r.req.OnToken(tok) {
		r.res.FinishReason = "stop"
		return false
	}
	if len(r.res.Tokens) == r.req.MaxTokens {
		return false
	}
	r.nextTok = tok
	return true
}

func (s *BatchScheduler) loop() {
	defer s.wg.Done()
	active := make([]*schedReq, 0, s.eng.MaxBatch)
	items := make([]BatchItem, 0, s.eng.MaxBatch)

	for {
		var stop bool
		active, stop = s.pruneAndAdmit(active)
		if stop {
			return
		}
		if len(active) == 0 {
			continue
		}
		if s.eng.HasCoopMat() && s.hasPendingPrefix(active) {
			active = s.stepMixedChunk(active)
			continue
		}
		active = s.stepBatch(active, items)
	}
}
