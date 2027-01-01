package engine

import (
	"context"
	"fmt"
	"time"

	"github.com/sasasin/sokuyaku/internal/profile"
)

// GenerateRequest configures a single greedy generation call.
type GenerateRequest struct {
	PromptIDs    []int32
	MaxTokens    int
	StopTokenIDs map[int32]bool
	OnToken      func(tok int32) bool // returns false to stop early
	Profile      *profile.SessionProfile
}

// GenerateResult summarizes a completed generation call.
type GenerateResult struct {
	Tokens       []int32
	FinishReason string // "stop", "length", or "cancelled"
	PrefillMS    float64
	DecodeMS     float64
	TTFTMS       float64
}

func (e *Engine) defaultStopIDs() map[int32]bool {
	return map[int32]bool{
		e.Tokenizer.BOSID(): true,
		e.Tokenizer.EOTID(): true,
		e.Tokenizer.EOMID(): true,
	}
}

func recordGenProfile(p *profile.SessionProfile, promptLen int, res *GenerateResult) {
	if p == nil {
		return
	}
	p.Infer.Requests++
	p.Infer.PrefillTokens += int64(promptLen)
	p.Infer.PrefillMS += res.PrefillMS
	p.Infer.TTFTMS += res.TTFTMS
	p.Infer.DecodeTokens += int64(len(res.Tokens))
	p.Infer.DecodeSteps += int64(len(res.Tokens))
	p.Infer.DecodeMS += res.DecodeMS
	if p.Infer.MaxBatch < 1 {
		p.Infer.MaxBatch = 1
	}
	if res.FinishReason == "cancelled" {
		p.Infer.Cancelled++
	}
}

func (e *Engine) prefillPrompt(ctx context.Context, promptIDs []int32) (int32, error) {
	startPos := 0
	if e.prefixCache != nil {
		if idx, matchLen := e.matchPrefix(promptIDs); idx >= 0 {
			if err := e.copyPrefixLayers(idx, matchLen, 0, false); err != nil {
				return 0, err
			}
			startPos = matchLen
		}
	}
	suffix := promptIDs[startPos:]
	var nextTok int32
	var err error
	if e.HasCoopMat() && len(suffix) >= 2 {
		if ctx.Err() != nil {
			return 0, ctx.Err()
		}
		nextTok, err = e.ForwardPrefill(suffix, startPos, 0, false, true)
	} else {
		for i, tok := range suffix {
			if ctx.Err() != nil {
				return 0, ctx.Err()
			}
			nextTok, err = e.ForwardStepEx(tok, startPos+i, false, i == len(suffix)-1)
			if err != nil {
				return 0, err
			}
		}
	}
	if err != nil {
		return 0, err
	}
	if e.prefixCache != nil && startPos == 0 {
		e.storePrefix(promptIDs, 0)
	}
	return nextTok, nil
}

// Generate performs greedy decoding for req while honoring ctx cancellation between steps.
func (e *Engine) Generate(ctx context.Context, req GenerateRequest) (*GenerateResult, error) {
	if len(req.PromptIDs) == 0 {
		return nil, fmt.Errorf("prompt tokens must not be empty")
	}
	if req.MaxTokens <= 0 {
		req.MaxTokens = 512
	}
	if len(req.PromptIDs)+req.MaxTokens > e.MaxCtx {
		return nil, fmt.Errorf("prompt (%d) + max_tokens (%d) exceeds max context (%d)", len(req.PromptIDs), req.MaxTokens, e.MaxCtx)
	}
	stops := req.StopTokenIDs
	if stops == nil {
		stops = e.defaultStopIDs()
	}

	res := &GenerateResult{FinishReason: "length"}
	tStart := time.Now()
	nextTok, err := e.prefillPrompt(ctx, req.PromptIDs)
	if err != nil {
		if ctx.Err() != nil {
			res.FinishReason = "cancelled"
			recordGenProfile(req.Profile, len(req.PromptIDs), res)
		}
		return res, err
	}
	res.PrefillMS = float64(time.Since(tStart).Microseconds()) / 1000.0
	res.TTFTMS = res.PrefillMS

	tDec := time.Now()
	pos := len(req.PromptIDs)
	for range req.MaxTokens {
		if stops[nextTok] {
			res.FinishReason = "stop"
			break
		}
		res.Tokens = append(res.Tokens, nextTok)
		if req.OnToken != nil && !req.OnToken(nextTok) {
			res.FinishReason = "stop"
			break
		}
		if len(res.Tokens) == req.MaxTokens {
			break
		}
		if ctx.Err() != nil {
			res.FinishReason = "cancelled"
			break
		}
		nextTok, err = e.ForwardStep(nextTok, pos, false)
		if err != nil {
			return nil, err
		}
		pos++
	}
	res.DecodeMS = float64(time.Since(tDec).Microseconds()) / 1000.0
	recordGenProfile(req.Profile, len(req.PromptIDs), res)
	if res.FinishReason == "cancelled" {
		return res, ctx.Err()
	}
	return res, nil
}
