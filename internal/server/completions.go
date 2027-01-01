package server

import (
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"time"

	"github.com/sasasin/sokuyaku/internal/engine"
	"github.com/sasasin/sokuyaku/internal/pfml3"
	"github.com/sasasin/sokuyaku/internal/profile"
)

type completionRequest struct {
	Model       string          `json:"model"`
	Prompt      string          `json:"prompt"`
	MaxTokens   int             `json:"max_tokens"`
	Temperature *float64        `json:"temperature"`
	Stop        json.RawMessage `json:"stop"`
	Stream      bool            `json:"stream"`
}

func parseStopList(raw json.RawMessage) ([]string, error) {
	trimmed := strings.TrimSpace(string(raw))
	if trimmed == "" || trimmed == "null" {
		return pfml3.StopTokens, nil
	}
	var single string
	if err := json.Unmarshal(raw, &single); err == nil {
		if single == "" {
			return nil, nil
		}
		return []string{single}, nil
	}
	var list []string
	if err := json.Unmarshal(raw, &list); err != nil {
		return nil, fmt.Errorf("invalid stop field: %w", err)
	}
	out := make([]string, 0, len(list))
	for _, s := range list {
		if s != "" {
			out = append(out, s)
		}
	}
	return out, nil
}

type stopFilter struct {
	stops   []string
	maxLen  int
	pending string
	stopped bool
}

func newStopFilter(stops []string) *stopFilter {
	maxLen := 0
	for _, s := range stops {
		if len(s) > maxLen {
			maxLen = len(s)
		}
	}
	return &stopFilter{stops: stops, maxLen: maxLen}
}

func (f *stopFilter) push(chunk string) (emit string, hitStop bool) {
	if f.stopped || chunk == "" {
		return "", f.stopped
	}
	f.pending += chunk
	earliest := -1
	for _, s := range f.stops {
		if idx := strings.Index(f.pending, s); idx >= 0 && (earliest < 0 || idx < earliest) {
			earliest = idx
		}
	}
	if earliest >= 0 {
		emit = f.pending[:earliest]
		f.pending = ""
		f.stopped = true
		return emit, true
	}
	hold := f.maxLen - 1
	if hold <= 0 || len(f.pending) <= hold {
		if hold <= 0 {
			emit = f.pending
			f.pending = ""
			return emit, false
		}
		return "", false
	}
	cut := len(f.pending) - hold
	// Do not split a multi-byte UTF-8 rune.
	for cut > 0 && (f.pending[cut]&0xC0) == 0x80 {
		cut--
	}
	emit = f.pending[:cut]
	f.pending = f.pending[cut:]
	return emit, false
}

func (f *stopFilter) flush() string {
	if f.stopped || f.pending == "" {
		return ""
	}
	out := f.pending
	f.pending = ""
	return out
}

func writeSSEChunk(w http.ResponseWriter, flusher http.Flusher, payload any) float64 {
	t0 := time.Now()
	b, _ := json.Marshal(payload)
	_, _ = fmt.Fprintf(w, "data: %s\n\n", b)
	flusher.Flush()
	return float64(time.Since(t0).Microseconds()) / 1000.0
}

func makeCompletionChunk(id, model string, created int64, text string, finish any) map[string]any {
	return map[string]any{
		"id":      id,
		"object":  "text_completion",
		"created": created,
		"model":   model,
		"choices": []map[string]any{
			{
				"text":          text,
				"index":         0,
				"finish_reason": finish,
			},
		},
	}
}

func (s *Server) parseCompletionReq(w http.ResponseWriter, r *http.Request) (completionRequest, []string, bool) {
	var req completionRequest
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 4<<20)).Decode(&req); err != nil {
		writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", "invalid JSON request body")
		return req, nil, false
	}
	if req.Prompt == "" {
		writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", "prompt must not be empty")
		return req, nil, false
	}
	stops, err := parseStopList(req.Stop)
	if err != nil {
		writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", err.Error())
		return req, nil, false
	}
	if req.MaxTokens <= 0 {
		req.MaxTokens = 512
	}
	if req.Model == "" {
		if ids := s.backend.ModelIDs(); len(ids) > 0 {
			req.Model = ids[0]
		}
	}
	return req, stops, true
}

type completionCall struct {
	req       completionRequest
	stops     []string
	promptIDs []int32
	reqID     string
	created   int64
}

func (s *Server) handleCompletions(w http.ResponseWriter, r *http.Request) {
	req, stops, ok := s.parseCompletionReq(w, r)
	if !ok {
		return
	}
	s.recordServer(func(sp *profile.ServerProfile) { sp.Requests++ })

	release, waitMS, err := s.acquireSlot(r.Context())
	if err != nil {
		s.recordServer(func(sp *profile.ServerProfile) { sp.Cancelled++ })
		return
	}
	defer release()
	s.recordServer(func(sp *profile.ServerProfile) { sp.QueueWaitMS += waitMS })

	be, releaseBackend, err := s.acquireBackend(r.Context())
	if err != nil {
		if r.Context().Err() != nil {
			s.recordServer(func(sp *profile.ServerProfile) { sp.Cancelled++ })
			return
		}
		s.recordServer(func(sp *profile.ServerProfile) { sp.Errors++ })
		writeOpenAIError(w, http.StatusInternalServerError, "server_error", err.Error())
		return
	}
	defer releaseBackend()

	addBOS := !strings.HasPrefix(req.Prompt, pfml3.BOS)
	promptIDs := be.Tokenizer().Encode(req.Prompt, addBOS)
	if len(promptIDs)+req.MaxTokens > be.MaxContext() {
		writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", "prompt + max_tokens exceeds context length")
		return
	}

	call := completionCall{
		req:       req,
		stops:     stops,
		promptIDs: promptIDs,
		reqID:     s.nextReqID(),
		created:   time.Now().Unix(),
	}
	if req.Stream {
		s.runStreamCompletion(w, r, be, call)
		return
	}
	s.runJSONCompletion(w, r, be, call)
}

func (s *Server) runStreamCompletion(w http.ResponseWriter, r *http.Request, be Backend, call completionCall) {
	flusher, ok := w.(http.Flusher)
	if !ok {
		writeOpenAIError(w, http.StatusInternalServerError, "server_error", "streaming unsupported")
		return
	}
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.WriteHeader(http.StatusOK)

	decoder := be.Tokenizer().NewStreamDecoder(true)
	filter := newStopFilter(call.stops)
	var sseMS float64
	stopHit := false

	res, err := be.Generate(r.Context(), engine.GenerateRequest{
		PromptIDs: call.promptIDs,
		MaxTokens: call.req.MaxTokens,
		OnToken: func(tok int32) bool {
			piece := decoder.Push(tok)
			if piece == "" {
				return true
			}
			emit, hit := filter.push(piece)
			if emit != "" {
				sseMS += writeSSEChunk(w, flusher, makeCompletionChunk(call.reqID, call.req.Model, call.created, emit, nil))
			}
			if hit {
				stopHit = true
				return false
			}
			return true
		},
	})
	if err != nil {
		s.recordServer(func(sp *profile.ServerProfile) {
			if r.Context().Err() != nil {
				sp.Cancelled++
			} else {
				sp.Errors++
			}
			sp.SSEWriteMS += sseMS
		})
		return
	}
	if tail := decoder.Flush(); tail != "" && !stopHit {
		emit, hit := filter.push(tail)
		if emit != "" {
			sseMS += writeSSEChunk(w, flusher, makeCompletionChunk(call.reqID, call.req.Model, call.created, emit, nil))
		}
		if hit {
			stopHit = true
		}
	}
	if !stopHit {
		if rest := filter.flush(); rest != "" {
			sseMS += writeSSEChunk(w, flusher, makeCompletionChunk(call.reqID, call.req.Model, call.created, rest, nil))
		}
	}
	finish := res.FinishReason
	if stopHit {
		finish = "stop"
	}
	sseMS += writeSSEChunk(w, flusher, makeCompletionChunk(call.reqID, call.req.Model, call.created, "", finish))
	_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
	flusher.Flush()
	s.recordServer(func(sp *profile.ServerProfile) { sp.SSEWriteMS += sseMS })
}

func (s *Server) runJSONCompletion(w http.ResponseWriter, r *http.Request, be Backend, call completionCall) {
	decoder := be.Tokenizer().NewStreamDecoder(true)
	filter := newStopFilter(call.stops)
	var out strings.Builder
	stopHit := false

	res, err := be.Generate(r.Context(), engine.GenerateRequest{
		PromptIDs: call.promptIDs,
		MaxTokens: call.req.MaxTokens,
		OnToken: func(tok int32) bool {
			piece := decoder.Push(tok)
			if piece == "" {
				return true
			}
			emit, hit := filter.push(piece)
			out.WriteString(emit)
			if hit {
				stopHit = true
				return false
			}
			return true
		},
	})
	if err != nil {
		if r.Context().Err() != nil {
			s.recordServer(func(sp *profile.ServerProfile) { sp.Cancelled++ })
			return
		}
		s.recordServer(func(sp *profile.ServerProfile) { sp.Errors++ })
		writeOpenAIError(w, http.StatusInternalServerError, "server_error", err.Error())
		return
	}
	if tail := decoder.Flush(); tail != "" && !stopHit {
		emit, hit := filter.push(tail)
		out.WriteString(emit)
		if hit {
			stopHit = true
		}
	}
	if !stopHit {
		out.WriteString(filter.flush())
	}
	finish := res.FinishReason
	if stopHit {
		finish = "stop"
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"id":      call.reqID,
		"object":  "text_completion",
		"created": call.created,
		"model":   call.req.Model,
		"choices": []map[string]any{
			{
				"text":          out.String(),
				"index":         0,
				"finish_reason": finish,
			},
		},
		"usage": map[string]int{
			"prompt_tokens":     len(call.promptIDs),
			"completion_tokens": len(res.Tokens),
			"total_tokens":      len(call.promptIDs) + len(res.Tokens),
		},
	})
}
