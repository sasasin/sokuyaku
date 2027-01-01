package server

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/sasasin/sokuyaku/internal/engine"
	"github.com/sasasin/sokuyaku/internal/profile"
	"github.com/sasasin/sokuyaku/internal/tokenizer"
)

// Backend abstracts inference execution for unit tests and the Vulkan engine.
type Backend interface {
	ModelIDs() []string
	MaxContext() int
	MaxConcurrency() int
	Tokenizer() *tokenizer.Tokenizer
	Generate(ctx context.Context, req engine.GenerateRequest) (*engine.GenerateResult, error)
}

// ModelIDsForSize returns the static OpenAI-compatible model IDs for a model size.
func ModelIDsForSize(modelSize string) []string {
	ids := []string{"plamo-3-translate"}
	if s := strings.TrimSpace(modelSize); s != "" {
		ids = append(ids, "plamo-3-translate-"+s)
	}
	return ids
}

type backendLeaser interface {
	Acquire(ctx context.Context) (Backend, func(), error)
}

type schedulerBackend struct {
	sched *engine.BatchScheduler
	ids   []string
}

// NewSchedulerBackend wraps a continuous-batching BatchScheduler as a server Backend.
func NewSchedulerBackend(sched *engine.BatchScheduler, modelSize string) Backend {
	return &schedulerBackend{sched: sched, ids: ModelIDsForSize(modelSize)}
}

func (b *schedulerBackend) ModelIDs() []string              { return b.ids }
func (b *schedulerBackend) MaxContext() int                 { return b.sched.Engine().MaxCtx }
func (b *schedulerBackend) MaxConcurrency() int             { return b.sched.Engine().MaxBatch }
func (b *schedulerBackend) Tokenizer() *tokenizer.Tokenizer { return b.sched.Engine().Tokenizer }
func (b *schedulerBackend) Generate(ctx context.Context, req engine.GenerateRequest) (*engine.GenerateResult, error) {
	return b.sched.Generate(ctx, req)
}

type speculativeBackend struct {
	spec *engine.SpeculativeEngine
	ids  []string
}

// NewSpeculativeBackend wraps a SpeculativeEngine as a single-stream server Backend.
func NewSpeculativeBackend(spec *engine.SpeculativeEngine, modelSize string) Backend {
	return &speculativeBackend{spec: spec, ids: ModelIDsForSize(modelSize)}
}

func (b *speculativeBackend) ModelIDs() []string { return b.ids }
func (b *speculativeBackend) MaxContext() int {
	return min(b.spec.Target().MaxCtx, b.spec.Draft().MaxCtx)
}
func (b *speculativeBackend) MaxConcurrency() int             { return 1 }
func (b *speculativeBackend) Tokenizer() *tokenizer.Tokenizer { return b.spec.Target().Tokenizer }
func (b *speculativeBackend) Generate(ctx context.Context, req engine.GenerateRequest) (*engine.GenerateResult, error) {
	return b.spec.Generate(ctx, req)
}

type speculativeBatchBackend struct {
	sched *engine.SpeculativeBatchScheduler
	ids   []string
}

// NewSpeculativeBatchBackend wraps a SpeculativeBatchScheduler as a concurrent server Backend.
func NewSpeculativeBatchBackend(sched *engine.SpeculativeBatchScheduler, modelSize string) Backend {
	return &speculativeBatchBackend{sched: sched, ids: ModelIDsForSize(modelSize)}
}

func (b *speculativeBatchBackend) ModelIDs() []string  { return b.ids }
func (b *speculativeBatchBackend) MaxContext() int     { return b.sched.MaxContext() }
func (b *speculativeBatchBackend) MaxConcurrency() int { return b.sched.MaxBatch() }
func (b *speculativeBatchBackend) Tokenizer() *tokenizer.Tokenizer {
	return b.sched.Speculative().Target().Tokenizer
}
func (b *speculativeBatchBackend) Generate(ctx context.Context, req engine.GenerateRequest) (*engine.GenerateResult, error) {
	return b.sched.Generate(ctx, req)
}

// Server serves OpenAI-compatible raw /v1/completions and /v1/models for sakutto.
type Server struct {
	backend Backend
	mux     *http.ServeMux
	handler http.Handler
	gate    chan struct{}
	reqSeq  atomic.Uint64
	profMu  sync.Mutex
	prof    profile.SessionProfile
}

// New constructs a Server backed by b.
func New(b Backend) *Server {
	conc := max(1, b.MaxConcurrency())
	s := &Server{
		backend: b,
		mux:     http.NewServeMux(),
		gate:    make(chan struct{}, conc),
	}
	s.mux.HandleFunc("GET /health", s.handleHealth)
	s.mux.HandleFunc("GET /v1/models", s.handleModels)
	s.mux.HandleFunc("POST /v1/completions", s.handleCompletions)
	s.handler = withCORS(s.mux)
	return s
}

// ServeHTTP dispatches HTTP requests through CORS middleware.
func (s *Server) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	s.handler.ServeHTTP(w, r)
}

// ProfileSnapshot returns a copy of accumulated server/inference timings.
func (s *Server) ProfileSnapshot() profile.SessionProfile {
	s.profMu.Lock()
	defer s.profMu.Unlock()
	return s.prof
}

func (s *Server) recordServer(fn func(*profile.ServerProfile)) {
	s.profMu.Lock()
	fn(&s.prof.Server)
	s.profMu.Unlock()
}

func (s *Server) acquireBackend(ctx context.Context) (Backend, func(), error) {
	if leaser, ok := s.backend.(backendLeaser); ok {
		return leaser.Acquire(ctx)
	}
	return s.backend, func() {}, nil
}

func (s *Server) acquireSlot(ctx context.Context) (func(), float64, error) {
	t0 := time.Now()
	select {
	case s.gate <- struct{}{}:
		waitMS := float64(time.Since(t0).Microseconds()) / 1000.0
		return func() { <-s.gate }, waitMS, nil
	case <-ctx.Done():
		return nil, 0, ctx.Err()
	}
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func writeOpenAIError(w http.ResponseWriter, status int, errType, msg string) {
	writeJSON(w, status, map[string]any{
		"error": map[string]any{
			"message": msg,
			"type":    errType,
		},
	})
}

func (s *Server) handleHealth(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string]string{"status": "ok"})
}

func (s *Server) handleModels(w http.ResponseWriter, _ *http.Request) {
	ids := s.backend.ModelIDs()
	data := make([]map[string]any, 0, len(ids))
	for _, id := range ids {
		data = append(data, map[string]any{
			"id":       id,
			"object":   "model",
			"owned_by": "sokuyaku",
		})
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"object": "list",
		"data":   data,
	})
}

func (s *Server) nextReqID() string {
	return fmt.Sprintf("cmpl-%d", s.reqSeq.Add(1))
}
