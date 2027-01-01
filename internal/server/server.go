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
	Tokenizer() *tokenizer.Tokenizer
	Generate(ctx context.Context, req engine.GenerateRequest) (*engine.GenerateResult, error)
}

type engineBackend struct {
	eng *engine.Engine
	ids []string
}

// NewEngineBackend wraps a live Vulkan Engine as a server Backend.
func NewEngineBackend(eng *engine.Engine, modelSize string) Backend {
	ids := []string{"plamo-3-translate"}
	if s := strings.TrimSpace(modelSize); s != "" {
		ids = append(ids, "plamo-3-translate-"+s)
	}
	return &engineBackend{eng: eng, ids: ids}
}

func (b *engineBackend) ModelIDs() []string              { return b.ids }
func (b *engineBackend) MaxContext() int                 { return b.eng.MaxCtx }
func (b *engineBackend) Tokenizer() *tokenizer.Tokenizer { return b.eng.Tokenizer }
func (b *engineBackend) Generate(ctx context.Context, req engine.GenerateRequest) (*engine.GenerateResult, error) {
	return b.eng.Generate(ctx, req)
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
	s := &Server{
		backend: b,
		mux:     http.NewServeMux(),
		gate:    make(chan struct{}, 1),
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
