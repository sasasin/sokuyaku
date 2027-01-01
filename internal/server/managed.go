package server

import (
	"context"
	"errors"
	"runtime"
	"runtime/debug"
	"slices"
	"sync"
	"time"

	"github.com/sasasin/sokuyaku/internal/engine"
	"github.com/sasasin/sokuyaku/internal/tokenizer"
)

// ManagedConfig configures on-demand loading and idle unloading for a server Backend.
type ManagedConfig struct {
	ModelIDs       []string
	MaxContext     int
	MaxConcurrency int
	LazyLoad       bool
	IdleUnload     time.Duration
	Load           func() (Backend, func(), error)
	OnUnload       func(idle time.Duration)
}

type loadCall struct {
	done chan struct{}
	err  error
}

// ManagedBackend wraps a Backend with opt-in lazy loading and idle unloading.
// Unloading releases the inner backend (Vulkan buffers, pipelines, GGUF mmap,
// scheduler, and tokenizer) and returns freed heap pages to the OS.
type ManagedBackend struct {
	cfg ManagedConfig

	mu         sync.Mutex
	cur        Backend
	cleanup    func()
	active     int
	gen        uint64
	loadCall   *loadCall
	unloading  bool
	unloadDone chan struct{}
	timer      *time.Timer
	closed     bool
	wg         sync.WaitGroup
}

// NewManagedBackend constructs a ManagedBackend. When cfg.LazyLoad is false,
// cfg.Load runs synchronously before returning.
func NewManagedBackend(cfg ManagedConfig) (*ManagedBackend, error) {
	if cfg.Load == nil {
		return nil, errors.New("managed backend Load function must not be nil")
	}
	cfg.MaxConcurrency = max(1, cfg.MaxConcurrency)
	cfg.ModelIDs = slices.Clone(cfg.ModelIDs)

	m := &ManagedBackend{cfg: cfg}
	if !cfg.LazyLoad {
		be, cleanup, err := cfg.Load()
		if err != nil {
			return nil, err
		}
		m.mu.Lock()
		m.cur = be
		m.cleanup = cleanup
		m.gen = 1
		m.armTimerLocked()
		m.mu.Unlock()
	}
	return m, nil
}

// ModelIDs returns the static model ID list without triggering a load.
func (m *ManagedBackend) ModelIDs() []string { return slices.Clone(m.cfg.ModelIDs) }

// MaxContext returns the configured maximum context length without triggering a load.
func (m *ManagedBackend) MaxContext() int { return m.cfg.MaxContext }

// MaxConcurrency returns the configured maximum concurrency without triggering a load.
func (m *ManagedBackend) MaxConcurrency() int { return m.cfg.MaxConcurrency }

// Loaded reports whether the underlying backend is currently resident.
func (m *ManagedBackend) Loaded() bool {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.cur != nil
}

// Tokenizer returns the loaded backend's tokenizer, or nil while unloaded.
func (m *ManagedBackend) Tokenizer() *tokenizer.Tokenizer {
	m.mu.Lock()
	be := m.cur
	m.mu.Unlock()
	if be == nil {
		return nil
	}
	return be.Tokenizer()
}

// Generate acquires a loaded backend lease, executes req, and releases the lease.
func (m *ManagedBackend) Generate(ctx context.Context, req engine.GenerateRequest) (*engine.GenerateResult, error) {
	be, release, err := m.Acquire(ctx)
	if err != nil {
		return nil, err
	}
	defer release()
	return be.Generate(ctx, req)
}

func waitForLoad(ctx context.Context, call *loadCall) error {
	select {
	case <-call.done:
		return call.err
	case <-ctx.Done():
		return ctx.Err()
	}
}

// Acquire returns a pinned loaded backend and a release callback that prevents
// idle unloading while held. Concurrent callers share a single load, and any
// reload waits until an in-progress unload finishes.
func (m *ManagedBackend) Acquire(ctx context.Context) (Backend, func(), error) {
	for {
		m.mu.Lock()
		if m.closed {
			m.mu.Unlock()
			return nil, nil, errors.New("backend closed")
		}
		if m.unloading {
			done := m.unloadDone
			m.mu.Unlock()
			select {
			case <-done:
				continue
			case <-ctx.Done():
				return nil, nil, ctx.Err()
			}
		}
		if m.cur != nil {
			m.stopTimerLocked()
			m.active++
			be := m.cur
			m.mu.Unlock()
			return be, m.makeRelease(), nil
		}
		call := m.loadCall
		if call == nil {
			call = m.startLoadLocked()
		}
		m.mu.Unlock()
		if err := waitForLoad(ctx, call); err != nil {
			return nil, nil, err
		}
	}
}

func (m *ManagedBackend) startLoadLocked() *loadCall {
	call := &loadCall{done: make(chan struct{})}
	m.loadCall = call
	m.wg.Add(1)
	go func() {
		defer m.wg.Done()
		be, cleanup, err := m.cfg.Load()
		m.mu.Lock()
		call.err = err
		m.loadCall = nil
		if err != nil {
			m.mu.Unlock()
			close(call.done)
			return
		}
		if m.closed {
			m.mu.Unlock()
			close(call.done)
			releaseResources(cleanup)
			return
		}
		m.cur = be
		m.cleanup = cleanup
		m.gen++
		if m.active == 0 {
			m.armTimerLocked()
		}
		m.mu.Unlock()
		close(call.done)
	}()
	return call
}

func (m *ManagedBackend) makeRelease() func() {
	var once sync.Once
	return func() {
		once.Do(func() {
			m.mu.Lock()
			m.active--
			if m.active == 0 && !m.closed && m.cur != nil {
				m.armTimerLocked()
			}
			m.mu.Unlock()
		})
	}
}

func (m *ManagedBackend) armTimerLocked() {
	m.stopTimerLocked()
	if m.cfg.IdleUnload <= 0 || m.closed || m.cur == nil || m.active > 0 {
		return
	}
	gen := m.gen
	m.timer = time.AfterFunc(m.cfg.IdleUnload, func() {
		m.unloadIfIdle(gen)
	})
}

func (m *ManagedBackend) stopTimerLocked() {
	if m.timer != nil {
		m.timer.Stop()
		m.timer = nil
	}
}

func (m *ManagedBackend) unloadIfIdle(expectedGen uint64) {
	m.mu.Lock()
	if m.closed || m.cur == nil || m.active > 0 || m.loadCall != nil || m.unloading || m.gen != expectedGen {
		m.mu.Unlock()
		return
	}
	cleanup := m.cleanup
	m.cur = nil
	m.cleanup = nil
	m.stopTimerLocked()
	m.unloading = true
	done := make(chan struct{})
	m.unloadDone = done
	m.wg.Add(1)
	m.mu.Unlock()

	if m.cfg.OnUnload != nil {
		m.cfg.OnUnload(m.cfg.IdleUnload)
	}
	releaseResources(cleanup)

	m.mu.Lock()
	m.unloading = false
	m.unloadDone = nil
	m.mu.Unlock()
	close(done)
	m.wg.Done()
}

// Close shuts down the managed backend, waits for any in-flight load or unload
// goroutine to complete, and releases the active backend resources if present.
func (m *ManagedBackend) Close() {
	m.mu.Lock()
	if m.closed {
		m.mu.Unlock()
		return
	}
	m.closed = true
	m.stopTimerLocked()
	cleanup := m.cleanup
	m.cur = nil
	m.cleanup = nil
	m.mu.Unlock()

	m.wg.Wait()
	if cleanup != nil {
		cleanup()
	}
}

func releaseResources(cleanup func()) {
	if cleanup != nil {
		cleanup()
	}
	runtime.GC()
	debug.FreeOSMemory()
}
