package server

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/sasasin/sokuyaku/internal/benchdata"
	"github.com/sasasin/sokuyaku/internal/engine"
	"github.com/sasasin/sokuyaku/internal/modelpath"
	"github.com/sasasin/sokuyaku/internal/tokenizer"
)

type hookMockBackend struct {
	tok     *tokenizer.Tokenizer
	ids     []string
	outputs []int32
	finish  string
	onGen   func(ctx context.Context) error
}

func (m *hookMockBackend) ModelIDs() []string              { return m.ids }
func (m *hookMockBackend) MaxContext() int                 { return 4096 }
func (m *hookMockBackend) MaxConcurrency() int             { return 8 }
func (m *hookMockBackend) Tokenizer() *tokenizer.Tokenizer { return m.tok }
func (m *hookMockBackend) Generate(ctx context.Context, req engine.GenerateRequest) (*engine.GenerateResult, error) {
	if m.onGen != nil {
		if err := m.onGen(ctx); err != nil {
			return &engine.GenerateResult{FinishReason: "cancelled"}, err
		}
	}
	res := &engine.GenerateResult{FinishReason: m.finish}
	for _, id := range m.outputs {
		res.Tokens = append(res.Tokens, id)
		if req.OnToken != nil && !req.OnToken(id) {
			res.FinishReason = "stop"
			break
		}
	}
	return res, nil
}

func waitUntil(t *testing.T, timeout time.Duration, desc string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		if cond() {
			return
		}
		time.Sleep(5 * time.Millisecond)
	}
	t.Fatalf("timed out after %v waiting for: %s", timeout, desc)
}

func httpGetJSON(t *testing.T, url string, out any) int {
	t.Helper()
	req, err := http.NewRequestWithContext(context.Background(), http.MethodGet, url, nil)
	if err != nil {
		t.Fatal(err)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = resp.Body.Close() }()
	if out != nil {
		if err := json.NewDecoder(resp.Body).Decode(out); err != nil {
			t.Fatalf("decode GET %s: %v", url, err)
		}
	}
	return resp.StatusCode
}

func httpPostRaw(url, body string) (int, error) {
	req, err := http.NewRequestWithContext(context.Background(), http.MethodPost, url+"/v1/completions", bytes.NewBufferString(body))
	if err != nil {
		return 0, err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return 0, err
	}
	_, _ = io.Copy(io.Discard, resp.Body)
	_ = resp.Body.Close()
	return resp.StatusCode, nil
}

func TestManagedBackendLazyLoadAndStaticEndpoints(t *testing.T) {
	tok := newMockTokenizer(t)
	outIDs := tok.Encode("こんにちは", false)
	var loads, cleanups atomic.Int32

	mb, err := NewManagedBackend(ManagedConfig{
		ModelIDs:       ModelIDsForSize("8b"),
		MaxContext:     4096,
		MaxConcurrency: 4,
		LazyLoad:       true,
		Load: func() (Backend, func(), error) {
			loads.Add(1)
			be := &hookMockBackend{tok: tok, ids: ModelIDsForSize("8b"), outputs: outIDs, finish: "stop"}
			return be, func() { cleanups.Add(1) }, nil
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	ts := httptest.NewServer(New(mb))
	defer ts.Close()

	var health map[string]string
	if status := httpGetJSON(t, ts.URL+"/health", &health); status != http.StatusOK || len(health) != 1 || health["status"] != "ok" {
		t.Fatalf("/health = (%d, %v), want (200, {status:ok})", status, health)
	}
	var models struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	if status := httpGetJSON(t, ts.URL+"/v1/models", &models); status != http.StatusOK ||
		len(models.Data) != 2 || models.Data[0].ID != "plamo-3-translate" || models.Data[1].ID != "plamo-3-translate-8b" {
		t.Fatalf("/v1/models = (%d, %+v)", status, models.Data)
	}
	for _, bad := range []string{`{bad`, `{"prompt":""}`, `{"prompt":"Hi","stop":123}`} {
		status, err := httpPostRaw(ts.URL, bad)
		if err != nil || status != http.StatusBadRequest {
			t.Fatalf("bad body %s -> (%d, %v), want 400", bad, status, err)
		}
	}
	if loads.Load() != 0 || mb.Loaded() || mb.Tokenizer() != nil {
		t.Fatalf("expected unloaded state before valid request: loads=%d loaded=%v", loads.Load(), mb.Loaded())
	}

	txt, fin := postCompletion(t, ts.URL, "Hi", false)
	if txt != "こんにちは" || fin != "stop" || loads.Load() != 1 || !mb.Loaded() {
		t.Fatalf("first JSON completion: text=%q fin=%q loads=%d loaded=%v", txt, fin, loads.Load(), mb.Loaded())
	}
	txt, fin = postCompletion(t, ts.URL, "Hi", true)
	if txt != "こんにちは" || fin != "stop" || loads.Load() != 1 {
		t.Fatalf("second SSE completion: text=%q fin=%q loads=%d", txt, fin, loads.Load())
	}

	mb.Close()
	mb.Close()
	if cleanups.Load() != 1 || mb.Loaded() {
		t.Fatalf("after double Close: cleanups=%d loaded=%v", cleanups.Load(), mb.Loaded())
	}
}

func TestManagedBackendIdleUnloadOnly(t *testing.T) {
	tok := newMockTokenizer(t)
	outIDs := tok.Encode("こんにちは", false)
	var loads, cleanups, unloads atomic.Int32

	mb, err := NewManagedBackend(ManagedConfig{
		ModelIDs:       ModelIDsForSize("0.8b"),
		MaxContext:     4096,
		MaxConcurrency: 2,
		LazyLoad:       false,
		IdleUnload:     60 * time.Millisecond,
		Load: func() (Backend, func(), error) {
			loads.Add(1)
			be := &hookMockBackend{tok: tok, ids: ModelIDsForSize("0.8b"), outputs: outIDs, finish: "stop"}
			return be, func() { cleanups.Add(1) }, nil
		},
		OnUnload: func(time.Duration) { unloads.Add(1) },
	})
	if err != nil {
		t.Fatal(err)
	}
	defer mb.Close()
	if loads.Load() != 1 || !mb.Loaded() {
		t.Fatalf("expected eager load: loads=%d loaded=%v", loads.Load(), mb.Loaded())
	}

	waitUntil(t, 2*time.Second, "first idle unload", func() bool {
		return !mb.Loaded() && cleanups.Load() == 1 && unloads.Load() == 1
	})

	ts := httptest.NewServer(New(mb))
	defer ts.Close()
	if txt, fin := postCompletion(t, ts.URL, "Hi", false); txt != "こんにちは" || fin != "stop" {
		t.Fatalf("reload completion: text=%q fin=%q", txt, fin)
	}
	if loads.Load() != 2 || !mb.Loaded() {
		t.Fatalf("expected reload: loads=%d loaded=%v", loads.Load(), mb.Loaded())
	}
	waitUntil(t, 2*time.Second, "second idle unload", func() bool {
		return !mb.Loaded() && cleanups.Load() == 2 && unloads.Load() == 2
	})
}

func TestManagedBackendLazyAndIdleCycle(t *testing.T) {
	tok := newMockTokenizer(t)
	outIDs := tok.Encode("こんにちは", false)
	var loads, cleanups atomic.Int32

	mb, err := NewManagedBackend(ManagedConfig{
		ModelIDs:       ModelIDsForSize("2b"),
		MaxContext:     4096,
		MaxConcurrency: 2,
		LazyLoad:       true,
		IdleUnload:     60 * time.Millisecond,
		Load: func() (Backend, func(), error) {
			loads.Add(1)
			be := &hookMockBackend{tok: tok, ids: ModelIDsForSize("2b"), outputs: outIDs, finish: "stop"}
			return be, func() { cleanups.Add(1) }, nil
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	defer mb.Close()
	ts := httptest.NewServer(New(mb))
	defer ts.Close()

	if loads.Load() != 0 || mb.Loaded() {
		t.Fatalf("expected lazy start: loads=%d loaded=%v", loads.Load(), mb.Loaded())
	}
	if txt, _ := postCompletion(t, ts.URL, "Hi", false); txt != "こんにちは" || loads.Load() != 1 {
		t.Fatalf("first request: txt=%q loads=%d", txt, loads.Load())
	}
	waitUntil(t, 2*time.Second, "idle unload", func() bool {
		return !mb.Loaded() && cleanups.Load() == 1
	})

	var health map[string]string
	if status := httpGetJSON(t, ts.URL+"/health", &health); status != http.StatusOK || mb.Loaded() || loads.Load() != 1 {
		t.Fatalf("/health after unload triggered load: status=%d loaded=%v loads=%d", status, mb.Loaded(), loads.Load())
	}
	if txt, _ := postCompletion(t, ts.URL, "Hi", true); txt != "こんにちは" || loads.Load() != 2 {
		t.Fatalf("reload request: txt=%q loads=%d", txt, loads.Load())
	}
}

func TestManagedBackendConcurrentSingleLoad(t *testing.T) {
	tok := newMockTokenizer(t)
	outIDs := tok.Encode("こんにちは", false)
	var loads atomic.Int32

	mb, err := NewManagedBackend(ManagedConfig{
		ModelIDs:       ModelIDsForSize("0.8b"),
		MaxContext:     4096,
		MaxConcurrency: 8,
		LazyLoad:       true,
		Load: func() (Backend, func(), error) {
			loads.Add(1)
			time.Sleep(40 * time.Millisecond)
			be := &hookMockBackend{tok: tok, ids: ModelIDsForSize("0.8b"), outputs: outIDs, finish: "stop"}
			return be, func() {}, nil
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	defer mb.Close()
	ts := httptest.NewServer(New(mb))
	defer ts.Close()

	const n = 8
	errs := make([]error, n)
	var wg sync.WaitGroup
	wg.Add(n)
	for i := range n {
		go func(idx int) {
			defer wg.Done()
			payload, _ := json.Marshal(map[string]any{"prompt": "Hi", "max_tokens": 16})
			status, err := httpPostRaw(ts.URL, string(payload))
			if err != nil {
				errs[idx] = err
			} else if status != http.StatusOK {
				errs[idx] = errors.New(http.StatusText(status))
			}
		}(i)
	}
	wg.Wait()
	for i, err := range errs {
		if err != nil {
			t.Fatalf("req %d failed: %v", i, err)
		}
	}
	if loads.Load() != 1 {
		t.Fatalf("expected 1 load for %d concurrent requests, got %d", n, loads.Load())
	}
}

func TestManagedBackendNoUnloadWhileInFlight(t *testing.T) {
	tok := newMockTokenizer(t)
	outIDs := tok.Encode("こんにちは", false)
	var cleanups atomic.Int32
	inGen := make(chan struct{})
	releaseGen := make(chan struct{})

	mb, err := NewManagedBackend(ManagedConfig{
		ModelIDs:       ModelIDsForSize("0.8b"),
		MaxContext:     4096,
		MaxConcurrency: 2,
		LazyLoad:       true,
		IdleUnload:     50 * time.Millisecond,
		Load: func() (Backend, func(), error) {
			be := &hookMockBackend{
				tok:     tok,
				ids:     ModelIDsForSize("0.8b"),
				outputs: outIDs,
				finish:  "stop",
				onGen: func(context.Context) error {
					close(inGen)
					<-releaseGen
					return nil
				},
			}
			return be, func() { cleanups.Add(1) }, nil
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	defer mb.Close()
	ts := httptest.NewServer(New(mb))
	defer ts.Close()

	done := make(chan error, 1)
	go func() {
		status, err := httpPostRaw(ts.URL, `{"prompt":"Hi","max_tokens":16}`)
		if err != nil {
			done <- err
			return
		}
		if status != http.StatusOK {
			done <- errors.New(http.StatusText(status))
			return
		}
		done <- nil
	}()

	<-inGen
	time.Sleep(120 * time.Millisecond)
	if !mb.Loaded() || cleanups.Load() != 0 {
		close(releaseGen)
		t.Fatalf("unloaded while request was in flight: loaded=%v cleanups=%d", mb.Loaded(), cleanups.Load())
	}
	close(releaseGen)
	if err := <-done; err != nil {
		t.Fatal(err)
	}
	waitUntil(t, 2*time.Second, "idle unload after request finished", func() bool {
		return !mb.Loaded() && cleanups.Load() == 1
	})
}

func TestManagedBackendUnloadAndReloadSerialized(t *testing.T) {
	tok := newMockTokenizer(t)
	outIDs := tok.Encode("こんにちは", false)
	var loads, overlap atomic.Int32
	var inCleanup atomic.Bool
	cleanupStarted := make(chan struct{})
	releaseCleanup := make(chan struct{})

	mb, err := NewManagedBackend(ManagedConfig{
		ModelIDs:       ModelIDsForSize("0.8b"),
		MaxContext:     4096,
		MaxConcurrency: 2,
		LazyLoad:       true,
		IdleUnload:     40 * time.Millisecond,
		Load: func() (Backend, func(), error) {
			if inCleanup.Load() {
				overlap.Add(1)
			}
			n := loads.Add(1)
			be := &hookMockBackend{tok: tok, ids: ModelIDsForSize("0.8b"), outputs: outIDs, finish: "stop"}
			return be, func() {
				if n == 1 {
					inCleanup.Store(true)
					close(cleanupStarted)
					<-releaseCleanup
					inCleanup.Store(false)
				}
			}, nil
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	defer mb.Close()
	ts := httptest.NewServer(New(mb))
	defer ts.Close()

	if txt, _ := postCompletion(t, ts.URL, "Hi", false); txt != "こんにちは" {
		t.Fatalf("first completion: %q", txt)
	}
	<-cleanupStarted

	done := make(chan error, 1)
	go func() {
		status, err := httpPostRaw(ts.URL, `{"prompt":"Hi","max_tokens":16}`)
		if err != nil {
			done <- err
			return
		}
		if status != http.StatusOK {
			done <- errors.New(http.StatusText(status))
			return
		}
		done <- nil
	}()

	time.Sleep(40 * time.Millisecond)
	if loads.Load() != 1 {
		close(releaseCleanup)
		t.Fatalf("reload started before cleanup completed: loads=%d", loads.Load())
	}
	close(releaseCleanup)
	if err := <-done; err != nil {
		t.Fatal(err)
	}
	if loads.Load() != 2 || overlap.Load() != 0 {
		t.Fatalf("unexpected reload/overlap: loads=%d overlap=%d", loads.Load(), overlap.Load())
	}
}

func TestManagedBackendLoadErrorAndRecovery(t *testing.T) {
	tok := newMockTokenizer(t)
	outIDs := tok.Encode("こんにちは", false)
	var loads atomic.Int32

	mb, err := NewManagedBackend(ManagedConfig{
		ModelIDs:       ModelIDsForSize("0.8b"),
		MaxContext:     4096,
		MaxConcurrency: 4,
		LazyLoad:       true,
		Load: func() (Backend, func(), error) {
			if loads.Add(1) == 1 {
				time.Sleep(30 * time.Millisecond)
				return nil, nil, errors.New("boom")
			}
			be := &hookMockBackend{tok: tok, ids: ModelIDsForSize("0.8b"), outputs: outIDs, finish: "stop"}
			return be, func() {}, nil
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	defer mb.Close()
	ts := httptest.NewServer(New(mb))
	defer ts.Close()

	const n = 3
	statuses := make([]int, n)
	errs := make([]error, n)
	var wg sync.WaitGroup
	wg.Add(n)
	for i := range n {
		go func(idx int) {
			defer wg.Done()
			statuses[idx], errs[idx] = httpPostRaw(ts.URL, `{"prompt":"Hi","max_tokens":16}`)
		}(i)
	}
	wg.Wait()
	for i := range n {
		if errs[i] != nil || statuses[i] != http.StatusInternalServerError {
			t.Fatalf("req %d = (%d, %v), want 500", i, statuses[i], errs[i])
		}
	}
	if txt, fin := postCompletion(t, ts.URL, "Hi", false); txt != "こんにちは" || fin != "stop" || loads.Load() != 2 {
		t.Fatalf("recovery failed: txt=%q fin=%q loads=%d", txt, fin, loads.Load())
	}
}

func TestManagedBackendCloseDuringLoad(t *testing.T) {
	tok := newMockTokenizer(t)
	outIDs := tok.Encode("こんにちは", false)
	loadStarted := make(chan struct{})
	releaseLoad := make(chan struct{})
	var cleanups atomic.Int32

	mb, err := NewManagedBackend(ManagedConfig{
		ModelIDs:       ModelIDsForSize("0.8b"),
		MaxContext:     4096,
		MaxConcurrency: 2,
		LazyLoad:       true,
		Load: func() (Backend, func(), error) {
			close(loadStarted)
			<-releaseLoad
			be := &hookMockBackend{tok: tok, ids: ModelIDsForSize("0.8b"), outputs: outIDs, finish: "stop"}
			return be, func() { cleanups.Add(1) }, nil
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	acqDone := make(chan error, 1)
	go func() {
		_, rel, err := mb.Acquire(context.Background())
		if err == nil {
			rel()
		}
		acqDone <- err
	}()
	<-loadStarted

	closeDone := make(chan struct{})
	go func() {
		mb.Close()
		close(closeDone)
	}()

	time.Sleep(20 * time.Millisecond)
	close(releaseLoad)
	<-closeDone
	if err := <-acqDone; err == nil {
		t.Fatal("expected Acquire to fail after Close during load")
	}
	if cleanups.Load() != 1 || mb.Loaded() {
		t.Fatalf("expected 1 cleanup and unloaded state: cleanups=%d loaded=%v", cleanups.Load(), mb.Loaded())
	}
	if _, _, err := mb.Acquire(context.Background()); err == nil {
		t.Fatal("expected Acquire after Close to return error")
	}
}

func TestManagedBackendVulkanLazyAndIdleUnload08B(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping real GPU lazy-load/idle-unload test in -short mode")
	}
	modelPath, err := modelpath.Resolve(modelpath.Options{Size: "0.8b"})
	if err != nil {
		t.Skipf("0.8b model not cached: %v", err)
	}
	var loads, cleanups atomic.Int32
	mb, err := NewManagedBackend(ManagedConfig{
		ModelIDs:       ModelIDsForSize("0.8b"),
		MaxContext:     2048,
		MaxConcurrency: 4,
		LazyLoad:       true,
		IdleUnload:     200 * time.Millisecond,
		Load: func() (Backend, func(), error) {
			eng, err := engine.LoadModel(engine.Options{ModelPath: modelPath, MaxContext: 2048, MaxBatch: 4})
			if err != nil {
				return nil, nil, err
			}
			sched := engine.NewBatchScheduler(eng)
			loads.Add(1)
			cleanup := func() {
				sched.Close()
				eng.Close()
				cleanups.Add(1)
			}
			return NewSchedulerBackend(sched, "0.8b"), cleanup, nil
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	defer mb.Close()

	ts := httptest.NewServer(New(mb))
	defer ts.Close()

	var health map[string]string
	if status := httpGetJSON(t, ts.URL+"/health", &health); status != http.StatusOK || mb.Loaded() || loads.Load() != 0 {
		t.Fatalf("/health should not load model: status=%d loaded=%v loads=%d", status, mb.Loaded(), loads.Load())
	}
	var models struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	if status := httpGetJSON(t, ts.URL+"/v1/models", &models); status != http.StatusOK || len(models.Data) != 2 || mb.Loaded() || loads.Load() != 0 {
		t.Fatalf("/v1/models should not load model: status=%d loaded=%v loads=%d", status, mb.Loaded(), loads.Load())
	}

	raw, err := os.ReadFile(filepath.Join("..", "benchdata", "golden_0.8b.json"))
	if err != nil {
		t.Fatal(err)
	}
	var g benchdata.GoldenFile
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatal(err)
	}
	e := g.Entries[1] // en_ja_short

	txt, fin := postCompletion(t, ts.URL, e.Prompt, false)
	if fin != "stop" || txt != e.OutputText || loads.Load() != 1 || !mb.Loaded() {
		t.Fatalf("first GPU lazy completion mismatch: got=(%q,%q) want=%q loads=%d loaded=%v", txt, fin, e.OutputText, loads.Load(), mb.Loaded())
	}

	waitUntil(t, 5*time.Second, "GPU idle unload", func() bool {
		return !mb.Loaded() && cleanups.Load() == 1
	})

	txt, fin = postCompletion(t, ts.URL, e.Prompt, true)
	if fin != "stop" || txt != e.OutputText || loads.Load() != 2 || !mb.Loaded() {
		t.Fatalf("reload GPU SSE completion mismatch: got=(%q,%q) want=%q loads=%d loaded=%v", txt, fin, e.OutputText, loads.Load(), mb.Loaded())
	}
	t.Logf("[MANAGED_GPU] model=0.8b loads=%d cleanups=%d exact_match=true", loads.Load(), cleanups.Load())
}
