package server

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/sasasin/sokuyaku/internal/benchdata"
	"github.com/sasasin/sokuyaku/internal/engine"
	"github.com/sasasin/sokuyaku/internal/gguf"
	"github.com/sasasin/sokuyaku/internal/modelpath"
	"github.com/sasasin/sokuyaku/internal/pfml3"
	"github.com/sasasin/sokuyaku/internal/tokenizer"
)

type mockBackend struct {
	tok     *tokenizer.Tokenizer
	outputs []int32
	finish  string
}

func (m *mockBackend) ModelIDs() []string              { return []string{"plamo-3-translate"} }
func (m *mockBackend) MaxContext() int                 { return 4096 }
func (m *mockBackend) MaxConcurrency() int             { return 1 }
func (m *mockBackend) Tokenizer() *tokenizer.Tokenizer { return m.tok }
func (m *mockBackend) Generate(ctx context.Context, req engine.GenerateRequest) (*engine.GenerateResult, error) {
	res := &engine.GenerateResult{FinishReason: m.finish}
	for _, id := range m.outputs {
		if ctx.Err() != nil {
			res.FinishReason = "cancelled"
			return res, ctx.Err()
		}
		res.Tokens = append(res.Tokens, id)
		if req.OnToken != nil && !req.OnToken(id) {
			res.FinishReason = "stop"
			break
		}
	}
	return res, nil
}

func newMockTokenizer(t *testing.T) *tokenizer.Tokenizer {
	t.Helper()
	tokens := make([]string, 0, 270)
	scores := make([]float32, 0, 270)
	ttypes := make([]int32, 0, 270)
	add := func(tok string, sc float32, tt int32) {
		tokens = append(tokens, tok)
		scores = append(scores, sc)
		ttypes = append(ttypes, tt)
	}
	add("<|plamo:unk|>", 0, 2)
	add("<|plamo:bos|>", 0, 3)
	add("<|plamo:eos|>", 0, 3)
	add("<|plamo:tag|>", 0, 3)
	for b := range 256 {
		add(fmt.Sprintf("<0x%02X>", b), 0, 6)
	}
	add("こんにちは", -1.0, 1)
	cfg := gguf.PLaMo3Config{BOSTokenID: 1, EOSTokenID: 2, EOTTokenID: 3, AddBOS: true}
	tok, err := tokenizer.Build(tokens, scores, ttypes, cfg)
	if err != nil {
		t.Fatal(err)
	}
	return tok
}

func TestCORSAndModelsAndStopFilter(t *testing.T) {
	tok := newMockTokenizer(t)
	outIDs := tok.Encode("こんにちは", false)
	srv := New(&mockBackend{tok: tok, outputs: outIDs, finish: "stop"})
	ts := httptest.NewServer(srv)
	defer ts.Close()

	// Preflight CORS
	optReq, _ := http.NewRequestWithContext(context.Background(), http.MethodOptions, ts.URL+"/v1/completions", nil)
	optResp, err := http.DefaultClient.Do(optReq)
	if err != nil {
		t.Fatal(err)
	}
	_ = optResp.Body.Close()
	if optResp.StatusCode != http.StatusNoContent || optResp.Header.Get("Access-Control-Allow-Origin") != "*" {
		t.Fatalf("unexpected OPTIONS response: status=%d cors=%q", optResp.StatusCode, optResp.Header.Get("Access-Control-Allow-Origin"))
	}

	// GET /v1/models
	mReq, _ := http.NewRequestWithContext(context.Background(), http.MethodGet, ts.URL+"/v1/models", nil)
	mResp, err := http.DefaultClient.Do(mReq)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = mResp.Body.Close() }()
	if mResp.StatusCode != http.StatusOK {
		t.Fatalf("/v1/models status = %d", mResp.StatusCode)
	}

	// SSE /v1/completions
	body, _ := json.Marshal(map[string]any{
		"model":       "plamo-3-translate",
		"prompt":      "<|plamo:tag|>dataset<|plamo:msg|>translation<|plamo:tag|>input<|plamo:msg|>Hi.<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>ja<|plamo:msg|>",
		"max_tokens":  32,
		"temperature": 0,
		"stop":        pfml3.StopTokens,
		"stream":      true,
	})
	cReq, _ := http.NewRequestWithContext(context.Background(), http.MethodPost, ts.URL+"/v1/completions", bytes.NewReader(body))
	cReq.Header.Set("Content-Type", "application/json")
	cResp, err := http.DefaultClient.Do(cReq)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = cResp.Body.Close() }()
	if !strings.HasPrefix(cResp.Header.Get("Content-Type"), "text/event-stream") {
		t.Fatalf("content-type = %q", cResp.Header.Get("Content-Type"))
	}

	var gotText strings.Builder
	var finishReason string
	sawDone := false
	sc := bufio.NewScanner(cResp.Body)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if !strings.HasPrefix(line, "data:") {
			continue
		}
		data := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		if data == "[DONE]" {
			sawDone = true
			break
		}
		var obj struct {
			Choices []struct {
				Text         string `json:"text"`
				FinishReason string `json:"finish_reason"`
			} `json:"choices"`
		}
		if err := json.Unmarshal([]byte(data), &obj); err != nil {
			t.Fatalf("bad SSE JSON: %v", err)
		}
		gotText.WriteString(obj.Choices[0].Text)
		if obj.Choices[0].FinishReason != "" {
			finishReason = obj.Choices[0].FinishReason
		}
	}
	if !sawDone || finishReason != "stop" || gotText.String() != "こんにちは" {
		t.Fatalf("SSE result mismatch: text=%q finish=%q done=%v", gotText.String(), finishReason, sawDone)
	}

	// Stop filter partial-match holdback
	f := newStopFilter(pfml3.StopTokens)
	e1, h1 := f.push("ok<|plamo:")
	e2, h2 := f.push("tag|>trailing")
	if h1 || !h2 || e1+e2 != "ok" {
		t.Fatalf("stopFilter mismatch: e1=%q h1=%v e2=%q h2=%v", e1, h1, e2, h2)
	}
}

func TestSakuttoProtocolE2EWithVulkan08B(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping real GPU sakutto E2E test in -short mode")
	}
	modelPath, err := modelpath.Resolve(modelpath.Options{Size: "0.8b"})
	if err != nil {
		t.Skipf("0.8b model not cached: %v", err)
	}
	eng, err := engine.LoadModel(engine.Options{ModelPath: modelPath, MaxContext: 2048, MaxBatch: 16})
	if err != nil {
		t.Fatalf("LoadModel: %v", err)
	}
	defer eng.Close()

	sched := engine.NewBatchScheduler(eng)
	defer sched.Close()

	srv := New(NewSchedulerBackend(sched, "0.8b"))
	ts := httptest.NewServer(srv)
	defer ts.Close()

	raw, err := os.ReadFile(filepath.Join("..", "benchdata", "golden_0.8b.json"))
	if err != nil {
		t.Fatal(err)
	}
	var g benchdata.GoldenFile
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatal(err)
	}
	// Run probe + en_ja_short via raw POST /v1/completions (stream=true)
	for _, idx := range []int{0, 1} {
		e := g.Entries[idx]
		payload, _ := json.Marshal(map[string]any{
			"model":       "plamo-3-translate",
			"prompt":      e.Prompt,
			"max_tokens":  64,
			"temperature": 0,
			"stop":        pfml3.StopTokens,
			"stream":      true,
		})
		req, _ := http.NewRequestWithContext(context.Background(), http.MethodPost, ts.URL+"/v1/completions", bytes.NewReader(payload))
		req.Header.Set("Content-Type", "application/json")
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		var out strings.Builder
		finish := ""
		sc := bufio.NewScanner(resp.Body)
		for sc.Scan() {
			line := strings.TrimSpace(sc.Text())
			if !strings.HasPrefix(line, "data:") {
				continue
			}
			data := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
			if data == "[DONE]" {
				break
			}
			var obj struct {
				Choices []struct {
					Text         string `json:"text"`
					FinishReason string `json:"finish_reason"`
				} `json:"choices"`
			}
			if err := json.Unmarshal([]byte(data), &obj); err != nil {
				_ = resp.Body.Close()
				t.Fatalf("bad SSE JSON: %v", err)
			}
			out.WriteString(obj.Choices[0].Text)
			if obj.Choices[0].FinishReason != "" {
				finish = obj.Choices[0].FinishReason
			}
		}
		_ = resp.Body.Close()
		if finish != "stop" || out.String() != e.OutputText {
			t.Errorf("[%s] got=%q finish=%q, want=%q stop", e.ID, out.String(), finish, e.OutputText)
		}
	}
}

func postCompletion(t *testing.T, url, prompt string, stream bool) (text, finish string) {
	t.Helper()
	return postCompletionWithMax(t, url, prompt, 64, stream)
}

func postCompletionWithMax(t *testing.T, url, prompt string, maxTokens int, stream bool) (text, finish string) {
	t.Helper()
	payload, _ := json.Marshal(map[string]any{
		"model":       "plamo-3-translate",
		"prompt":      prompt,
		"max_tokens":  maxTokens,
		"temperature": 0,
		"stop":        pfml3.StopTokens,
		"stream":      stream,
	})
	req, _ := http.NewRequestWithContext(context.Background(), http.MethodPost, url+"/v1/completions", bytes.NewReader(payload))
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("/v1/completions status=%d", resp.StatusCode)
	}
	if !stream {
		var obj struct {
			Choices []struct {
				Text         string `json:"text"`
				FinishReason string `json:"finish_reason"`
			} `json:"choices"`
		}
		if err := json.NewDecoder(resp.Body).Decode(&obj); err != nil {
			t.Fatal(err)
		}
		return obj.Choices[0].Text, obj.Choices[0].FinishReason
	}
	var out strings.Builder
	sc := bufio.NewScanner(resp.Body)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if !strings.HasPrefix(line, "data:") {
			continue
		}
		data := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		if data == "[DONE]" {
			break
		}
		var obj struct {
			Choices []struct {
				Text         string `json:"text"`
				FinishReason string `json:"finish_reason"`
			} `json:"choices"`
		}
		if err := json.Unmarshal([]byte(data), &obj); err != nil {
			t.Fatalf("bad SSE JSON: %v", err)
		}
		out.WriteString(obj.Choices[0].Text)
		if obj.Choices[0].FinishReason != "" {
			finish = obj.Choices[0].FinishReason
		}
	}
	return out.String(), finish
}

func TestSpeculativeBackendHTTP08B(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping real GPU speculative HTTP test in -short mode")
	}
	modelPath, err := modelpath.Resolve(modelpath.Options{Size: "0.8b"})
	if err != nil {
		t.Skipf("0.8b model not cached: %v", err)
	}
	se, err := engine.LoadSpeculativeModel(
		engine.Options{ModelPath: modelPath, MaxContext: 2048, MaxBatch: 1, MaxVerify: engine.MaxVerifyLimit},
		engine.Options{ModelPath: modelPath, MaxContext: 2048},
	)
	if err != nil {
		t.Fatalf("LoadSpeculativeModel: %v", err)
	}
	defer se.Close()

	specBackend := NewSpeculativeBackend(se, "0.8b")
	if specBackend.MaxConcurrency() != 1 {
		t.Fatalf("MaxConcurrency() = %d, want 1", specBackend.MaxConcurrency())
	}
	tsSpec := httptest.NewServer(New(specBackend))
	defer tsSpec.Close()

	mReq, _ := http.NewRequestWithContext(context.Background(), http.MethodGet, tsSpec.URL+"/v1/models", nil)
	mResp, err := http.DefaultClient.Do(mReq)
	if err != nil {
		t.Fatal(err)
	}
	var mObj struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	if err := json.NewDecoder(mResp.Body).Decode(&mObj); err != nil {
		_ = mResp.Body.Close()
		t.Fatal(err)
	}
	_ = mResp.Body.Close()
	if len(mObj.Data) != 2 || mObj.Data[0].ID != "plamo-3-translate" || mObj.Data[1].ID != "plamo-3-translate-0.8b" {
		t.Fatalf("unexpected /v1/models: %+v", mObj.Data)
	}

	sched := engine.NewBatchScheduler(se.Target())
	defer sched.Close()
	tsBase := httptest.NewServer(New(NewSchedulerBackend(sched, "0.8b")))
	defer tsBase.Close()

	raw, err := os.ReadFile(filepath.Join("..", "benchdata", "golden_0.8b.json"))
	if err != nil {
		t.Fatal(err)
	}
	var g benchdata.GoldenFile
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatal(err)
	}
	e := g.Entries[1] // en_ja_short
	for _, stream := range []bool{false, true} {
		bTxt, bFin := postCompletion(t, tsBase.URL, e.Prompt, stream)
		sTxt, sFin := postCompletion(t, tsSpec.URL, e.Prompt, stream)
		if bTxt != sTxt || bFin != sFin || sTxt != e.OutputText {
			t.Fatalf("stream=%v mismatch: base=(%q,%q) spec=(%q,%q) want=%q", stream, bTxt, bFin, sTxt, sFin, e.OutputText)
		}
	}
}

func TestServer16ConcurrentSSE08B(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping 16-way concurrent HTTP SSE GPU test in -short mode")
	}
	modelPath, err := modelpath.Resolve(modelpath.Options{Size: "0.8b"})
	if err != nil {
		t.Skipf("0.8b model not cached: %v", err)
	}
	eng, err := engine.LoadModel(engine.Options{ModelPath: modelPath, MaxContext: 2048, MaxBatch: 16})
	if err != nil {
		t.Fatalf("LoadModel: %v", err)
	}
	defer eng.Close()

	sched := engine.NewBatchScheduler(eng)
	defer sched.Close()

	srv := New(NewSchedulerBackend(sched, "0.8b"))
	ts := httptest.NewServer(srv)
	defer ts.Close()

	raw, err := os.ReadFile(filepath.Join("..", "benchdata", "golden_0.8b.json"))
	if err != nil {
		t.Fatal(err)
	}
	var g benchdata.GoldenFile
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatal(err)
	}
	base := g.Entries[:8]
	wantText := make([]string, len(base))
	for i, e := range base {
		txt, fin := postCompletionWithMax(t, ts.URL, e.Prompt, 256, true)
		if fin != "stop" || strings.TrimSpace(txt) == "" {
			t.Fatalf("B=1 [%s] got=%q finish=%q, want non-empty stop", e.ID, txt, fin)
		}
		wantText[i] = txt
	}

	const nReq = 16
	gotText := make([]string, nReq)
	gotFinish := make([]string, nReq)

	beforeWait := srv.ProfileSnapshot().Server.QueueWaitMS
	t0 := time.Now()
	var wg sync.WaitGroup
	wg.Add(nReq)
	for i := range nReq {
		go func(idx int) {
			defer wg.Done()
			gotText[idx], gotFinish[idx] = postCompletionWithMax(t, ts.URL, base[idx%len(base)].Prompt, 256, true)
		}(i)
	}
	wg.Wait()
	wallMS := float64(time.Since(t0).Microseconds()) / 1000.0

	for i := range nReq {
		want := wantText[i%len(base)]
		if gotFinish[i] != "stop" || gotText[i] != want {
			t.Fatalf("[%d/%s] got=%q finish=%q, want=%q stop", i, base[i%len(base)].ID, gotText[i], gotFinish[i], want)
		}
	}
	prof := srv.ProfileSnapshot()
	queueWaitDelta := prof.Server.QueueWaitMS - beforeWait
	t.Logf("[SERVER_16WAY] model=0.8b req=%d wall_ms=%.2f queue_wait_ms=%.2f cancelled=%d",
		nReq, wallMS, queueWaitDelta, prof.Server.Cancelled)
}

func TestSpeculativeBatchBackend16ConcurrentSSE08B(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping 16-way speculative HTTP SSE GPU test in -short mode")
	}
	modelPath, err := modelpath.Resolve(modelpath.Options{Size: "0.8b"})
	if err != nil {
		t.Skipf("0.8b model not cached: %v", err)
	}
	se, err := engine.LoadSpeculativeModel(
		engine.Options{ModelPath: modelPath, MaxContext: 2048, MaxBatch: 16, EnablePrefixCache: true},
		engine.Options{ModelPath: modelPath, MaxContext: 2048, MaxBatch: 16, EnablePrefixCache: true},
	)
	if err != nil {
		t.Fatalf("LoadSpeculativeModel: %v", err)
	}
	defer se.Close()

	sched := engine.NewSpeculativeBatchScheduler(se)
	defer sched.Close()

	srv := New(NewSpeculativeBatchBackend(sched, "0.8b"))
	ts := httptest.NewServer(srv)
	defer ts.Close()

	raw, err := os.ReadFile(filepath.Join("..", "benchdata", "golden_0.8b.json"))
	if err != nil {
		t.Fatal(err)
	}
	var g benchdata.GoldenFile
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatal(err)
	}
	base := g.Entries[:4]
	wantText := make([]string, len(base))
	for i, e := range base {
		txt, fin := postCompletionWithMax(t, ts.URL, e.Prompt, 256, true)
		if fin != "stop" || strings.TrimSpace(txt) == "" {
			t.Fatalf("spec B=1 [%s] got=%q finish=%q", e.ID, txt, fin)
		}
		wantText[i] = txt
	}

	const nReq = 16
	gotText := make([]string, nReq)
	gotFinish := make([]string, nReq)
	beforeWait := srv.ProfileSnapshot().Server.QueueWaitMS
	t0 := time.Now()
	var wg sync.WaitGroup
	wg.Add(nReq)
	for i := range nReq {
		go func(idx int) {
			defer wg.Done()
			gotText[idx], gotFinish[idx] = postCompletionWithMax(t, ts.URL, base[idx%len(base)].Prompt, 256, true)
		}(i)
	}
	wg.Wait()
	wallMS := float64(time.Since(t0).Microseconds()) / 1000.0

	for i := range nReq {
		want := wantText[i%len(base)]
		if gotFinish[i] != "stop" || gotText[i] != want {
			t.Fatalf("spec 16-way [%d/%s] got=%q finish=%q, want=%q stop", i, base[i%len(base)].ID, gotText[i], gotFinish[i], want)
		}
	}
	prof := srv.ProfileSnapshot()
	queueWaitDelta := prof.Server.QueueWaitMS - beforeWait
	if queueWaitDelta > 1.0 {
		t.Fatalf("expected near-zero queue_wait_ms for 16-way speculative server, got %.2f", queueWaitDelta)
	}
	t.Logf("[SERVER_SPEC_16WAY] model=0.8b->0.8b req=%d wall_ms=%.2f queue_wait_ms=%.2f cancelled=%d",
		nReq, wallMS, queueWaitDelta, prof.Server.Cancelled)
}

func TestSSELengthFinishFlushesStopFilter(t *testing.T) {
	tok := newMockTokenizer(t)
	// "こんにちは" is 15 bytes, stop token "<|plamo:tag|>" holds back 12 bytes.
	outIDs := tok.Encode("こんにちは", false)
	srv := New(&mockBackend{tok: tok, outputs: outIDs, finish: "length"})
	ts := httptest.NewServer(srv)
	defer ts.Close()

	wantTxt, wantFin := postCompletionWithMax(t, ts.URL, "Hi", 5, false)
	gotTxt, gotFin := postCompletionWithMax(t, ts.URL, "Hi", 5, true)
	if wantFin != "length" || gotFin != "length" {
		t.Fatalf("finish mismatch: json=%q sse=%q, want length", wantFin, gotFin)
	}
	if gotTxt != wantTxt || gotTxt != "こんにちは" {
		t.Fatalf("SSE length flush lost trailing bytes: got=%q json=%q want=%q", gotTxt, wantTxt, "こんにちは")
	}
}
