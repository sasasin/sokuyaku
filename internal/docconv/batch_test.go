package docconv

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/sasasin/sokuyaku/internal/profile"
)

func TestPreparedDocumentParallelOrderAndConcurrency(t *testing.T) {
	t.Run("plain text", func(t *testing.T) {
		var paras []string
		for i := range 8 {
			paras = append(paras, fmt.Sprintf("Paragraph %d sentence.", i))
		}
		src := &Source{Format: FormatText, Bytes: []byte(strings.Join(paras, "\n\n"))}
		assertParallelMatchesSerial(t, src, "same", 4, 8)
	})

	t.Run("markdown with protected spans", func(t *testing.T) {
		md := strings.Join([]string{
			"# Heading One",
			"",
			"Intro with `sokuyaku serve` and [docs](https://example.com/docs).",
			"",
			"```go",
			"fmt.Println(\"keep\")",
			"```",
			"",
			"![arch](https://example.com/arch.png)",
			"",
			"## Heading Two",
			"",
			"Second paragraph text.",
			"",
			"- Item A with `flag`",
			"- Item B",
			"",
			"> Quoted note.",
			"",
			"Final paragraph.",
		}, "\n")
		src := &Source{Format: FormatMarkdown, Bytes: []byte(md)}
		out := assertParallelMatchesSerial(t, src, "same", 4, 8)
		for _, want := range []string{
			"`sokuyaku serve`",
			"](https://example.com/docs)",
			"```go\nfmt.Println(\"keep\")\n```",
			"![arch](https://example.com/arch.png)",
			"`flag`",
		} {
			if !strings.Contains(out, want) {
				t.Fatalf("parallel output missing protected span %q:\n%s", want, out)
			}
		}
	})
}

func assertParallelMatchesSerial(t *testing.T, src *Source, outFmt string, concurrency, wantChunks int) string {
	t.Helper()
	var serialProf profile.DocConvProfile
	serialOut, gotFmt, err := TranslateDocument(context.Background(), src, outFmt, func(_ context.Context, s string) (string, error) {
		return "JA:" + s, nil
	}, &serialProf)
	if err != nil {
		t.Fatalf("serial TranslateDocument: %v", err)
	}

	var planProf profile.DocConvProfile
	plan, err := PrepareDocument(src, outFmt, &planProf)
	if err != nil {
		t.Fatalf("PrepareDocument: %v", err)
	}
	if plan.ChunkCount() != wantChunks {
		t.Fatalf("ChunkCount = %d, want %d", plan.ChunkCount(), wantChunks)
	}
	if plan.OutputFormat() != gotFmt {
		t.Fatalf("OutputFormat = %q, want %q", plan.OutputFormat(), gotFmt)
	}

	var active, peak, seen atomic.Int64
	allStarted := make(chan struct{})
	parOut, err := plan.Translate(context.Background(), concurrency, func(_ context.Context, s string) (string, error) {
		cur := active.Add(1)
		for {
			prev := peak.Load()
			if cur <= prev || peak.CompareAndSwap(prev, cur) {
				break
			}
		}
		n := seen.Add(1)
		if int(n) >= concurrency {
			select {
			case <-allStarted:
			default:
				close(allStarted)
			}
		} else {
			select {
			case <-allStarted:
			case <-time.After(2 * time.Second):
			}
		}
		// Earlier chunks sleep longer so completion order is reversed relative to input order.
		if strings.Contains(s, "Paragraph 0") || strings.Contains(s, "Heading One") {
			time.Sleep(15 * time.Millisecond)
		}
		active.Add(-1)
		return "JA:" + s, nil
	}, &planProf)
	if err != nil {
		t.Fatalf("parallel Translate: %v", err)
	}
	if parOut != serialOut {
		t.Fatalf("parallel output differs from serial:\n--- got ---\n%s\n--- want ---\n%s", parOut, serialOut)
	}
	if peak.Load() < 2 || int(peak.Load()) > concurrency {
		t.Fatalf("peak concurrency = %d, want in [2, %d]", peak.Load(), concurrency)
	}
	if planProf.Chunks != int64(plan.ChunkCount()) {
		t.Fatalf("profile Chunks = %d, want %d", planProf.Chunks, plan.ChunkCount())
	}
	return parOut
}

func TestPreparedDocumentParallelErrorCancels(t *testing.T) {
	var paras []string
	for i := range 8 {
		paras = append(paras, fmt.Sprintf("Chunk %d", i))
	}
	plan, err := PrepareDocument(&Source{Format: FormatText, Bytes: []byte(strings.Join(paras, "\n\n"))}, "same", nil)
	if err != nil {
		t.Fatalf("PrepareDocument: %v", err)
	}

	sentinel := errors.New("boom")
	var started, canceled atomic.Int64
	_, err = plan.Translate(context.Background(), 3, func(ctx context.Context, s string) (string, error) {
		started.Add(1)
		if s == "Chunk 1" {
			time.Sleep(10 * time.Millisecond)
			return "", sentinel
		}
		select {
		case <-ctx.Done():
			canceled.Add(1)
			return "", ctx.Err()
		case <-time.After(500 * time.Millisecond):
			return "JA:" + s, nil
		}
	}, nil)
	if !errors.Is(err, sentinel) {
		t.Fatalf("err = %v, want %v", err, sentinel)
	}
	if canceled.Load() == 0 {
		t.Fatal("expected sibling workers to observe ctx cancellation")
	}
	if started.Load() >= int64(plan.ChunkCount()) {
		t.Fatalf("started %d chunks, expected unstarted chunks to be skipped", started.Load())
	}
}

func TestPreparedDocumentParallelContextCancel(t *testing.T) {
	var paras []string
	for i := range 6 {
		paras = append(paras, fmt.Sprintf("Chunk %d", i))
	}
	plan, err := PrepareDocument(&Source{Format: FormatText, Bytes: []byte(strings.Join(paras, "\n\n"))}, "same", nil)
	if err != nil {
		t.Fatalf("PrepareDocument: %v", err)
	}

	ctx, cancel := context.WithCancel(context.Background())
	var called atomic.Int64
	go func() {
		time.Sleep(20 * time.Millisecond)
		cancel()
	}()
	_, err = plan.Translate(ctx, 4, func(wctx context.Context, _ string) (string, error) {
		called.Add(1)
		<-wctx.Done()
		return "", wctx.Err()
	}, nil)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v, want context.Canceled", err)
	}
	if called.Load() == 0 {
		t.Fatal("expected workers to start before cancellation")
	}

	// Pre-canceled context returns immediately without invoking fn.
	called.Store(0)
	_, err = plan.Translate(ctx, 4, func(_ context.Context, _ string) (string, error) {
		called.Add(1)
		return "", nil
	}, nil)
	if !errors.Is(err, context.Canceled) || called.Load() != 0 {
		t.Fatalf("pre-canceled: err=%v called=%d, want context.Canceled and 0", err, called.Load())
	}
}
