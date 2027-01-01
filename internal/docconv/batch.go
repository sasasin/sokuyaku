package docconv

import (
	"context"
	"fmt"
	"sync"
	"sync/atomic"

	"github.com/yuin/goldmark/ast"

	"github.com/sasasin/sokuyaku/internal/profile"
)

// PreparedDocument holds a parsed document and its ordered translation chunks
// so callers can size GPU batch slots before invoking Translate.
type PreparedDocument struct {
	outFmt      Format
	isPlainText bool
	plainText   string
	mdBytes     []byte
	doc         ast.Node
	chunks      []string
}

// PrepareDocument resolves output format, converts/parses src, and extracts
// translatable chunks in deterministic document order.
func PrepareDocument(src *Source, outFormat string, prof *profile.DocConvProfile) (*PreparedDocument, error) {
	outFmt, err := ResolveOutputFormat(src.Format, outFormat)
	if err != nil {
		return nil, err
	}
	p := &PreparedDocument{outFmt: outFmt}
	collect := func(_ context.Context, chunk string) (string, error) {
		p.chunks = append(p.chunks, chunk)
		return chunk, nil
	}
	if src.Format == FormatText && outFmt == FormatText {
		p.isPlainText = true
		p.plainText = string(src.Bytes)
		if _, err := translatePlainText(context.Background(), p.plainText, collect, nil); err != nil {
			return nil, err
		}
		return p, nil
	}
	md, err := ToMarkdown(src, prof)
	if err != nil {
		return nil, err
	}
	p.mdBytes, p.doc = parseMarkdown(md, prof)
	if _, err := translateBlocks(context.Background(), p.doc, p.mdBytes, "", collect, nil); err != nil {
		return nil, err
	}
	return p, nil
}

// ChunkCount returns the number of translatable chunks in the prepared document.
func (p *PreparedDocument) ChunkCount() int {
	if p == nil {
		return 0
	}
	return len(p.chunks)
}

// OutputFormat returns the resolved output format.
func (p *PreparedDocument) OutputFormat() Format {
	if p == nil {
		return ""
	}
	return p.outFmt
}

// Chunks returns a copy of the extracted translatable chunks in document order.
func (p *PreparedDocument) Chunks() []string {
	if p == nil || len(p.chunks) == 0 {
		return nil
	}
	out := make([]string, len(p.chunks))
	copy(out, p.chunks)
	return out
}

// Assemble reconstructs the document in its original order and format from translated chunks.
func (p *PreparedDocument) Assemble(results []string, prof *profile.DocConvProfile) (string, error) {
	idx := 0
	replay := func(_ context.Context, _ string) (string, error) {
		if idx >= len(results) {
			return "", fmt.Errorf("chunk replay index %d out of range (%d)", idx, len(results))
		}
		res := results[idx]
		idx++
		return res, nil
	}
	if p.isPlainText {
		return translatePlainText(context.Background(), p.plainText, replay, prof)
	}
	trMD, err := renderMarkdown(context.Background(), p.doc, p.mdBytes, replay, prof)
	if err != nil {
		return "", err
	}
	return FromMarkdown(trMD, p.outFmt, prof)
}

// Translate translates all prepared chunks with up to maxConcurrency workers,
// then reconstructs the document in its original order and format.
func (p *PreparedDocument) Translate(ctx context.Context, maxConcurrency int, fn TranslateFunc, prof *profile.DocConvProfile) (string, error) {
	results, err := translateChunksParallel(ctx, p.chunks, maxConcurrency, fn)
	if err != nil {
		return "", err
	}
	return p.Assemble(results, prof)
}

func translateChunksSerial(ctx context.Context, chunks []string, fn TranslateFunc) ([]string, error) {
	results := make([]string, len(chunks))
	for i, ch := range chunks {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		res, err := fn(ctx, ch)
		if err != nil {
			return nil, err
		}
		results[i] = res
	}
	return results, nil
}

func translateChunksParallel(ctx context.Context, chunks []string, maxConcurrency int, fn TranslateFunc) ([]string, error) {
	if len(chunks) == 0 {
		return nil, nil
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if maxConcurrency <= 1 || len(chunks) <= 1 {
		return translateChunksSerial(ctx, chunks, fn)
	}

	results := make([]string, len(chunks))
	runCtx, cancel := context.WithCancel(ctx)
	defer cancel()

	workers := min(maxConcurrency, len(chunks))
	var nextIdx atomic.Int64
	var errOnce sync.Once
	var firstErr error
	recordErr := func(err error) {
		errOnce.Do(func() {
			firstErr = err
			cancel()
		})
	}

	var wg sync.WaitGroup
	wg.Add(workers)
	for range workers {
		go func() {
			defer wg.Done()
			for runCtx.Err() == nil {
				idx := int(nextIdx.Add(1) - 1)
				if idx >= len(chunks) {
					return
				}
				res, err := fn(runCtx, chunks[idx])
				if err != nil {
					recordErr(err)
					return
				}
				results[idx] = res
			}
		}()
	}
	wg.Wait()
	if firstErr != nil {
		return nil, firstErr
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return results, nil
}
