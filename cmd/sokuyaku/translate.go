package main

import (
	"context"
	"fmt"
	"io"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"

	"github.com/sasasin/sokuyaku/internal/engine"
	"github.com/sasasin/sokuyaku/internal/modelpath"
	"github.com/sasasin/sokuyaku/internal/pfml3"
	"github.com/sasasin/sokuyaku/internal/profile"
)

type cliStopFilter struct {
	stops   []string
	maxLen  int
	pending string
	stopped bool
}

func newCLIStopFilter(stops []string) *cliStopFilter {
	maxLen := 0
	for _, s := range stops {
		if len(s) > maxLen {
			maxLen = len(s)
		}
	}
	return &cliStopFilter{stops: stops, maxLen: maxLen}
}

func (f *cliStopFilter) push(chunk string) (emit string, hit bool) {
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
	if hold <= 0 {
		emit = f.pending
		f.pending = ""
		return emit, false
	}
	if len(f.pending) <= hold {
		return "", false
	}
	cut := len(f.pending) - hold
	for cut > 0 && (f.pending[cut]&0xC0) == 0x80 {
		cut--
	}
	emit = f.pending[:cut]
	f.pending = f.pending[cut:]
	return emit, false
}

func (f *cliStopFilter) flush() string {
	if f.stopped || f.pending == "" {
		return ""
	}
	out := f.pending
	f.pending = ""
	return out
}

func setupProfiles(opts cliOpts) (stop func(), err error) {
	stopCPU, err := profile.StartCPUProfile(opts.cpuProfile)
	if err != nil {
		return nil, err
	}
	return func() {
		if e := stopCPU(); e != nil {
			fmt.Fprintf(os.Stderr, "ERROR: cpu profile close failed: %v\n", e)
		}
		if e := profile.WriteHeapProfile(opts.memProfile); e != nil {
			fmt.Fprintf(os.Stderr, "ERROR: heap profile write failed: %v\n", e)
		}
	}, nil
}

func preparePrompt(opts cliOpts, in io.Reader) (string, error) {
	raw, err := io.ReadAll(in)
	if err != nil {
		return "", fmt.Errorf("read stdin failed: %w", err)
	}
	text := strings.TrimSpace(string(raw))
	if text == "" {
		return "", fmt.Errorf("入力テキストが空です（stdin に翻訳対象テキストを渡してください）")
	}
	return pfml3.BuildPrompt(pfml3.Request{
		Text:       text,
		SourceLang: opts.from,
		TargetLang: opts.to,
		Form:       opts.form,
	})
}

func writeOutputFile(path, content string) error {
	data := content
	if data != "" && !strings.HasSuffix(data, "\n") {
		data += "\n"
	}
	if err := os.WriteFile(path, []byte(data), 0o600); err != nil {
		return fmt.Errorf("write output %s: %w", path, err)
	}
	return nil
}

func runGenerateLoop(ctx context.Context, eng *engine.Engine, promptIDs []int32, opts cliOpts, sink io.Writer, sp *profile.SessionProfile) (string, error) {
	dec := eng.Tokenizer.NewStreamDecoder(true)
	filter := newCLIStopFilter(pfml3.StopTokens)
	var buf strings.Builder
	var decMS float64
	stopHit := false
	emitText := func(s string) {
		if s == "" {
			return
		}
		buf.WriteString(s)
		if sink != nil {
			_, _ = io.WriteString(sink, s)
		}
	}

	res, err := eng.Generate(ctx, engine.GenerateRequest{
		PromptIDs: promptIDs,
		MaxTokens: opts.maxTokens,
		Profile:   sp,
		OnToken: func(tok int32) bool {
			t0 := time.Now()
			piece := dec.Push(tok)
			decMS += float64(time.Since(t0).Microseconds()) / 1000.0
			if piece == "" {
				return true
			}
			emit, hit := filter.push(piece)
			emitText(emit)
			if hit {
				stopHit = true
				return false
			}
			return true
		},
	})
	if err != nil {
		return "", err
	}
	if tail := dec.Flush(); tail != "" && !stopHit {
		emit, hit := filter.push(tail)
		emitText(emit)
		if hit {
			stopHit = true
		}
	}
	if !stopHit {
		emitText(filter.flush())
	}
	sp.Tokenize.DecodeCalls++
	sp.Tokenize.DecodeTokens += int64(len(res.Tokens))
	sp.Tokenize.DecodeMS += decMS
	return buf.String(), nil
}

func runTranslate(opts cliOpts, in io.Reader, out io.Writer) int {
	tWall := time.Now()
	stopProf, err := setupProfiles(opts)
	if err != nil {
		fmt.Fprintf(os.Stderr, "ERROR: %v\n", err)
		return 1
	}
	defer stopProf()

	prompt, err := preparePrompt(opts, in)
	if err != nil {
		fmt.Fprintf(os.Stderr, "ERROR: %v\n", err)
		return 1
	}

	modelPath, err := modelpath.Resolve(modelpath.Options{
		Size:      opts.model,
		ModelPath: opts.modelPath,
		ModelDir:  opts.modelDir,
	})
	if err != nil {
		fmt.Fprintf(os.Stderr, "ERROR: %v\n", err)
		return 1
	}

	eng, err := engine.LoadModel(engine.Options{
		ModelPath:  modelPath,
		GPUSpec:    opts.gpu,
		MaxContext: opts.maxCtx,
	})
	if err != nil {
		fmt.Fprintf(os.Stderr, "ERROR: engine init failed: %v\n", err)
		return 1
	}
	defer eng.Close()

	var sp profile.SessionProfile
	sp.Load = eng.LoadProfile()

	tEnc := time.Now()
	promptIDs := eng.Tokenizer.Encode(prompt, true)
	sp.Tokenize.EncodeCalls = 1
	sp.Tokenize.EncodeTokens = int64(len(promptIDs))
	sp.Tokenize.EncodeMS = float64(time.Since(tEnc).Microseconds()) / 1000.0

	var sink io.Writer
	if opts.output == "" {
		sink = out
	}

	ctx, cancel := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer cancel()

	translated, err := runGenerateLoop(ctx, eng, promptIDs, opts, sink, &sp)
	if err != nil {
		fmt.Fprintf(os.Stderr, "ERROR: translation failed: %v\n", err)
		return 1
	}

	if opts.output != "" {
		if err := writeOutputFile(opts.output, translated); err != nil {
			fmt.Fprintf(os.Stderr, "ERROR: %v\n", err)
			return 1
		}
	} else if translated != "" && !strings.HasSuffix(translated, "\n") {
		_, _ = io.WriteString(out, "\n")
	}

	sp.TotalWallMS = float64(time.Since(tWall).Microseconds()) / 1000.0
	if opts.showProfile {
		fmt.Fprint(os.Stderr, sp.FormatSummary())
	}
	return 0
}
