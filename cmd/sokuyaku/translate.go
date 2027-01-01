package main

import (
	"context"
	"fmt"
	"io"
	"os"
	"os/signal"
	"slices"
	"strings"
	"syscall"
	"time"

	"github.com/sasasin/sokuyaku/internal/docconv"
	"github.com/sasasin/sokuyaku/internal/engine"
	"github.com/sasasin/sokuyaku/internal/modelpath"
	"github.com/sasasin/sokuyaku/internal/pfml3"
	"github.com/sasasin/sokuyaku/internal/profile"
	"github.com/sasasin/sokuyaku/internal/tokenizer"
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

type chunkGenerator interface {
	Generate(ctx context.Context, req engine.GenerateRequest) (*engine.GenerateResult, error)
}

type batchGenerator interface {
	GenerateAll(ctx context.Context, reqs []engine.GenerateRequest) ([]*engine.GenerateResult, error)
}

type genRunner struct {
	eng       *engine.Engine
	gen       chunkGenerator
	maxTokens int
}

func computeEffectiveCtx(maxPromptTokens, maxTokens, maxCtx int) int {
	need := max(1, maxPromptTokens) + max(0, maxTokens)
	aligned := max(256, ((need+255)/256)*256)
	if maxCtx > 0 {
		return min(maxCtx, aligned)
	}
	return aligned
}

func encodePlanPrompts(tok *tokenizer.Tokenizer, plan *docconv.PreparedDocument, opts cliOpts, sp *profile.SessionProfile) ([][]int32, int, error) {
	chunks := plan.Chunks()
	promptIDs := make([][]int32, len(chunks))
	maxLen := 0
	for i, chunk := range chunks {
		prompt, err := pfml3.BuildPrompt(pfml3.Request{
			Text:       chunk,
			SourceLang: opts.from,
			TargetLang: opts.to,
			Form:       opts.form,
		})
		if err != nil {
			return nil, 0, err
		}
		tEnc := time.Now()
		ids := tok.Encode(prompt, true)
		sp.Tokenize.EncodeCalls++
		sp.Tokenize.EncodeTokens += int64(len(ids))
		sp.Tokenize.EncodeMS += float64(time.Since(tEnc).Microseconds()) / 1000.0
		promptIDs[i] = ids
		if len(ids) > maxLen {
			maxLen = len(ids)
		}
	}
	return promptIDs, maxLen, nil
}

func translateChunksSequential(ctx context.Context, r *genRunner, plan *docconv.PreparedDocument, promptIDs [][]int32, sp *profile.SessionProfile) (string, error) {
	translated := make([]string, len(promptIDs))
	for i, ids := range promptIDs {
		if err := ctx.Err(); err != nil {
			return "", err
		}
		var localProf profile.SessionProfile
		out, err := r.generate(ctx, ids, nil, &localProf)
		sp.Merge(&localProf)
		if err != nil {
			return "", err
		}
		translated[i] = out
	}
	return plan.Assemble(translated, &sp.DocConv)
}

func translateChunksBatched(ctx context.Context, r *genRunner, sched batchGenerator, plan *docconv.PreparedDocument, promptIDs [][]int32, sp *profile.SessionProfile) (string, error) {
	n := len(promptIDs)
	order := make([]int, n)
	for i := range n {
		order[i] = i
	}
	// Longest-first (LPT) ordering keeps late-wave slots busy and avoids B=1 tails.
	slices.SortStableFunc(order, func(a, b int) int {
		return len(promptIDs[b]) - len(promptIDs[a])
	})

	type chunkState struct {
		dec interface {
			Push(int32) string
			Flush() string
		}
		filter  *cliStopFilter
		buf     strings.Builder
		local   profile.SessionProfile
		decMS   float64
		stopHit bool
	}
	states := make([]chunkState, n)
	reqs := make([]engine.GenerateRequest, n)
	for pos, origIdx := range order {
		st := &states[origIdx]
		st.dec = r.eng.Tokenizer.NewStreamDecoder(true)
		st.filter = newCLIStopFilter(pfml3.StopTokens)
		reqs[pos] = engine.GenerateRequest{
			PromptIDs: promptIDs[origIdx],
			MaxTokens: r.maxTokens,
			Profile:   &st.local,
			OnToken: func(tok int32) bool {
				t0 := time.Now()
				piece := st.dec.Push(tok)
				st.decMS += float64(time.Since(t0).Microseconds()) / 1000.0
				if piece == "" {
					return true
				}
				emit, hit := st.filter.push(piece)
				st.buf.WriteString(emit)
				if hit {
					st.stopHit = true
					return false
				}
				return true
			},
		}
	}

	results, genErr := sched.GenerateAll(ctx, reqs)
	translated := make([]string, n)
	for pos, origIdx := range order {
		st := &states[origIdx]
		sp.Merge(&st.local)
		if genErr != nil || results == nil || results[pos] == nil {
			continue
		}
		if tail := st.dec.Flush(); tail != "" && !st.stopHit {
			emit, hit := st.filter.push(tail)
			st.buf.WriteString(emit)
			if hit {
				st.stopHit = true
			}
		}
		if !st.stopHit {
			st.buf.WriteString(st.filter.flush())
		}
		sp.Tokenize.DecodeCalls++
		sp.Tokenize.DecodeTokens += int64(len(results[pos].Tokens))
		sp.Tokenize.DecodeMS += st.decMS
		translated[origIdx] = st.buf.String()
	}
	if genErr != nil {
		return "", genErr
	}
	return plan.Assemble(translated, &sp.DocConv)
}

func loadSpeculativeFromOpts(opts cliOpts, enablePrefixCache bool) (*engine.SpeculativeEngine, error) {
	return loadSpeculativeWithCtx(opts, enablePrefixCache, opts.maxCtx, opts.maxBatch, nil)
}

func loadSpeculativeWithCtx(opts cliOpts, enablePrefixCache bool, maxCtx, maxBatch int, tok *tokenizer.Tokenizer) (*engine.SpeculativeEngine, error) {
	targetPath, err := modelpath.Resolve(modelpath.Options{
		Size:      opts.model,
		ModelPath: opts.modelPath,
		ModelDir:  opts.modelDir,
	})
	if err != nil {
		return nil, err
	}
	draftPath, err := modelpath.Resolve(modelpath.Options{
		Size:     opts.draftModel,
		ModelDir: opts.modelDir,
	})
	if err != nil {
		return nil, err
	}
	if maxBatch <= 0 {
		maxBatch = 1
	}
	return engine.LoadSpeculativeModel(
		engine.Options{
			ModelPath:         targetPath,
			GPUSpec:           opts.gpu,
			MaxContext:        maxCtx,
			MaxBatch:          maxBatch,
			EnablePrefixCache: enablePrefixCache,
			Tokenizer:         tok,
		},
		engine.Options{
			ModelPath:         draftPath,
			GPUSpec:           opts.gpu,
			MaxContext:        maxCtx,
			MaxBatch:          maxBatch,
			EnablePrefixCache: enablePrefixCache,
			Tokenizer:         tok,
		},
	)
}

func preloadPlanPrompts(opts cliOpts, plan *docconv.PreparedDocument, sp *profile.SessionProfile) (modelPath string, tok *tokenizer.Tokenizer, tokMS float64, promptIDs [][]int32, effCtx int, err error) {
	modelPath, err = modelpath.Resolve(modelpath.Options{
		Size:      opts.model,
		ModelPath: opts.modelPath,
		ModelDir:  opts.modelDir,
	})
	if err != nil {
		return "", nil, 0, nil, 0, err
	}
	tok, tokMS, err = engine.LoadTokenizer(modelPath)
	if err != nil {
		return "", nil, 0, nil, 0, fmt.Errorf("tokenizer init failed: %w", err)
	}
	var maxPromptTok int
	promptIDs, maxPromptTok, err = encodePlanPrompts(tok, plan, opts, sp)
	if err != nil {
		return "", nil, 0, nil, 0, err
	}
	effCtx = computeEffectiveCtx(maxPromptTok, opts.maxTokens, opts.maxCtx)
	return modelPath, tok, tokMS, promptIDs, effCtx, nil
}

func translatePlanWithSpeculative(ctx context.Context, opts cliOpts, plan *docconv.PreparedDocument, sp *profile.SessionProfile) (string, error) {
	_, tok, tokMS, promptIDs, effCtx, err := preloadPlanPrompts(opts, plan, sp)
	if err != nil {
		return "", err
	}
	effectiveBatch := max(1, min(plan.ChunkCount(), opts.maxBatch))
	se, err := loadSpeculativeWithCtx(opts, true, effCtx, effectiveBatch, tok)
	if err != nil {
		return "", fmt.Errorf("engine init failed: %w", err)
	}
	defer se.Close()
	sp.Load = se.LoadProfile()
	sp.Load.TokenizerBuildMS = tokMS
	sp.Infer.MaxBatch = effectiveBatch
	if effectiveBatch > 1 {
		sched := engine.NewSpeculativeBatchScheduler(se)
		defer sched.Close()
		runner := &genRunner{eng: se.Target(), gen: sched, maxTokens: opts.maxTokens}
		return translateChunksBatched(ctx, runner, sched, plan, promptIDs, sp)
	}
	runner := &genRunner{eng: se.Target(), gen: se, maxTokens: opts.maxTokens}
	return translateChunksSequential(ctx, runner, plan, promptIDs, sp)
}

func translatePlanStandard(ctx context.Context, opts cliOpts, plan *docconv.PreparedDocument, sp *profile.SessionProfile) (string, error) {
	modelPath, tok, tokMS, promptIDs, effCtx, err := preloadPlanPrompts(opts, plan, sp)
	if err != nil {
		return "", err
	}
	effectiveBatch := max(1, min(plan.ChunkCount(), opts.maxBatch))
	eng, err := engine.LoadModel(engine.Options{
		ModelPath:         modelPath,
		GPUSpec:           opts.gpu,
		MaxContext:        effCtx,
		MaxBatch:          effectiveBatch,
		EnablePrefixCache: true,
		Tokenizer:         tok,
	})
	if err != nil {
		return "", fmt.Errorf("engine init failed: %w", err)
	}
	defer eng.Close()
	sp.Load = eng.LoadProfile()
	sp.Load.TokenizerBuildMS = tokMS
	sp.Infer.MaxBatch = eng.MaxBatch
	if effectiveBatch > 1 {
		sched := engine.NewBatchScheduler(eng)
		defer sched.Close()
		runner := &genRunner{eng: eng, gen: sched, maxTokens: opts.maxTokens}
		return translateChunksBatched(ctx, runner, sched, plan, promptIDs, sp)
	}
	runner := &genRunner{eng: eng, gen: eng, maxTokens: opts.maxTokens}
	return translateChunksSequential(ctx, runner, plan, promptIDs, sp)
}

func runDocumentTranslate(ctx context.Context, opts cliOpts, src *docconv.Source, out io.Writer, sp *profile.SessionProfile, tWall time.Time) int {
	plan, err := docconv.PrepareDocument(src, opts.format, &sp.DocConv)
	if err != nil {
		fmt.Fprintf(os.Stderr, "ERROR: %v\n", err)
		return 1
	}
	var translated string
	switch {
	case plan.ChunkCount() == 0:
		translated, err = plan.Assemble(nil, &sp.DocConv)
	case opts.draftModel != "":
		translated, err = translatePlanWithSpeculative(ctx, opts, plan, sp)
	default:
		translated, err = translatePlanStandard(ctx, opts, plan, sp)
	}
	if err != nil {
		fmt.Fprintf(os.Stderr, "ERROR: %v\n", err)
		return 1
	}
	if opts.output != "" {
		if err := writeOutputFile(opts.output, translated); err != nil {
			fmt.Fprintf(os.Stderr, "ERROR: %v\n", err)
			return 1
		}
	} else {
		_, _ = io.WriteString(out, translated)
		if translated != "" && !strings.HasSuffix(translated, "\n") {
			_, _ = io.WriteString(out, "\n")
		}
	}
	sp.TotalWallMS = float64(time.Since(tWall).Microseconds()) / 1000.0
	if opts.showProfile {
		fmt.Fprint(os.Stderr, sp.FormatSummary())
	}
	return 0
}

func (r *genRunner) generate(ctx context.Context, promptIDs []int32, sink io.Writer, sp *profile.SessionProfile) (string, error) {
	dec := r.eng.Tokenizer.NewStreamDecoder(true)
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

	res, err := r.gen.Generate(ctx, engine.GenerateRequest{
		PromptIDs: promptIDs,
		MaxTokens: r.maxTokens,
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

	ctx, cancel := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer cancel()

	var sp profile.SessionProfile
	src, err := docconv.LoadSource(ctx, opts.input, in, &sp.DocConv)
	if err != nil {
		fmt.Fprintf(os.Stderr, "ERROR: %v\n", err)
		return 1
	}
	if strings.TrimSpace(string(src.Bytes)) == "" {
		fmt.Fprintf(os.Stderr, "ERROR: 入力テキストが空です\n")
		return 1
	}
	// Stream directly to stdout for plain-text single-chunk stdin invocations.
	if src.Kind == docconv.KindStdin && src.Format == docconv.FormatText && opts.output == "" && len([]rune(string(src.Bytes))) <= 2400 && !strings.Contains(string(src.Bytes), "\n\n") {
		prompt, err := pfml3.BuildPrompt(pfml3.Request{
			Text:       strings.TrimSpace(string(src.Bytes)),
			SourceLang: opts.from,
			TargetLang: opts.to,
			Form:       opts.form,
		})
		if err != nil {
			fmt.Fprintf(os.Stderr, "ERROR: %v\n", err)
			return 1
		}
		return runStreamPlainStdin(ctx, opts, prompt, out, &sp, tWall)
	}
	return runDocumentTranslate(ctx, opts, src, out, &sp, tWall)
}

func runStreamPlainStdin(ctx context.Context, opts cliOpts, prompt string, out io.Writer, sp *profile.SessionProfile, tWall time.Time) int {
	modelPath, err := modelpath.Resolve(modelpath.Options{
		Size:      opts.model,
		ModelPath: opts.modelPath,
		ModelDir:  opts.modelDir,
	})
	if err != nil {
		fmt.Fprintf(os.Stderr, "ERROR: %v\n", err)
		return 1
	}
	tok, tokMS, err := engine.LoadTokenizer(modelPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "ERROR: tokenizer init failed: %v\n", err)
		return 1
	}
	tEnc := time.Now()
	promptIDs := tok.Encode(prompt, true)
	sp.Tokenize.EncodeCalls = 1
	sp.Tokenize.EncodeTokens = int64(len(promptIDs))
	sp.Tokenize.EncodeMS = float64(time.Since(tEnc).Microseconds()) / 1000.0
	effCtx := computeEffectiveCtx(len(promptIDs), opts.maxTokens, opts.maxCtx)

	var runner *genRunner
	if opts.draftModel != "" {
		se, err := loadSpeculativeWithCtx(opts, false, effCtx, 1, tok)
		if err != nil {
			fmt.Fprintf(os.Stderr, "ERROR: engine init failed: %v\n", err)
			return 1
		}
		defer se.Close()
		sp.Load = se.LoadProfile()
		sp.Load.TokenizerBuildMS = tokMS
		runner = &genRunner{eng: se.Target(), gen: se, maxTokens: opts.maxTokens}
	} else {
		eng, err := engine.LoadModel(engine.Options{
			ModelPath:  modelPath,
			GPUSpec:    opts.gpu,
			MaxContext: effCtx,
			Tokenizer:  tok,
		})
		if err != nil {
			fmt.Fprintf(os.Stderr, "ERROR: engine init failed: %v\n", err)
			return 1
		}
		defer eng.Close()
		sp.Load = eng.LoadProfile()
		sp.Load.TokenizerBuildMS = tokMS
		runner = &genRunner{eng: eng, gen: eng, maxTokens: opts.maxTokens}
	}

	translated, err := runner.generate(ctx, promptIDs, out, sp)
	if err != nil {
		fmt.Fprintf(os.Stderr, "ERROR: translation failed: %v\n", err)
		return 1
	}
	if translated != "" && !strings.HasSuffix(translated, "\n") {
		_, _ = io.WriteString(out, "\n")
	}
	sp.TotalWallMS = float64(time.Since(tWall).Microseconds()) / 1000.0
	if opts.showProfile {
		fmt.Fprint(os.Stderr, sp.FormatSummary())
	}
	return 0
}
