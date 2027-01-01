package main

import (
	"bytes"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/sasasin/sokuyaku/internal/benchdata"
	"github.com/sasasin/sokuyaku/internal/pfml3"
)

func TestParseArgsAndRun(t *testing.T) {
	if code := run([]string{"--version"}); code != 0 {
		t.Fatalf("run(--version) = %d, want 0", code)
	}
	if code := run([]string{"--help"}); code != 0 {
		t.Fatalf("run(--help) = %d, want 0", code)
	}
	if code := run([]string{"--unknown"}); code != 2 {
		t.Fatalf("run(--unknown) = %d, want 2", code)
	}
	opts, err := parseArgs([]string{"doctor", "--model", "2b", "--model-dir", "models", "--gpu=0", "--record-env"})
	if err != nil {
		t.Fatalf("parseArgs doctor: %v", err)
	}
	if opts.subcmd != "doctor" || opts.model != "2b" || opts.modelDir != "models" || opts.gpu != "0" || !opts.recordEnv {
		t.Fatalf("unexpected opts: %+v", opts)
	}

	topts, err := parseArgs([]string{
		"--from", "en", "--to", "ja", "--form", "plain",
		"-o", "out.txt", "--max-tokens=256", "--profile",
		"--cpuprofile", "cpu.prof", "--memprofile", "mem.prof",
	})
	if err != nil {
		t.Fatalf("parseArgs translate: %v", err)
	}
	if topts.from != "en" || topts.to != "ja" || topts.form != "plain" || topts.output != "out.txt" ||
		topts.maxTokens != 256 || !topts.showProfile || topts.cpuProfile != "cpu.prof" || topts.memProfile != "mem.prof" {
		t.Fatalf("unexpected translate opts: %+v", topts)
	}
	if _, err := parseArgs([]string{"--output", "out2.txt", "translate"}); err != nil {
		t.Fatalf("parseArgs --output translate: %v", err)
	}
	if _, err := parseArgs([]string{"--max-tokens", "0"}); err == nil {
		t.Fatal("expected error for --max-tokens 0")
	}
	if topts.maxBatch != 8 {
		t.Fatalf("default maxBatch = %d, want 8", topts.maxBatch)
	}
	for _, tc := range []struct {
		args []string
		want int
	}{
		{[]string{"--max-batch", "1"}, 1},
		{[]string{"--max-batch", "4"}, 4},
		{[]string{"--max-batch", "8"}, 8},
		{[]string{"--max-batch", "16"}, 16},
		{[]string{"--max-batch", "32"}, 32},
		{[]string{"--max-batch", "64"}, 64},
		{[]string{"--max-batch=4"}, 4},
	} {
		got, err := parseArgs(tc.args)
		if err != nil || got.maxBatch != tc.want {
			t.Fatalf("parseArgs(%v) = (%d, %v), want (%d, nil)", tc.args, got.maxBatch, err, tc.want)
		}
	}
	for _, bad := range []string{"0", "-1", "65", "abc"} {
		if _, err := parseArgs([]string{"--max-batch", bad}); err == nil {
			t.Fatalf("expected error for --max-batch %s", bad)
		}
	}
	for _, tc := range []struct {
		args []string
		want string
	}{
		{[]string{"--draft-model", "0.8b"}, "0.8b"},
		{[]string{"--draft-model=2b"}, "2b"},
		{[]string{"--draft-model", "8b"}, "8b"},
		{[]string{"--draft-model", "none"}, ""},
	} {
		got, err := parseArgs(tc.args)
		if err != nil || got.draftModel != tc.want {
			t.Fatalf("parseArgs(%v) = (%q, %v), want (%q, nil)", tc.args, got.draftModel, err, tc.want)
		}
	}
	for _, bad := range []string{"1b", "invalid"} {
		if _, err := parseArgs([]string{"--draft-model", bad}); err == nil {
			t.Fatalf("expected error for --draft-model %s", bad)
		}
	}
	sopts, err := parseArgs([]string{"serve", "--lazy-load", "--idle-unload", "300"})
	if err != nil {
		t.Fatalf("parseArgs serve lazy/idle: %v", err)
	}
	if !sopts.lazyLoad || sopts.idleUnload != 300 {
		t.Fatalf("unexpected serve opts: lazyLoad=%v idleUnload=%d", sopts.lazyLoad, sopts.idleUnload)
	}
	for _, tc := range []struct {
		args []string
		want int
	}{
		{[]string{"serve", "--idle-unload", "0"}, 0},
		{[]string{"serve", "--idle-unload=60"}, 60},
	} {
		got, err := parseArgs(tc.args)
		if err != nil || got.idleUnload != tc.want {
			t.Fatalf("parseArgs(%v) = (%d, %v), want (%d, nil)", tc.args, got.idleUnload, err, tc.want)
		}
	}
	for _, bad := range []string{"-1", "abc"} {
		if _, err := parseArgs([]string{"serve", "--idle-unload", bad}); err == nil {
			t.Fatalf("expected error for --idle-unload %s", bad)
		}
	}
}

func TestResolveServeModelPathMissingFile(t *testing.T) {
	missing := filepath.Join(t.TempDir(), "does-not-exist.gguf")
	opts, err := parseArgs([]string{"serve", "--lazy-load", "--model-path", missing})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := resolveServeModelPath(opts); err == nil {
		t.Fatal("expected error for missing --model-path")
	}
}

func TestComputeEffectiveCtx(t *testing.T) {
	cases := []struct {
		prompt, maxTok, maxCtx, want int
	}{
		{50, 256, 16384, 512},
		{512, 2048, 16384, 2560},
		{1, 10, 16384, 256},
		{100, 2048, 16384, 2304},
		{20000, 2048, 16384, 16384},
		{50, 256, 128, 128},
		{50, 256, 0, 512},
	}
	for _, tc := range cases {
		if got := computeEffectiveCtx(tc.prompt, tc.maxTok, tc.maxCtx); got != tc.want {
			t.Errorf("computeEffectiveCtx(%d, %d, %d) = %d, want %d", tc.prompt, tc.maxTok, tc.maxCtx, got, tc.want)
		}
	}
}

func TestCLIStopFilter(t *testing.T) {
	f := newCLIStopFilter(pfml3.StopTokens)
	var out strings.Builder
	for _, chunk := range []string{"こんにちは", "<|plamo:", "tag|>extra"} {
		emit, hit := f.push(chunk)
		out.WriteString(emit)
		if hit {
			break
		}
	}
	if got := out.String(); got != "こんにちは" {
		t.Fatalf("got %q, want %q", got, "こんにちは")
	}
}

func TestTranslateCLIWithVulkan08B(t *testing.T) {
	if testing.Short() {
		t.Skip("requires Vulkan GPU and 0.8b model")
	}
	var stdout bytes.Buffer
	opts, err := parseArgs([]string{"--model", "0.8b", "--from", "en", "--to", "ja", "--form", "plain", "--max-tokens", "64"})
	if err != nil {
		t.Fatal(err)
	}
	code := runTranslate(opts, strings.NewReader("The sensor did not respond within the timeout window.\n"), &stdout)
	if code != 0 {
		t.Fatalf("runTranslate stdout exited %d", code)
	}
	got := stdout.String()
	if strings.TrimSpace(got) == "" || strings.Contains(got, "<|plamo:") {
		t.Fatalf("unexpected stdout translation: %q", got)
	}

	outPath := filepath.Join(t.TempDir(), "translated.txt")
	opts.output = outPath
	stdout.Reset()
	if code := runTranslate(opts, strings.NewReader("Hello world."), &stdout); code != 0 {
		t.Fatalf("runTranslate -o exited %d", code)
	}
	raw, err := os.ReadFile(outPath)
	if err != nil {
		t.Fatal(err)
	}
	if strings.TrimSpace(string(raw)) == "" || strings.Contains(string(raw), "<|plamo:") {
		t.Fatalf("unexpected file translation: %q", string(raw))
	}
}

func TestTranslateCLISpeculativeExactMatch08B(t *testing.T) {
	if testing.Short() {
		t.Skip("requires Vulkan GPU and 0.8b model")
	}
	runPair := func(input string, useFile bool) (base, spec string) {
		t.Helper()
		tmpDir := t.TempDir()
		runOne := func(extra []string) string {
			args := append([]string{"--model", "0.8b", "--from", "en", "--to", "ja", "--form", "plain", "--max-tokens", "128"}, extra...)
			var inBuf *strings.Reader
			var outFile string
			if useFile {
				inPath := filepath.Join(tmpDir, "in.txt")
				outFile = filepath.Join(tmpDir, "out.txt")
				if err := os.WriteFile(inPath, []byte(input), 0o600); err != nil {
					t.Fatal(err)
				}
				args = append(args, "-o", outFile, inPath)
				inBuf = strings.NewReader("")
			} else {
				inBuf = strings.NewReader(input)
			}
			opts, err := parseArgs(args)
			if err != nil {
				t.Fatal(err)
			}
			var stdout bytes.Buffer
			if code := runTranslate(opts, inBuf, &stdout); code != 0 {
				t.Fatalf("runTranslate(%v) exited %d", args, code)
			}
			if useFile {
				raw, err := os.ReadFile(outFile)
				if err != nil {
					t.Fatal(err)
				}
				return string(raw)
			}
			return stdout.String()
		}
		return runOne(nil), runOne([]string{"--draft-model", "0.8b"})
	}

	b1, s1 := runPair("The sensor did not respond within the timeout window.\n", false)
	if b1 != s1 {
		t.Fatalf("plain stdin mismatch:\nbase=%q\nspec=%q", b1, s1)
	}
	twoPara := "The sensor did not respond within the timeout window.\n\nKeep the codebase lean and maintainable.\n"
	b2, s2 := runPair(twoPara, true)
	if b2 != s2 {
		t.Fatalf("2-paragraph file mismatch:\nbase=%q\nspec=%q", b2, s2)
	}
}

func TestTranslateCLISpeculative2BAnd8BExactMatch(t *testing.T) {
	if testing.Short() || os.Getenv("SOKUYAKU_FULL_GATE") != "1" {
		t.Skip("set SOKUYAKU_FULL_GATE=1 (and omit -short) to run 2b/8b speculative CLI parity tests")
	}
	var longText string
	for _, c := range benchdata.Corpus() {
		if c.ID == "en_ja_long" {
			longText = c.SourceText
			break
		}
	}
	if longText == "" {
		t.Fatal("en_ja_long missing from benchdata.Corpus()")
	}
	for _, model := range []string{"2b", "8b"} {
		t.Run(model, func(t *testing.T) {
			runOne := func(draft string) (string, time.Duration) {
				args := []string{"--model", model, "--from", "en", "--to", "ja", "--form", "plain", "--max-tokens", "512"}
				if draft != "" {
					args = append(args, "--draft-model", draft)
				}
				opts, err := parseArgs(args)
				if err != nil {
					t.Fatal(err)
				}
				var stdout bytes.Buffer
				t0 := time.Now()
				if code := runTranslate(opts, strings.NewReader(longText+"\n"), &stdout); code != 0 {
					t.Fatalf("runTranslate(%v) exited %d", args, code)
				}
				return stdout.String(), time.Since(t0)
			}
			baseOut, baseDur := runOne("")
			specOut, specDur := runOne("0.8b")
			if baseOut != specOut {
				t.Fatalf("[%s] CLI speculative mismatch:\nbase=%q\nspec=%q", model, baseOut, specOut)
			}
			t.Logf("[CLI_SPEC] target=%s exact_match=true base_wall=%s spec_wall=%s (includes model load)", model, baseDur.Round(time.Millisecond), specDur.Round(time.Millisecond))
		})
	}
}

func TestTranslateCLIRejectsUnsupportedFormat(t *testing.T) {
	binPath := filepath.Join(t.TempDir(), "sample.bin")
	if err := os.WriteFile(binPath, []byte("\x89PNG\r\n\x1a\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	opts, err := parseArgs([]string{binPath})
	if err != nil {
		t.Fatal(err)
	}
	var stdout bytes.Buffer
	if code := runTranslate(opts, strings.NewReader(""), &stdout); code != 1 {
		t.Fatalf("runTranslate(binary) = %d, want 1", code)
	}
	if stdout.Len() != 0 {
		t.Fatalf("expected empty stdout for rejected input, got %q", stdout.String())
	}
}

func TestTranslateCLICodeOnlyMarkdownNoModel(t *testing.T) {
	mdPath := filepath.Join(t.TempDir(), "codeonly.md")
	codeBlock := "```sh\necho keep\n```"
	if err := os.WriteFile(mdPath, []byte(codeBlock+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	opts, err := parseArgs([]string{mdPath})
	if err != nil {
		t.Fatal(err)
	}
	var stdout bytes.Buffer
	if code := runTranslate(opts, strings.NewReader(""), &stdout); code != 0 {
		t.Fatalf("runTranslate(code-only MD) = %d, want 0", code)
	}
	if !strings.Contains(stdout.String(), codeBlock) {
		t.Fatalf("stdout missing verbatim code block %q:\n%s", codeBlock, stdout.String())
	}
}

func TestTranslateCLI64ChunkMarkdownScaling08B(t *testing.T) {
	if testing.Short() {
		t.Skip("requires Vulkan GPU and 0.8b model")
	}
	var enTexts []string
	for _, c := range benchdata.Corpus() {
		if strings.HasPrefix(c.ID, "en_ja_") {
			enTexts = append(enTexts, c.SourceText)
		}
	}
	if len(enTexts) == 0 {
		t.Fatal("no en_ja_* entries in benchdata.Corpus()")
	}
	paras := make([]string, 64)
	for i := range paras {
		paras[i] = enTexts[i%len(enTexts)]
	}
	tmpDir := t.TempDir()
	mdPath := filepath.Join(tmpDir, "doc64.md")
	if err := os.WriteFile(mdPath, []byte(strings.Join(paras, "\n\n")), 0o600); err != nil {
		t.Fatal(err)
	}

	var baseOut []byte
	var baseMS float64
	for _, b := range []int{1, 8, 16, 32, 64} {
		outPath := filepath.Join(tmpDir, fmt.Sprintf("out_%d.md", b))
		opts, err := parseArgs([]string{
			"--model", "0.8b", "--from", "en", "--to", "ja", "--form", "plain",
			"--max-tokens", "64", "--max-batch", strconv.Itoa(b), "-o", outPath, mdPath,
		})
		if err != nil {
			t.Fatal(err)
		}
		var stdout bytes.Buffer
		t0 := time.Now()
		if code := runTranslate(opts, strings.NewReader(""), &stdout); code != 0 {
			t.Fatalf("runTranslate B=%d exited %d", b, code)
		}
		wallMS := float64(time.Since(t0).Microseconds()) / 1000.0
		got, err := os.ReadFile(outPath)
		if err != nil {
			t.Fatal(err)
		}
		if b == 1 {
			baseOut = got
			baseMS = wallMS
		} else if !bytes.Equal(got, baseOut) {
			t.Fatalf("64-chunk Markdown output mismatch at B=%d vs B=1 (got=%dB want=%dB)", b, len(got), len(baseOut))
		}
		t.Logf("[MD_64CHUNK_08B] B=%d wall_ms=%.2f speedup=%.2fx", b, wallMS, baseMS/wallMS)
	}
}

func TestTranslateCLISpeculativeMarkdownBatched8B(t *testing.T) {
	if testing.Short() || os.Getenv("SOKUYAKU_FULL_GATE") != "1" {
		t.Skip("set SOKUYAKU_FULL_GATE=1 (and omit -short) to run 8b batched speculative Markdown test")
	}
	var enTexts []string
	for _, c := range benchdata.Corpus() {
		if strings.HasPrefix(c.ID, "en_ja_") {
			enTexts = append(enTexts, c.SourceText)
		}
	}
	paras := make([]string, 16)
	for i := range paras {
		paras[i] = enTexts[i%len(enTexts)]
	}
	tmpDir := t.TempDir()
	mdPath := filepath.Join(tmpDir, "doc16.md")
	if err := os.WriteFile(mdPath, []byte(strings.Join(paras, "\n\n")), 0o600); err != nil {
		t.Fatal(err)
	}

	runOne := func(draft, tag string) ([]byte, float64) {
		outPath := filepath.Join(tmpDir, tag+".md")
		args := []string{
			"--model", "8b", "--from", "en", "--to", "ja", "--form", "plain",
			"--max-tokens", "64", "--max-batch", "16", "-o", outPath,
		}
		if draft != "" {
			args = append(args, "--draft-model", draft)
		}
		args = append(args, mdPath)
		opts, err := parseArgs(args)
		if err != nil {
			t.Fatal(err)
		}
		var stdout bytes.Buffer
		t0 := time.Now()
		if code := runTranslate(opts, strings.NewReader(""), &stdout); code != 0 {
			t.Fatalf("runTranslate(%s) exited %d", tag, code)
		}
		wallMS := float64(time.Since(t0).Microseconds()) / 1000.0
		got, err := os.ReadFile(outPath)
		if err != nil {
			t.Fatal(err)
		}
		return got, wallMS
	}

	baseOut, baseMS := runOne("", "base")
	specOut, specMS := runOne("0.8b", "spec")
	if !bytes.Equal(specOut, baseOut) {
		t.Fatalf("8b batched speculative Markdown mismatch (spec=%dB base=%dB)", len(specOut), len(baseOut))
	}
	t.Logf("[CLI_SPEC_MD_8B] base_wall_ms=%.2f spec_wall_ms=%.2f speedup=%.2fx (includes model load)", baseMS, specMS, baseMS/specMS)
}
