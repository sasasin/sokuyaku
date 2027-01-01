package main

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"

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
		{[]string{"--max-batch=4"}, 4},
	} {
		got, err := parseArgs(tc.args)
		if err != nil || got.maxBatch != tc.want {
			t.Fatalf("parseArgs(%v) = (%d, %v), want (%d, nil)", tc.args, got.maxBatch, err, tc.want)
		}
	}
	for _, bad := range []string{"0", "-1", "9", "abc"} {
		if _, err := parseArgs([]string{"--max-batch", bad}); err == nil {
			t.Fatalf("expected error for --max-batch %s", bad)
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
