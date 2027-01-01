package main

import "testing"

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
}
