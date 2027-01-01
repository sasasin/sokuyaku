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
}
