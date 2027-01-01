package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestParseMetricsAndSummary(t *testing.T) {
	dir := t.TempDir()
	meta := runMeta{
		Timestamp: "2027-01-01T00:00:00Z",
		Mode:      "bench",
		GitCommit: "abc1234",
		GPUName:   "AMD Radeon AI PRO R9700 (gfx1201)",
		CPUModel:  "Test CPU",
		PowerCapW: 275,
		Steps: []stepMeta{
			{Name: "infer_bench", Cmd: "go test", Status: "PASS", DurationMS: 1234.5, LogFile: "01_infer_bench.log"},
		},
	}
	mb, err := json.Marshal(meta)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "meta.json"), mb, 0o600); err != nil {
		t.Fatal(err)
	}
	logBody := strings.Join([]string{
		"[BENCH_RESULT] load_ms=120.5 prefill_tps=4000.0 decode_tps_b1=250.0 decode_tps_b8=1200.0 ttft_ms=15.0",
		"[ORACLE_CHECK] model=0.8b cos=0.99999 top1_match=1.0",
		"Overflow=false",
	}, "\n")
	if err := os.WriteFile(filepath.Join(dir, "01_infer_bench.log"), []byte(logBody), 0o600); err != nil {
		t.Fatal(err)
	}

	m, _, err := parseMetrics(dir)
	if err != nil {
		t.Fatalf("parseMetrics: %v", err)
	}
	if m.DecodeTPSB1 != 250.0 || m.DecodeTPSB8 != 1200.0 || m.Overflow {
		t.Fatalf("unexpected benchMetrics: %+v", m)
	}
	sum := buildSummary(dir, meta)
	for _, want := range []string{"# verify summary (bench)", "decode_tps_b8", "Oracle Checks"} {
		if !strings.Contains(sum, want) {
			t.Errorf("summary missing %q:\n%s", want, sum)
		}
	}
	diff, err := formatDiff(dir, dir)
	if err != nil {
		t.Fatalf("formatDiff: %v", err)
	}
	if !strings.Contains(diff, "decode_tps_b8:") || !strings.Contains(diff, "1200.00 -> 1200.00 (+0.0%)") {
		t.Errorf("unexpected diff output:\n%s", diff)
	}
}

func TestExtractFatalSignals(t *testing.T) {
	logText := strings.Join([]string{
		"unexpected fault address 0x0",
		"fatal error: fault",
		"[signal SIGSEGV: segmentation violation code=0x1 addr=0x0 pc=0x1234]",
		"",
		"goroutine 1 [running]:",
		"runtime.throw({0x1, 0x2})",
		"runtime.sigpanic()",
		"runtime.(*spanSet).pop(0x10)",
		"/usr/local/go/src/runtime/mspanset.go:120 +0x40",
	}, "\n")
	hits := extractFatalSignals("oracle_step", logText)
	if len(hits) != 1 {
		t.Fatalf("got %d hits, want 1: %+v", len(hits), hits)
	}
	h := hits[0]
	if h.StepName != "oracle_step" || h.Reason != "fault" || !strings.Contains(h.Signal, "SIGSEGV") || h.Frame != "runtime.(*spanSet).pop" {
		t.Fatalf("unexpected hit: %+v", h)
	}
}
