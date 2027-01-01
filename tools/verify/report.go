package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
)

// FatalSignalHit records a Go runtime fatal error or OS crash signal in a step log.
type FatalSignalHit struct {
	StepName string
	Reason   string
	Signal   string
	Frame    string
	Summary  string
}

type benchMetrics struct {
	PowerCapW    float64
	Overflow     bool
	FatalSignals []FatalSignalHit
	LoadMS       float64
	PrefillTPS   float64
	DecodeTPSB1  float64
	DecodeTPSB8  float64
	TTFTMS       float64
	OracleChecks []string
	Custom       map[string]float64
}

var (
	reBenchResult = regexp.MustCompile(`\[BENCH_RESULT\]\s+(.+)`)
	reOracleCheck = regexp.MustCompile(`\[ORACLE_CHECK\]\s+(.+)`)
	reOverflow    = regexp.MustCompile(`(?:^|\|\s*)Overflow=(true|false)`)
	reFatalError  = regexp.MustCompile(`^fatal error:\s*(.+)$`)
	reSignalCrash = regexp.MustCompile(`^\[signal\s+(SIG[A-Z0-9]+):[^\]]*\]`)
)

func parseKV(s string) map[string]string {
	out := make(map[string]string)
	for tok := range strings.FieldsSeq(s) {
		k, v, ok := strings.Cut(tok, "=")
		if ok {
			out[k] = v
		}
	}
	return out
}

func applyBenchResult(m *benchMetrics, line string) {
	kv := parseKV(line)
	if v, ok := kv["load_ms"]; ok {
		m.LoadMS, _ = strconv.ParseFloat(v, 64)
	}
	if v, ok := kv["prefill_tps"]; ok {
		m.PrefillTPS, _ = strconv.ParseFloat(v, 64)
	}
	if v, ok := kv["decode_tps_b1"]; ok {
		m.DecodeTPSB1, _ = strconv.ParseFloat(v, 64)
	}
	if v, ok := kv["decode_tps_b8"]; ok {
		m.DecodeTPSB8, _ = strconv.ParseFloat(v, 64)
	}
	if v, ok := kv["ttft_ms"]; ok {
		m.TTFTMS, _ = strconv.ParseFloat(v, 64)
	}
	for k, raw := range kv {
		if f, err := strconv.ParseFloat(raw, 64); err == nil {
			m.Custom[k] = f
		}
	}
}

func isRuntimeNoiseFrame(line string) bool {
	return strings.HasPrefix(line, "runtime.throw(") ||
		strings.HasPrefix(line, "runtime.sigpanic(") ||
		strings.HasPrefix(line, "internal/runtime/atomic.") ||
		strings.HasPrefix(line, "runtime.(*atomicMSpanPointer).")
}

func stripFrameArgs(line string) string {
	if !strings.HasSuffix(line, ")") {
		return line
	}
	depth := 0
	for i := len(line) - 1; i >= 0; i-- {
		switch line[i] {
		case ')':
			depth++
		case '(':
			depth--
			if depth == 0 {
				return line[:i]
			}
		}
	}
	return line
}

func findCrashTopFrame(lines []string, startIdx int) string {
	limit := min(startIdx+25, len(lines))
	inGoroutine := false
	for i := startIdx; i < limit; i++ {
		trim := strings.TrimSpace(lines[i])
		if strings.HasPrefix(trim, "goroutine ") {
			inGoroutine = true
			continue
		}
		if !inGoroutine || trim == "" || strings.HasPrefix(trim, "/") || strings.HasPrefix(trim, "created by ") {
			continue
		}
		if isRuntimeNoiseFrame(trim) {
			continue
		}
		return stripFrameArgs(trim)
	}
	return ""
}

func formatFatalSummary(hit FatalSignalHit) string {
	var parts []string
	if hit.Reason != "" {
		parts = append(parts, "fatal error: "+hit.Reason)
	}
	if hit.Signal != "" {
		parts = append(parts, hit.Signal)
	}
	if hit.Frame != "" {
		parts = append(parts, hit.Frame)
	}
	if len(parts) == 0 {
		return "runtime crash"
	}
	return strings.Join(parts, " / ")
}

func extractFatalSignals(stepName, text string) []FatalSignalHit {
	lines := strings.Split(text, "\n")
	var hits []FatalSignalHit
	for i := 0; i < len(lines); i++ {
		trim := strings.TrimSpace(lines[i])
		if m := reFatalError.FindStringSubmatch(trim); m != nil {
			hit := FatalSignalHit{StepName: stepName, Reason: strings.TrimSpace(m[1])}
			if i+1 < len(lines) {
				nextTrim := strings.TrimSpace(lines[i+1])
				if reSignalCrash.MatchString(nextTrim) {
					hit.Signal = nextTrim
					i++
				}
			}
			hit.Frame = findCrashTopFrame(lines, i+1)
			hit.Summary = formatFatalSummary(hit)
			hits = append(hits, hit)
			continue
		}
		if reSignalCrash.MatchString(trim) {
			hit := FatalSignalHit{
				StepName: stepName,
				Signal:   trim,
				Frame:    findCrashTopFrame(lines, i+1),
			}
			hit.Summary = formatFatalSummary(hit)
			hits = append(hits, hit)
		}
	}
	return hits
}

func scanStepLog(stepName string, m *benchMetrics, text string) {
	for _, match := range reOverflow.FindAllStringSubmatch(text, -1) {
		if match[1] == "true" {
			m.Overflow = true
		}
	}
	if hits := extractFatalSignals(stepName, text); len(hits) > 0 {
		m.FatalSignals = append(m.FatalSignals, hits...)
	}
	for _, match := range reOracleCheck.FindAllStringSubmatch(text, -1) {
		m.OracleChecks = append(m.OracleChecks, match[1])
	}
	for _, match := range reBenchResult.FindAllStringSubmatch(text, -1) {
		applyBenchResult(m, match[1])
	}
}

func parseMetrics(runDir string) (benchMetrics, runMeta, error) {
	m := benchMetrics{Custom: make(map[string]float64)}
	var meta runMeta
	mb, err := os.ReadFile(filepath.Join(runDir, "meta.json"))
	if err != nil {
		return m, meta, err
	}
	if err := json.Unmarshal(mb, &meta); err != nil {
		return m, meta, err
	}
	m.PowerCapW = meta.PowerCapW
	for _, st := range meta.Steps {
		data, err := os.ReadFile(filepath.Join(runDir, st.LogFile))
		if err != nil {
			continue
		}
		scanStepLog(st.Name, &m, string(data))
	}
	return m, meta, nil
}

func buildSummary(runDir string, meta runMeta) string {
	m, _, _ := parseMetrics(runDir)
	var b strings.Builder
	fmt.Fprintf(&b, "# verify summary (%s)\n\n", meta.Mode)
	fmt.Fprintf(&b, "- Commit: `%s` (dirty=%v)\n", meta.GitCommit, meta.GitDirty)
	fmt.Fprintf(&b, "- CPU: %s\n", meta.CPUModel)
	fmt.Fprintf(&b, "- GPU: %s | power1_cap: `%.0f W` | GPUProf: `%v`\n",
		meta.GPUName, meta.PowerCapW, meta.GPUProf)
	fmt.Fprintf(&b, "- Overflow: `%v`\n", m.Overflow)
	fmt.Fprintf(&b, "- FatalSignals: `%d`\n\n", len(m.FatalSignals))

	fmt.Fprintf(&b, "| Step | Status | Time (s) |\n| --- | --- | ---: |\n")
	for _, st := range meta.Steps {
		fmt.Fprintf(&b, "| `%s` | %s | %.2f |\n", st.Name, st.Status, st.DurationMS/1000.0)
	}
	if len(m.FatalSignals) > 0 {
		fmt.Fprintf(&b, "\n## Fatal Signals / Crashes\n\n")
		for _, h := range m.FatalSignals {
			fmt.Fprintf(&b, "- `%s`: %s\n", h.StepName, h.Summary)
		}
	}
	if len(m.OracleChecks) > 0 {
		fmt.Fprintf(&b, "\n## Oracle Checks\n\n")
		for _, it := range m.OracleChecks {
			fmt.Fprintf(&b, "- `%s`\n", it)
		}
	}
	if len(m.Custom) > 0 {
		fmt.Fprintf(&b, "\n## Benchmark Metrics\n\n")
		keys := make([]string, 0, len(m.Custom))
		for k := range m.Custom {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			fmt.Fprintf(&b, "- `%s`: `%.2f`\n", k, m.Custom[k])
		}
	}
	return b.String()
}

func formatDiff(baseDir, curDir string) (string, error) {
	bm, bMeta, err := parseMetrics(baseDir)
	if err != nil {
		return "", fmt.Errorf("reading %s: %w", baseDir, err)
	}
	cm, cMeta, err := parseMetrics(curDir)
	if err != nil {
		return "", fmt.Errorf("reading %s: %w", curDir, err)
	}
	if bm.PowerCapW != cm.PowerCapW {
		fmt.Fprintf(os.Stderr, "WARNING: power1_cap mismatch: base=%.0fW vs cur=%.0fW\n", bm.PowerCapW, cm.PowerCapW)
	}
	if bMeta.GPUProf != cMeta.GPUProf {
		fmt.Fprintf(os.Stderr, "WARNING: GPUProf mismatch: base=%v vs cur=%v\n", bMeta.GPUProf, cMeta.GPUProf)
	}
	if bm.Overflow || cm.Overflow {
		fmt.Fprintf(os.Stderr, "WARNING: Overflow detected (base=%v cur=%v); do not trust diff\n", bm.Overflow, cm.Overflow)
	}

	var b strings.Builder
	fmt.Fprintf(&b, "Diff: %s (%s) -> %s (%s)\n", filepath.Base(baseDir), bMeta.GitCommit, filepath.Base(curDir), cMeta.GitCommit)
	for _, k := range []string{
		"load_ms", "prefill_tps", "prefill_512_tps", "prefill_2048_tps",
		"decode_tps_b1", "decode_tps_b8", "ttft_ms",
		"b8_wall_ms", "b8_agg_decode_tps", "b8_uniform_decode_tps", "b8_avg_ttft_ms",
		"b16_wall_ms", "b16_agg_decode_tps", "b16_uniform_decode_tps", "b16_avg_ttft_ms",
	} {
		bv, bok := bm.Custom[k]
		cv, cok := cm.Custom[k]
		if bok && cok && bv > 0 {
			pct := 100.0 * (cv - bv) / bv
			fmt.Fprintf(&b, "  %-23s %.2f -> %.2f (%+.1f%%)\n", k+":", bv, cv, pct)
		}
	}
	return b.String(), nil
}
