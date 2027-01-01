package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"
)

type stepMeta struct {
	Name       string  `json:"name"`
	Cmd        string  `json:"cmd"`
	Status     string  `json:"status"`
	DurationMS float64 `json:"duration_ms"`
	LogFile    string  `json:"log_file"`
}

type runMeta struct {
	Timestamp string     `json:"timestamp"`
	Mode      string     `json:"mode"`
	GitCommit string     `json:"git_commit"`
	GitDirty  bool       `json:"git_dirty"`
	GPUName   string     `json:"gpu_name"`
	CPUModel  string     `json:"cpu_model"`
	PowerCapW float64    `json:"power_cap_w"`
	GPUProf   bool       `json:"gpu_prof"`
	Steps     []stepMeta `json:"steps"`
}

type stepSpec struct {
	name string
	args []string
	env  []string
}

func readTrim(path string) string {
	b, err := os.ReadFile(path)
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(b))
}

func detectPowerCapW() float64 {
	matches, _ := filepath.Glob("/sys/class/drm/card*/device")
	for _, d := range matches {
		if readTrim(filepath.Join(d, "vendor")) != "0x1002" {
			continue
		}
		hwmons, _ := filepath.Glob(filepath.Join(d, "hwmon", "hwmon*"))
		for _, h := range hwmons {
			if s := readTrim(filepath.Join(h, "power1_cap")); s != "" {
				if uw, err := strconv.ParseFloat(s, 64); err == nil {
					return uw / 1e6
				}
			}
		}
	}
	return 0
}

func detectCPUModel() string {
	b, err := os.ReadFile("/proc/cpuinfo")
	if err != nil {
		return "unknown"
	}
	for line := range strings.SplitSeq(string(b), "\n") {
		if strings.HasPrefix(line, "model name") {
			if _, val, ok := strings.Cut(line, ":"); ok {
				return strings.TrimSpace(val)
			}
		}
	}
	return "unknown"
}

func gitInfo() (sha string, dirty bool) {
	out, err := exec.CommandContext(context.Background(), "git", "rev-parse", "--short", "HEAD").Output()
	if err == nil {
		sha = strings.TrimSpace(string(out))
	} else {
		sha = "nogit"
	}
	st, err := exec.CommandContext(context.Background(), "git", "status", "--porcelain").Output()
	if err == nil && len(bytes.TrimSpace(st)) > 0 {
		dirty = true
	}
	return sha, dirty
}

func acquireLock(logsRoot string) (*os.File, error) {
	if err := os.MkdirAll(logsRoot, 0o755); err != nil {
		return nil, err
	}
	lockPath := filepath.Join(logsRoot, ".lock")
	f, err := os.OpenFile(lockPath, os.O_CREATE|os.O_RDWR, 0o644)
	if err != nil {
		return nil, err
	}
	if err := syscall.Flock(int(f.Fd()), syscall.LOCK_EX); err != nil {
		_ = f.Close()
		return nil, err
	}
	return f, nil
}

func updateLatestLink(logsRoot, runDir string) {
	latest := filepath.Join(logsRoot, "latest")
	_ = os.Remove(latest)
	_ = os.Symlink(filepath.Base(runDir), latest)
}

func executeStep(runDir string, idx, total int, st stepSpec) (stepMeta, error) {
	logName := fmt.Sprintf("%02d_%s.log", idx+1, st.name)
	logPath := filepath.Join(runDir, logName)
	lf, err := os.Create(logPath)
	if err != nil {
		return stepMeta{}, fmt.Errorf("create log %s: %w", logPath, err)
	}

	cmd := exec.CommandContext(context.Background(), st.args[0], st.args[1:]...)
	cmd.Env = append(os.Environ(), st.env...)
	mw := io.MultiWriter(os.Stdout, lf)
	cmd.Stdout = mw
	cmd.Stderr = mw

	fmt.Printf("\n[%d/%d] === %s ===\n", idx+1, total, st.name)
	t0 := time.Now()
	runErr := cmd.Run()
	dt := time.Since(t0)
	_ = lf.Close()

	status := "PASS"
	if runErr != nil {
		status = "FAIL"
	}
	return stepMeta{
		Name:       st.name,
		Cmd:        strings.Join(st.args, " "),
		Status:     status,
		DurationMS: float64(dt.Microseconds()) / 1000.0,
		LogFile:    logName,
	}, runErr
}

func runSteps(mode string, prof bool, steps []stepSpec) int {
	logsRoot := "verifylogs"
	lock, err := acquireLock(logsRoot)
	if err != nil {
		fmt.Fprintf(os.Stderr, "ERROR: lock failed: %v\n", err)
		return 1
	}
	defer func() {
		_ = syscall.Flock(int(lock.Fd()), syscall.LOCK_UN)
		_ = lock.Close()
	}()

	now := time.Now()
	sha, dirty := gitInfo()
	runDir := filepath.Join(logsRoot, fmt.Sprintf("%s_%s_%s", now.Format("20060102_150405"), sha, mode))
	if err := os.MkdirAll(runDir, 0o755); err != nil {
		fmt.Fprintf(os.Stderr, "ERROR: mkdir %s: %v\n", runDir, err)
		return 1
	}

	meta := runMeta{
		Timestamp: now.Format(time.RFC3339),
		Mode:      mode,
		GitCommit: sha,
		GitDirty:  dirty,
		GPUName:   "AMD Radeon AI PRO R9700 (gfx1201)",
		CPUModel:  detectCPUModel(),
		PowerCapW: detectPowerCapW(),
		GPUProf:   prof,
	}

	failed := 0
	for i, st := range steps {
		sm, runErr := executeStep(runDir, i, len(steps), st)
		if sm.Name == "" && runErr != nil {
			fmt.Fprintf(os.Stderr, "ERROR: %v\n", runErr)
			return 1
		}
		meta.Steps = append(meta.Steps, sm)
		if runErr != nil {
			failed++
			fmt.Fprintf(os.Stderr, "STEP FAILED: %s (%v)\n", st.name, runErr)
			break
		}
	}

	mb, _ := json.MarshalIndent(meta, "", "  ")
	_ = os.WriteFile(filepath.Join(runDir, "meta.json"), append(mb, '\n'), 0o644)

	summary := buildSummary(runDir, meta)
	_ = os.WriteFile(filepath.Join(runDir, "summary.md"), []byte(summary), 0o644)
	updateLatestLink(logsRoot, runDir)

	fmt.Printf("\n%s\nSaved logs: %s\n", summary, runDir)
	if failed > 0 {
		return 1
	}
	return 0
}
