package main

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

func cmdGate(args []string) int {
	fast := false
	envCheck := false
	full := false
	for _, arg := range args {
		switch arg {
		case "--fast":
			fast = true
		case "--env-check":
			envCheck = true
		case "--full":
			full = true
		}
	}

	steps := []stepSpec{
		{name: "vet", args: []string{"go", "vet", "./..."}},
		{name: "short", args: []string{"go", "test", "-short", "-count=1", "./..."}},
	}
	if envCheck {
		steps = append([]stepSpec{
			{name: "env_fingerprint", args: []string{"sh", "-c", "go version && (command -v spirv-val >/dev/null 2>&1 && spirv-val --version | head -n 1 || echo spirv-val=missing) && (ldconfig -p 2>/dev/null | grep -m1 libvulkan.so.1 || echo libvulkan=unknown)"}},
			{name: "env_doctor", args: []string{"go", "run", "./cmd/sokuyaku", "doctor", "--record-env"}},
		}, steps...)
		steps = append(steps,
			stepSpec{name: "vk", args: []string{"go", "test", "-v", "-count=1", "./internal/vk/..."}},
			stepSpec{name: "spirv", args: []string{"go", "test", "-v", "-count=1", "./internal/spirv/..."}},
			stepSpec{name: "gguf", args: []string{"go", "test", "-v", "-count=1", "./internal/gguf/..."}},
		)
		return runSteps("gate-env-check", false, steps)
	}
	if !fast {
		steps = append(steps,
			stepSpec{name: "vk", args: []string{"go", "test", "-v", "-count=1", "./internal/vk/..."}},
			stepSpec{name: "spirv", args: []string{"go", "test", "-v", "-count=1", "./internal/spirv/..."}},
			stepSpec{name: "gguf", args: []string{"go", "test", "-v", "-count=1", "./internal/gguf/..."}},
			stepSpec{name: "tokenizer", args: []string{"go", "test", "-v", "-count=1", "./internal/tokenizer/..."}},
			stepSpec{name: "quant", args: []string{"go", "test", "-v", "-count=1", "./internal/quant/..."}},
			stepSpec{name: "oracle", args: []string{"go", "test", "-v", "-count=1", "./internal/oracle/..."}},
			stepSpec{name: "engine", args: []string{"go", "test", "-v", "-count=1", "./internal/engine/..."}},
			stepSpec{name: "docconv", args: []string{"go", "test", "-v", "-count=1", "./internal/docconv/..."}},
			stepSpec{name: "server", args: []string{"go", "test", "-v", "-count=1", "./internal/server/..."}},
			stepSpec{name: "cli", args: []string{"go", "test", "-v", "-count=1", "./cmd/sokuyaku/..."}},
		)
	}
	if full {
		steps = append(steps, stepSpec{
			name: "multimodel",
			args: []string{"go", "test", "-v", "-count=1", "-run", "^TestFullGate(2B|8B)$", "./internal/engine/..."},
			env:  []string{"SOKUYAKU_FULL_GATE=1"},
		})
	}
	mode := "gate"
	if fast {
		mode = "gate-fast"
	} else if full {
		mode = "gate-full"
	}
	return runSteps(mode, false, steps)
}

func cmdBench(args []string) int {
	prof := false
	all := false
	for _, arg := range args {
		switch arg {
		case "--prof":
			prof = true
		case "--all":
			all = true
		}
	}
	env := []string{"SOKUYAKU_GPUPROF=0"}
	mode := "bench"
	if prof {
		mode = "bench-prof"
		env = []string{"SOKUYAKU_GPUPROF=1"}
	} else if all {
		mode = "bench-all"
	}
	runPat := "TestBench08B"
	if all {
		runPat = "^TestBench(08B|2B|8B)$"
	}
	steps := []stepSpec{
		{name: "bench_08b", args: []string{"go", "test", "-v", "-count=1", "-run", runPat, "./internal/engine/..."}, env: env},
	}
	if all {
		steps[0].name = "bench_all"
	}
	if strings.EqualFold(mode, "bench-prof") {
		steps[0].env = append([]string{"SOKUYAKU_GPUPROF=1"}, env...)
	}
	return runSteps(mode, prof, steps)
}

func cmdReport(args []string) int {
	if len(args) == 3 && args[0] == "--diff" {
		out, err := formatDiff(args[1], args[2])
		if err != nil {
			fmt.Fprintf(os.Stderr, "ERROR %v\n", err)
			return 1
		}
		fmt.Print(out)
		return 0
	}
	latest := filepath.Join("verifylogs", "latest")
	data, err := os.ReadFile(filepath.Join(latest, "summary.md"))
	if err != nil {
		fmt.Fprintf(os.Stderr, "ERROR reading %s/summary.md: %v\n", latest, err)
		return 1
	}
	fmt.Print(string(data))
	return 0
}

func usage() {
	fmt.Fprintln(os.Stderr, "usage: go run ./tools/verify <gate [--fast | --env-check | --full] | bench [--prof] [--all] | report [--diff BASE CUR]>")
}

func main() {
	_ = loadDotEnv(".env")
	if len(os.Args) < 2 {
		usage()
		os.Exit(2)
	}
	switch os.Args[1] {
	case "gate":
		os.Exit(cmdGate(os.Args[2:]))
	case "bench":
		os.Exit(cmdBench(os.Args[2:]))
	case "report":
		os.Exit(cmdReport(os.Args[2:]))
	default:
		usage()
		os.Exit(2)
	}
}
