package main

import (
	"bytes"
	"context"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"testing"
)

// bannedLegacyTerms flags retired/sibling project names in non-test source and docs.
var bannedLegacyTerms = []string{
	"translate-cli",
	"ftcn-ocr",
	"ftcn",
	"shahon",
	"sinference",
}

// allowedProdEnvVars enumerates every os.Getenv("<KEY>") allowed in non-test Go code.
var allowedProdEnvVars = map[string]string{
	"SOKUYAKU_MODEL_DIR": "Directory containing Q4_K_M GGUF model files",
	"SOKUYAKU_GPU":       "Vulkan GPU index or name substring override",
	"SOKUYAKU_GPUPROF":   "Enable 10 ns Vulkan GPUProfiler when set to 1",
	"HF_HOME":            "Hugging Face cache base directory",
}

var reLocalPath = regexp.MustCompile(`(?:/home/[A-Za-z0-9_.-]+|/Users/[A-Za-z0-9_.-]+|/mnt/[A-Za-z0-9_.-]+)`)

func findHardcodedLocalPaths(root string) ([]string, error) {
	var violations []string
	err := filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			if shouldSkipDir(d.Name()) {
				return filepath.SkipDir
			}
			return nil
		}
		ext := filepath.Ext(d.Name())
		if ext != ".go" && ext != ".c" && ext != ".h" && ext != ".md" {
			return nil
		}
		rel, err := filepath.Rel(root, path)
		if err != nil {
			rel = path
		}
		rel = filepath.ToSlash(rel)
		raw, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		for i, line := range strings.Split(string(raw), "\n") {
			if m := reLocalPath.FindString(line); m != "" {
				violations = append(violations, fmt.Sprintf("%s:%d: hardcoded local path %q", rel, i+1, m))
			}
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	sort.Strings(violations)
	return violations, nil
}

func scanLegacyTermsInFile(root, path string) ([]string, error) {
	rel, err := filepath.Rel(root, path)
	if err != nil {
		rel = path
	}
	rel = filepath.ToSlash(rel)
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var hits []string
	for i, line := range strings.Split(string(raw), "\n") {
		lower := strings.ToLower(line)
		for _, term := range bannedLegacyTerms {
			if strings.Contains(lower, term) {
				hits = append(hits, fmt.Sprintf("%s:%d: banned legacy term %q", rel, i+1, term))
				break
			}
		}
	}
	return hits, nil
}

func findBannedLegacyTerms(root string) ([]string, error) {
	var violations []string
	err := filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			if shouldSkipDir(d.Name()) {
				return filepath.SkipDir
			}
			return nil
		}
		name := d.Name()
		if strings.HasSuffix(name, "_test.go") {
			return nil
		}
		ext := filepath.Ext(name)
		if ext != ".go" && ext != ".c" && ext != ".h" {
			return nil
		}
		hits, err := scanLegacyTermsInFile(root, path)
		if err != nil {
			return err
		}
		violations = append(violations, hits...)
		return nil
	})
	if err != nil {
		return nil, err
	}

	docFiles := []string{
		filepath.Join(root, "README.md"),
		filepath.Join(root, "AGENTS.md"),
	}
	if matches, err := filepath.Glob(filepath.Join(root, "docs", "*.md")); err == nil {
		docFiles = append(docFiles, matches...)
	}
	for _, doc := range docFiles {
		if _, err := os.Stat(doc); err != nil {
			continue
		}
		hits, err := scanLegacyTermsInFile(root, doc)
		if err != nil {
			return nil, err
		}
		violations = append(violations, hits...)
	}
	sort.Strings(violations)
	return violations, nil
}

func extractCLIFlags(mainGoPath string) ([]string, error) {
	fset := token.NewFileSet()
	file, err := parser.ParseFile(fset, mainGoPath, nil, 0)
	if err != nil {
		return nil, fmt.Errorf("parse %s: %w", mainGoPath, err)
	}
	seen := make(map[string]bool)
	var flags []string
	ast.Inspect(file, func(n ast.Node) bool {
		sw, ok := n.(*ast.SwitchStmt)
		if !ok || sw.Tag == nil {
			return true
		}
		tag, ok := sw.Tag.(*ast.Ident)
		if !ok || tag.Name != "name" {
			return true
		}
		for _, stmt := range sw.Body.List {
			cc, ok := stmt.(*ast.CaseClause)
			if !ok {
				continue
			}
			for _, expr := range cc.List {
				lit, ok := expr.(*ast.BasicLit)
				if !ok || lit.Kind != token.STRING {
					continue
				}
				flag, err := strconv.Unquote(lit.Value)
				if err != nil || !strings.HasPrefix(flag, "-") {
					continue
				}
				if !seen[flag] {
					seen[flag] = true
					flags = append(flags, flag)
				}
			}
		}
		return false
	})
	sort.Strings(flags)
	return flags, nil
}

func findDocCLIDrift(root string) ([]string, error) {
	mainPath := filepath.Join(root, "cmd", "sokuyaku", "main.go")
	flags, err := extractCLIFlags(mainPath)
	if err != nil {
		return nil, err
	}
	docPath := filepath.Join(root, "README.md")
	raw, err := os.ReadFile(docPath)
	if err != nil {
		return nil, err
	}
	text := string(raw)
	var violations []string
	for _, flag := range flags {
		if !strings.Contains(text, flag) {
			violations = append(violations, fmt.Sprintf("README.md: missing CLI flag %q", flag))
		}
	}
	sort.Strings(violations)
	return violations, nil
}

func scanProdEnvVars(root string) (map[string][]string, error) {
	fset := token.NewFileSet()
	found := make(map[string][]string)
	err := filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			if shouldSkipDir(d.Name()) {
				return filepath.SkipDir
			}
			return nil
		}
		if !strings.HasSuffix(d.Name(), ".go") || strings.HasSuffix(d.Name(), "_test.go") {
			return nil
		}
		file, err := parser.ParseFile(fset, path, nil, 0)
		if err != nil {
			return fmt.Errorf("parse %s: %w", path, err)
		}
		rel, err := filepath.Rel(root, path)
		if err != nil {
			rel = path
		}
		rel = filepath.ToSlash(rel)
		ast.Inspect(file, func(n ast.Node) bool {
			ce, ok := n.(*ast.CallExpr)
			if !ok || len(ce.Args) != 1 {
				return true
			}
			sel, ok := ce.Fun.(*ast.SelectorExpr)
			if !ok || sel.Sel.Name != "Getenv" {
				return true
			}
			id, ok := sel.X.(*ast.Ident)
			if !ok || id.Name != "os" {
				return true
			}
			lit, ok := ce.Args[0].(*ast.BasicLit)
			if !ok || lit.Kind != token.STRING {
				return true
			}
			key, err := strconv.Unquote(lit.Value)
			if err != nil {
				return true
			}
			pos := fset.Position(ce.Pos())
			found[key] = append(found[key], fmt.Sprintf("%s:%d", rel, pos.Line))
			return true
		})
		return nil
	})
	if err != nil {
		return nil, err
	}
	return found, nil
}

func findUnregisteredProdEnvVars(root string, allowlist map[string]string) ([]string, error) {
	found, err := scanProdEnvVars(root)
	if err != nil {
		return nil, err
	}
	var violations []string
	for key, locs := range found {
		if _, ok := allowlist[key]; ok {
			continue
		}
		for _, loc := range locs {
			violations = append(violations, fmt.Sprintf("%s: unregistered os.Getenv(%q)", loc, key))
		}
	}
	sort.Strings(violations)
	return violations, nil
}

func TestHygieneScannersSynthetic(t *testing.T) {
	tmp := t.TempDir()

	fakeLocal := "/ho" + "me/alice"
	if err := os.WriteFile(filepath.Join(tmp, "bad.go"), []byte("package p\nvar x = \""+fakeLocal+"/secret\"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	paths, err := findHardcodedLocalPaths(tmp)
	if err != nil {
		t.Fatal(err)
	}
	if len(paths) != 1 || !strings.Contains(paths[0], fakeLocal) {
		t.Fatalf("findHardcodedLocalPaths = %v, want 1 hit for %s", paths, fakeLocal)
	}

	legacyTerm := "sha" + "hon"
	if err := os.WriteFile(filepath.Join(tmp, "legacy.go"), []byte("package p\n// old "+legacyTerm+" name\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(tmp, "legacy_test.go"), []byte("package p\n// "+legacyTerm+" allowed in test\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	legacy, err := findBannedLegacyTerms(tmp)
	if err != nil {
		t.Fatal(err)
	}
	if len(legacy) != 1 || !strings.Contains(legacy[0], "legacy.go") {
		t.Fatalf("findBannedLegacyTerms = %v, want only legacy.go", legacy)
	}

	cmdDir := filepath.Join(tmp, "cmd", "sokuyaku")
	if err := os.MkdirAll(cmdDir, 0o755); err != nil {
		t.Fatal(err)
	}
	mainSrc := `package main
func parseArgs(name string) {
	switch name {
	case "--model-dir":
	case "--doctor":
	}
}
`
	if err := os.WriteFile(filepath.Join(cmdDir, "main.go"), []byte(mainSrc), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(tmp, "README.md"), []byte("only --model-dir\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	drift, err := findDocCLIDrift(tmp)
	if err != nil {
		t.Fatal(err)
	}
	if len(drift) != 1 || !strings.Contains(drift[0], "--doctor") {
		t.Fatalf("findDocCLIDrift = %v, want missing --doctor", drift)
	}

	envSrc := `package p
import "os"
func f() string { return os.Getenv("ALLOWED_KEY") + os.Getenv("STRAY_EXP_KNOB") }
`
	if err := os.WriteFile(filepath.Join(tmp, "env.go"), []byte(envSrc), 0o600); err != nil {
		t.Fatal(err)
	}
	envs, err := findUnregisteredProdEnvVars(tmp, map[string]string{"ALLOWED_KEY": "ok"})
	if err != nil {
		t.Fatal(err)
	}
	if len(envs) != 1 || !strings.Contains(envs[0], "STRAY_EXP_KNOB") {
		t.Fatalf("findUnregisteredProdEnvVars = %v, want STRAY_EXP_KNOB", envs)
	}
}

func TestHygieneNoLocalPaths(t *testing.T) {
	violations, err := findHardcodedLocalPaths(filepath.Join("..", ".."))
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range violations {
		t.Errorf("%s", v)
	}
}

func TestHygieneNoLegacyTerms(t *testing.T) {
	violations, err := findBannedLegacyTerms(filepath.Join("..", ".."))
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range violations {
		t.Errorf("%s", v)
	}
}

func TestHygieneDocCLISync(t *testing.T) {
	violations, err := findDocCLIDrift(filepath.Join("..", ".."))
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range violations {
		t.Errorf("%s", v)
	}
}

func findGofmtViolations(root string) ([]string, error) {
	var files []string
	err := filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			if shouldSkipDir(d.Name()) {
				return filepath.SkipDir
			}
			return nil
		}
		if filepath.Ext(d.Name()) == ".go" {
			files = append(files, path)
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	if len(files) == 0 {
		return nil, nil
	}
	sort.Strings(files)

	const chunkSize = 128
	var violations []string
	for start := 0; start < len(files); start += chunkSize {
		end := min(start+chunkSize, len(files))
		args := append([]string{"-s", "-l"}, files[start:end]...)
		cmd := exec.CommandContext(context.Background(), "gofmt", args...)
		var stdout, stderr bytes.Buffer
		cmd.Stdout = &stdout
		cmd.Stderr = &stderr
		if err := cmd.Run(); err != nil {
			return nil, fmt.Errorf("gofmt -s -l failed: %w: %s", err, strings.TrimSpace(stderr.String()))
		}
		for line := range strings.SplitSeq(strings.TrimSpace(stdout.String()), "\n") {
			if line == "" {
				continue
			}
			rel, err := filepath.Rel(root, line)
			if err != nil {
				rel = line
			}
			violations = append(violations, filepath.ToSlash(rel))
		}
	}
	sort.Strings(violations)
	return violations, nil
}

func TestHygieneProdEnvVarsRegistered(t *testing.T) {
	violations, err := findUnregisteredProdEnvVars(filepath.Join("..", ".."), allowedProdEnvVars)
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range violations {
		t.Errorf("%s", v)
	}
}

func TestHygieneGofmt(t *testing.T) {
	violations, err := findGofmtViolations(filepath.Join("..", ".."))
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range violations {
		t.Errorf("%s: not formatted with gofmt -s", v)
	}
}
