package main

import (
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"testing"
)

var heavyEnvKeys = map[string]bool{
	"SOKUYAKU_MODEL_DIR": true,
	"SOKUYAKU_GPU":       true,
}

var heavyQualifiedCalls = map[string]bool{
	"vk.NewContext":        true,
	"vk.NewContextWithGPU": true,
	"engine.NewPipelines":  true,
	"engine.LoadModel":     true,
	"gguf.Open":            true,
}

var heavyPkgLocalCalls = map[string]map[string]bool{
	"vk":     {"NewContext": true, "NewContextWithGPU": true},
	"engine": {"NewPipelines": true, "LoadModel": true},
	"gguf":   {"Open": true},
}

type testFuncInfo struct {
	decl     *ast.FuncDecl
	hasShort bool
	isHeavy  bool
	calls    []string
}

func isHeavyCallExpr(ce *ast.CallExpr, pkgName string) (callee string, heavy bool) {
	switch fun := ce.Fun.(type) {
	case *ast.SelectorExpr:
		id, ok := fun.X.(*ast.Ident)
		if !ok {
			return "", false
		}
		sel := id.Name + "." + fun.Sel.Name
		if heavyQualifiedCalls[sel] {
			return "", true
		}
		if sel == "os.Getenv" && len(ce.Args) == 1 {
			if lit, ok := ce.Args[0].(*ast.BasicLit); ok && lit.Kind == token.STRING {
				if key, err := strconv.Unquote(lit.Value); err == nil && heavyEnvKeys[key] {
					return "", true
				}
			}
		}
		return "", false
	case *ast.Ident:
		basePkg := strings.TrimSuffix(pkgName, "_test")
		if heavyPkgLocalCalls[basePkg][fun.Name] {
			return fun.Name, true
		}
		return fun.Name, false
	default:
		return "", false
	}
}

func isShortCallExpr(ce *ast.CallExpr) bool {
	sel, ok := ce.Fun.(*ast.SelectorExpr)
	if !ok {
		return false
	}
	id, ok := sel.X.(*ast.Ident)
	return ok && id.Name == "testing" && sel.Sel.Name == "Short"
}

func scanTestFileForShortGuards(fset *token.FileSet, rel, path string) ([]string, error) {
	file, err := parser.ParseFile(fset, path, nil, 0)
	if err != nil {
		return nil, fmt.Errorf("parse %s: %w", path, err)
	}
	pkgName := file.Name.Name
	funcs := make(map[string]*testFuncInfo)
	var tests []string

	for _, decl := range file.Decls {
		fd, ok := decl.(*ast.FuncDecl)
		if !ok || fd.Recv != nil || fd.Body == nil {
			continue
		}
		info := &testFuncInfo{decl: fd}
		ast.Inspect(fd.Body, func(n ast.Node) bool {
			if ce, ok := n.(*ast.CallExpr); ok {
				if isShortCallExpr(ce) {
					info.hasShort = true
				}
				callee, heavy := isHeavyCallExpr(ce, pkgName)
				if callee != "" {
					info.calls = append(info.calls, callee)
				}
				if heavy {
					info.isHeavy = true
				}
			}
			return true
		})
		funcs[fd.Name.Name] = info
		if strings.HasPrefix(fd.Name.Name, "Test") {
			tests = append(tests, fd.Name.Name)
		}
	}

	var resolve func(name string, visited map[string]bool) (heavy, guarded bool)
	resolve = func(name string, visited map[string]bool) (bool, bool) {
		if visited[name] {
			return false, false
		}
		visited[name] = true
		fi, ok := funcs[name]
		if !ok {
			return false, false
		}
		h, g := fi.isHeavy, fi.hasShort
		for _, callee := range fi.calls {
			ch, cg := resolve(callee, visited)
			if ch {
				h = true
			}
			if cg {
				g = true
			}
		}
		return h, g
	}

	var violations []string
	for _, name := range tests {
		heavy, guarded := resolve(name, make(map[string]bool))
		if heavy && !guarded {
			pos := fset.Position(funcs[name].decl.Pos())
			violations = append(violations, fmt.Sprintf("%s:%d: %s invokes GPU/model-loading code without testing.Short() guard", rel, pos.Line, name))
		}
	}
	return violations, nil
}

func findMissingShortGuards(root string) ([]string, error) {
	fset := token.NewFileSet()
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
		if !strings.HasSuffix(d.Name(), "_test.go") {
			return nil
		}
		rel, err := filepath.Rel(root, path)
		if err != nil {
			rel = path
		}
		hits, err := scanTestFileForShortGuards(fset, filepath.ToSlash(rel), path)
		if err != nil {
			return err
		}
		violations = append(violations, hits...)
		return nil
	})
	if err != nil {
		return nil, err
	}
	sort.Strings(violations)
	return violations, nil
}

func TestShortGuardCoverage(t *testing.T) {
	tmp := t.TempDir()
	sample := `package sample_test
import (
	"os"
	"testing"
)
func helper() { _, _ = vk.NewContext() }
func TestUnguardedGPU(t *testing.T) { helper() }
func TestUnguardedEnv(t *testing.T) { _ = os.Getenv("SOKUYAKU_MODEL_DIR") }
func TestGuarded(t *testing.T) {
	if testing.Short() {
		t.Skip("skip")
	}
	helper()
}
`
	if err := os.WriteFile(filepath.Join(tmp, "sample_test.go"), []byte(sample), 0o600); err != nil {
		t.Fatal(err)
	}
	found, err := findMissingShortGuards(tmp)
	if err != nil {
		t.Fatalf("synthetic scan failed: %v", err)
	}
	wantNames := []string{"TestUnguardedGPU", "TestUnguardedEnv"}
	if len(found) != len(wantNames) {
		t.Fatalf("synthetic detector mismatch: got %v, want %v", found, wantNames)
	}
	for i, want := range wantNames {
		if !strings.Contains(found[i], want) {
			t.Errorf("violation[%d] = %q, want substring %q", i, found[i], want)
		}
	}

	violations, err := findMissingShortGuards(filepath.Join("..", ".."))
	if err != nil {
		t.Fatalf("repo scan failed: %v", err)
	}
	for _, v := range violations {
		t.Errorf("%s", v)
	}
}
