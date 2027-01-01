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
	"strings"
	"testing"
)

func collectExportedSpirvBuilders(spirvDir string) (map[string]string, error) {
	fset := token.NewFileSet()
	builders := make(map[string]string)
	entries, err := os.ReadDir(spirvDir)
	if err != nil {
		return nil, err
	}
	for _, e := range entries {
		name := e.Name()
		if e.IsDir() || !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") {
			continue
		}
		path := filepath.Join(spirvDir, name)
		file, err := parser.ParseFile(fset, path, nil, 0)
		if err != nil {
			return nil, fmt.Errorf("parse %s: %w", path, err)
		}
		for _, decl := range file.Decls {
			fd, ok := decl.(*ast.FuncDecl)
			if !ok || fd.Recv != nil || !strings.HasPrefix(fd.Name.Name, "Build") {
				continue
			}
			pos := fset.Position(fd.Pos())
			builders[fd.Name.Name] = fmt.Sprintf("internal/spirv/%s:%d", name, pos.Line)
		}
	}
	return builders, nil
}

func collectIdentRefsInDir(root string, skipTests bool, skipDir string) (map[string]int, error) {
	fset := token.NewFileSet()
	refs := make(map[string]int)
	err := filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			if shouldSkipDir(d.Name()) || (skipDir != "" && filepath.Clean(path) == filepath.Clean(skipDir)) {
				return filepath.SkipDir
			}
			return nil
		}
		name := d.Name()
		if !strings.HasSuffix(name, ".go") {
			return nil
		}
		if skipTests && strings.HasSuffix(name, "_test.go") {
			return nil
		}
		file, err := parser.ParseFile(fset, path, nil, 0)
		if err != nil {
			return fmt.Errorf("parse %s: %w", path, err)
		}
		ast.Inspect(file, func(n ast.Node) bool {
			switch node := n.(type) {
			case *ast.SelectorExpr:
				refs[node.Sel.Name]++
			case *ast.Ident:
				refs[node.Name]++
			}
			return true
		})
		return nil
	})
	if err != nil {
		return nil, err
	}
	return refs, nil
}

func findDeadSpirvBuilders(root string) ([]string, error) {
	spirvDir := filepath.Join(root, "internal", "spirv")
	builders, err := collectExportedSpirvBuilders(spirvDir)
	if err != nil {
		return nil, err
	}
	extRefs, err := collectIdentRefsInDir(root, true, spirvDir)
	if err != nil {
		return nil, err
	}
	valPath := filepath.Join(spirvDir, "spirv_val_test.go")
	valSrc, err := os.ReadFile(valPath)
	if err != nil {
		return nil, err
	}
	fset := token.NewFileSet()
	valFile, err := parser.ParseFile(fset, valPath, valSrc, 0)
	if err != nil {
		return nil, fmt.Errorf("parse %s: %w", valPath, err)
	}
	valRefs := make(map[string]bool)
	ast.Inspect(valFile, func(n ast.Node) bool {
		if id, ok := n.(*ast.Ident); ok {
			valRefs[id.Name] = true
		}
		return true
	})

	var violations []string
	for name, loc := range builders {
		if extRefs[name] == 0 {
			violations = append(violations, fmt.Sprintf("%s: Build* %q is not referenced in production code outside internal/spirv", loc, name))
		}
		if !valRefs[name] {
			violations = append(violations, fmt.Sprintf("%s: Build* %q is missing from internal/spirv/spirv_val_test.go", loc, name))
		}
	}
	sort.Strings(violations)
	return violations, nil
}

func collectPipelineFields(engineDir string) ([]string, error) {
	fset := token.NewFileSet()
	entries, err := os.ReadDir(engineDir)
	if err != nil {
		return nil, err
	}
	var fields []string
	for _, e := range entries {
		name := e.Name()
		if e.IsDir() || !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") {
			continue
		}
		file, err := parser.ParseFile(fset, filepath.Join(engineDir, name), nil, 0)
		if err != nil {
			return nil, fmt.Errorf("parse %s: %w", name, err)
		}
		for _, decl := range file.Decls {
			gd, ok := decl.(*ast.GenDecl)
			if !ok || gd.Tok != token.TYPE {
				continue
			}
			for _, spec := range gd.Specs {
				ts, ok := spec.(*ast.TypeSpec)
				if !ok || ts.Name.Name != "Pipelines" {
					continue
				}
				st, ok := ts.Type.(*ast.StructType)
				if !ok {
					continue
				}
				for _, field := range st.Fields.List {
					star, ok := field.Type.(*ast.StarExpr)
					if !ok {
						continue
					}
					sel, ok := star.X.(*ast.SelectorExpr)
					if !ok || sel.Sel.Name != "ComputePipeline" {
						continue
					}
					for _, fn := range field.Names {
						fields = append(fields, fn.Name)
					}
				}
			}
		}
	}
	return fields, nil
}

func countPipelineDispatchRefs(engineDir string) (map[string]int, error) {
	fset := token.NewFileSet()
	refs := make(map[string]int)
	entries, err := os.ReadDir(engineDir)
	if err != nil {
		return nil, err
	}
	for _, e := range entries {
		name := e.Name()
		if e.IsDir() || !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") {
			continue
		}
		file, err := parser.ParseFile(fset, filepath.Join(engineDir, name), nil, 0)
		if err != nil {
			return nil, fmt.Errorf("parse %s: %w", name, err)
		}
		for _, decl := range file.Decls {
			fd, ok := decl.(*ast.FuncDecl)
			if !ok || fd.Body == nil {
				continue
			}
			if fd.Name.Name == "NewPipelines" || strings.HasPrefix(fd.Name.Name, "initPipelines") || (fd.Name.Name == "Close" && fd.Recv != nil) {
				continue
			}
			ast.Inspect(fd.Body, func(n ast.Node) bool {
				if sel, ok := n.(*ast.SelectorExpr); ok {
					refs[sel.Sel.Name]++
				}
				return true
			})
		}
	}
	return refs, nil
}

func findUnusedPipelineFields(root string) ([]string, error) {
	engineDir := filepath.Join(root, "internal", "engine")
	fields, err := collectPipelineFields(engineDir)
	if err != nil {
		return nil, err
	}
	if len(fields) == 0 {
		return []string{"internal/engine: no *vk.ComputePipeline fields found in Pipelines struct"}, nil
	}
	refs, err := countPipelineDispatchRefs(engineDir)
	if err != nil {
		return nil, err
	}
	var violations []string
	for _, f := range fields {
		if refs[f] == 0 {
			violations = append(violations, fmt.Sprintf("internal/engine: Pipelines.%s is never dispatched outside NewPipelines/Close", f))
		}
	}
	sort.Strings(violations)
	return violations, nil
}

func findStaleAllowedEnvVars(root string, allowlist map[string]string) ([]string, error) {
	found, err := scanProdEnvVars(root)
	if err != nil {
		return nil, err
	}
	var violations []string
	for key := range allowlist {
		if len(found[key]) == 0 {
			violations = append(violations, fmt.Sprintf("allowedProdEnvVars[%q]: registered but not used in any non-test Go file", key))
		}
	}
	sort.Strings(violations)
	return violations, nil
}

func TestDeadcodeScannersSynthetic(t *testing.T) {
	tmp := t.TempDir()
	spirvDir := filepath.Join(tmp, "internal", "spirv")
	engDir := filepath.Join(tmp, "internal", "engine")
	if err := os.MkdirAll(spirvDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(engDir, 0o755); err != nil {
		t.Fatal(err)
	}
	_ = os.WriteFile(filepath.Join(spirvDir, "k.go"), []byte("package spirv\nfunc BuildUsed() []uint32 { return nil }\nfunc BuildDead() []uint32 { return nil }\n"), 0o600)
	_ = os.WriteFile(filepath.Join(spirvDir, "spirv_val_test.go"), []byte("package spirv\nvar _ = BuildUsed\n"), 0o600)
	_ = os.WriteFile(filepath.Join(engDir, "e.go"), []byte("package engine\nimport \"vk\"\ntype Pipelines struct { used *vk.ComputePipeline; dead *vk.ComputePipeline }\nfunc NewPipelines(p *Pipelines) { p.used = nil; p.dead = nil }\nfunc (p *Pipelines) Close() { _ = p.used; _ = p.dead }\nfunc f(p *Pipelines) { _ = p.used; _ = BuildUsed() }\n"), 0o600)

	spirvV, err := findDeadSpirvBuilders(tmp)
	if err != nil {
		t.Fatal(err)
	}
	if len(spirvV) != 2 {
		t.Fatalf("findDeadSpirvBuilders = %v, want 2 hits for BuildDead", spirvV)
	}
	pipeV, err := findUnusedPipelineFields(tmp)
	if err != nil {
		t.Fatal(err)
	}
	if len(pipeV) != 1 || !strings.Contains(pipeV[0], "Pipelines.dead") {
		t.Fatalf("findUnusedPipelineFields = %v, want Pipelines.dead", pipeV)
	}
	staleV, err := findStaleAllowedEnvVars(tmp, map[string]string{"NEVER_USED": "x"})
	if err != nil {
		t.Fatal(err)
	}
	if len(staleV) != 1 || !strings.Contains(staleV[0], "NEVER_USED") {
		t.Fatalf("findStaleAllowedEnvVars = %v, want NEVER_USED", staleV)
	}
}

func TestDeadcodeSpirvBuilders(t *testing.T) {
	root := filepath.Join("..", "..")
	if _, err := os.Stat(filepath.Join(root, "internal", "spirv")); os.IsNotExist(err) {
		t.Skip("internal/spirv not created yet")
	}
	violations, err := findDeadSpirvBuilders(root)
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range violations {
		t.Errorf("%s", v)
	}
}

func TestDeadcodePipelineFields(t *testing.T) {
	root := filepath.Join("..", "..")
	if _, err := os.Stat(filepath.Join(root, "internal", "engine")); os.IsNotExist(err) {
		t.Skip("internal/engine not created yet")
	}
	violations, err := findUnusedPipelineFields(root)
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range violations {
		t.Errorf("%s", v)
	}
}

func TestDeadcodeAllowedEnvVars(t *testing.T) {
	violations, err := findStaleAllowedEnvVars(filepath.Join("..", ".."), allowedProdEnvVars)
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range violations {
		t.Errorf("%s", v)
	}
}
