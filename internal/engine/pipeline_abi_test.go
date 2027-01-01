package engine

import (
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"strconv"
	"strings"
	"testing"
)

func collectPipelinesDeclAndInits(t *testing.T) (structFields map[string]bool, newPipeFn *ast.FuncDecl, initFns map[string]*ast.FuncDecl) {
	t.Helper()
	fset := token.NewFileSet()
	entries, err := os.ReadDir(".")
	if err != nil {
		t.Fatal(err)
	}
	structFields = make(map[string]bool)
	initFns = make(map[string]*ast.FuncDecl)
	for _, e := range entries {
		name := e.Name()
		if e.IsDir() || !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") {
			continue
		}
		file, err := parser.ParseFile(fset, name, nil, 0)
		if err != nil {
			t.Fatalf("parse %s: %v", name, err)
		}
		for _, decl := range file.Decls {
			switch d := decl.(type) {
			case *ast.GenDecl:
				if d.Tok != token.TYPE {
					continue
				}
				for _, spec := range d.Specs {
					ts, ok := spec.(*ast.TypeSpec)
					if !ok || ts.Name.Name != "Pipelines" {
						continue
					}
					st, ok := ts.Type.(*ast.StructType)
					if !ok {
						continue
					}
					for _, f := range st.Fields.List {
						if star, ok := f.Type.(*ast.StarExpr); ok {
							if sel, ok := star.X.(*ast.SelectorExpr); ok && sel.Sel.Name == "ComputePipeline" {
								for _, fn := range f.Names {
									structFields[fn.Name] = true
								}
							}
						}
					}
				}
			case *ast.FuncDecl:
				if d.Recv == nil && d.Name.Name == "NewPipelines" {
					newPipeFn = d
				} else if d.Recv == nil && strings.HasPrefix(d.Name.Name, "initPipelines") {
					initFns[d.Name.Name] = d
				}
			}
		}
	}
	return structFields, newPipeFn, initFns
}

func TestPipelineRegistrationABI(t *testing.T) {
	structFields, newPipeFn, initFns := collectPipelinesDeclAndInits(t)
	if len(structFields) == 0 {
		t.Fatal("no *vk.ComputePipeline fields found in Pipelines struct")
	}
	if newPipeFn == nil || newPipeFn.Body == nil {
		t.Fatal("NewPipelines function not found")
	}

	calledInits := make(map[string]bool)
	ast.Inspect(newPipeFn.Body, func(n ast.Node) bool {
		if ce, ok := n.(*ast.CallExpr); ok {
			if id, ok := ce.Fun.(*ast.Ident); ok && strings.HasPrefix(id.Name, "initPipelines") {
				calledInits[id.Name] = true
			}
		}
		return true
	})
	for name := range initFns {
		if !calledInits[name] {
			t.Errorf("%s is defined but never called from NewPipelines", name)
		}
	}

	assigned := make(map[string]bool)
	pipeNames := make(map[string]bool)
	sizeofCount := 0
	bodies := []*ast.BlockStmt{newPipeFn.Body}
	for _, fn := range initFns {
		if fn.Body != nil {
			bodies = append(bodies, fn.Body)
		}
	}

	for _, body := range bodies {
		ast.Inspect(body, func(n ast.Node) bool {
			switch node := n.(type) {
			case *ast.AssignStmt:
				for _, lhs := range node.Lhs {
					if sel, ok := lhs.(*ast.SelectorExpr); ok {
						if id, ok := sel.X.(*ast.Ident); ok && id.Name == "p" && structFields[sel.Sel.Name] {
							assigned[sel.Sel.Name] = true
						}
					}
				}
			case *ast.UnaryExpr:
				if node.Op == token.AND {
					if sel, ok := node.X.(*ast.SelectorExpr); ok {
						if id, ok := sel.X.(*ast.Ident); ok && id.Name == "p" && structFields[sel.Sel.Name] {
							assigned[sel.Sel.Name] = true
						}
					}
				}
			case *ast.CallExpr:
				if sel, ok := node.Fun.(*ast.SelectorExpr); ok {
					if sel.Sel.Name == "SetPipelineName" && len(node.Args) == 2 {
						if lit, ok := node.Args[1].(*ast.BasicLit); ok && lit.Kind == token.STRING {
							if pname, err := strconv.Unquote(lit.Value); err == nil {
								if pipeNames[pname] {
									t.Errorf("duplicate pipeline name %q", pname)
								}
								pipeNames[pname] = true
							}
						}
					}
					if sel.Sel.Name == "Sizeof" {
						sizeofCount++
					}
				}
			case *ast.CompositeLit:
				if len(node.Elts) >= 4 {
					if lit, ok := node.Elts[len(node.Elts)-1].(*ast.BasicLit); ok && lit.Kind == token.STRING {
						if pname, err := strconv.Unquote(lit.Value); err == nil {
							if pipeNames[pname] {
								t.Errorf("duplicate pipeline name %q", pname)
							}
							pipeNames[pname] = true
						}
					}
				}
			}
			return true
		})
	}

	for f := range structFields {
		if !assigned[f] {
			t.Errorf("Pipelines.%s is never initialized in NewPipelines/initPipelines*", f)
		}
	}
	if sizeofCount < len(structFields) {
		t.Errorf("found %d unsafe.Sizeof calls, expected at least %d", sizeofCount, len(structFields))
	}
	if len(pipeNames) < len(structFields) {
		t.Errorf("found %d unique pipeline names, expected at least %d", len(pipeNames), len(structFields))
	}
	t.Logf("verified %d Pipelines fields, %d unique names, %d Sizeof calls across %d init helpers", len(structFields), len(pipeNames), sizeofCount, len(initFns))
}
