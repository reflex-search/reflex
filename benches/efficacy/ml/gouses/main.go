// gouses prints, for each function and method declared in the non-test files under a
// directory, every identifier the Go type checker resolves to it (calls, method values,
// function values), as JSON lines, for ml_keys.py callers keys:
//
//	go run . <module dir> <scope dir>   (scope "." = the whole module)
//
// It loads the module's packages and their tests with golang.org/x/tools/go/packages,
// so a type error in one package does not hide the uses in the packages that import it.
package main

import (
	"encoding/json"
	"fmt"
	"go/ast"
	"go/token"
	"go/types"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"golang.org/x/tools/go/packages"
)

type use struct {
	File   string `json:"file"`
	Line   int    `json:"line"`
	Caller string `json:"caller"`
}

type def struct {
	File string `json:"file"`
	Name string `json:"name"`
	Line int    `json:"line"`
	Uses []use  `json:"uses"`
}

func main() {
	dir, scope := os.Args[1], os.Args[2]
	cfg := &packages.Config{Dir: dir, Tests: true, Mode: packages.LoadAllSyntax}
	pkgs, err := packages.Load(cfg, "./...")
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	rel := func(p string) string { r, _ := filepath.Rel(dir, p); return r }
	defs := map[token.Position]*def{}
	seen := map[string]bool{}
	key := func(p token.Position) token.Position {
		return token.Position{Filename: p.Filename, Line: p.Line, Column: p.Column}
	}
	// Pass 1: the declarations in scope.
	packages.Visit(pkgs, nil, func(p *packages.Package) {
		for id, obj := range p.TypesInfo.Defs {
			fn, ok := obj.(*types.Func)
			if !ok || fn == nil {
				continue
			}
			pos := p.Fset.Position(id.Pos())
			f := rel(pos.Filename)
			if (scope != "." && !strings.HasPrefix(f, scope+"/")) || strings.HasSuffix(f, "_test.go") {
				continue
			}
			if _, ok := defs[key(pos)]; !ok {
				defs[key(pos)] = &def{File: f, Name: id.Name, Line: pos.Line}
			}
		}
	})
	// Pass 2: every use, with the function around it.
	packages.Visit(pkgs, nil, func(p *packages.Package) {
		for _, file := range p.Syntax {
			var stack []string
			ast.Inspect(file, func(n ast.Node) bool {
				if n == nil {
					stack = stack[:len(stack)-1]
					return true
				}
				name := ""
				if fd, ok := n.(*ast.FuncDecl); ok {
					name = fd.Name.Name
				} else if len(stack) > 0 {
					name = stack[len(stack)-1]
				}
				stack = append(stack, name)
				id, ok := n.(*ast.Ident)
				if !ok {
					return true
				}
				obj := p.TypesInfo.Uses[id]
				if obj == nil {
					return true
				}
				if fn, ok := obj.(*types.Func); ok {
					obj = fn.Origin()
				}
				d := defs[key(p.Fset.Position(obj.Pos()))]
				if d == nil {
					return true
				}
				pos := p.Fset.Position(id.Pos())
				k := fmt.Sprintf("%s:%d:%d", pos.Filename, pos.Line, pos.Column)
				if seen[k] {
					return true
				}
				seen[k] = true
				d.Uses = append(d.Uses, use{File: rel(pos.Filename), Line: pos.Line, Caller: name})
				return true
			})
		}
	})
	out := make([]*def, 0, len(defs))
	for _, d := range defs {
		sort.Slice(d.Uses, func(i, j int) bool {
			if d.Uses[i].File != d.Uses[j].File {
				return d.Uses[i].File < d.Uses[j].File
			}
			return d.Uses[i].Line < d.Uses[j].Line
		})
		out = append(out, d)
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].File != out[j].File {
			return out[i].File < out[j].File
		}
		return out[i].Line < out[j].Line
	})
	enc := json.NewEncoder(os.Stdout)
	for _, d := range out {
		enc.Encode(d)
	}
}
