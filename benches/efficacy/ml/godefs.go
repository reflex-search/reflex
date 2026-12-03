// godefs lists the functions and methods of the non-test Go files under a directory,
// as JSON lines, for ml_keys.py: the probe puts its marker at `body`, the byte just
// after the function's opening brace. Standard library only (`go run godefs.go DIR`).
package main

import (
	"encoding/json"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"strings"
)

type def struct {
	File string `json:"file"`
	Name string `json:"name"`
	Recv string `json:"recv"`
	Line int    `json:"line"`
	End  int    `json:"end"`
	Body int    `json:"body"`
}

func recvType(e ast.Expr) string {
	switch t := e.(type) {
	case *ast.StarExpr:
		return recvType(t.X)
	case *ast.IndexExpr:
		return recvType(t.X)
	case *ast.IndexListExpr:
		return recvType(t.X)
	case *ast.Ident:
		return t.Name
	}
	return ""
}

func main() {
	root := os.Args[1]
	out := json.NewEncoder(os.Stdout)
	filepath.Walk(root, func(path string, info os.FileInfo, err error) error {
		if err != nil {
			return nil
		}
		if info.IsDir() {
			n := info.Name()
			if path != root && (strings.HasPrefix(n, ".") || n == "vendor" || n == "testdata") {
				return filepath.SkipDir
			}
			return nil
		}
		if !strings.HasSuffix(path, ".go") || strings.HasSuffix(path, "_test.go") {
			return nil
		}
		fset := token.NewFileSet()
		f, err := parser.ParseFile(fset, path, nil, parser.SkipObjectResolution)
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			return nil
		}
		for _, d := range f.Decls {
			fd, ok := d.(*ast.FuncDecl)
			if !ok || fd.Body == nil {
				continue
			}
			r := ""
			if fd.Recv != nil && len(fd.Recv.List) > 0 {
				r = recvType(fd.Recv.List[0].Type)
			}
			out.Encode(def{
				File: path, Name: fd.Name.Name, Recv: r,
				Line: fset.Position(fd.Name.Pos()).Line,
				End:  fset.Position(fd.Body.Rbrace).Line,
				Body: fset.Position(fd.Body.Lbrace).Offset + 1,
			})
		}
		return nil
	})
}
