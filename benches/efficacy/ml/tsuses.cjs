// tsuses prints, for each named function of the non-test files under a scope, every
// identifier the TypeScript checker resolves to it (calls, references, shorthand
// properties), as JSON lines, for ml_keys.py callers keys. Import and export specifiers
// are left out (they name the function; they do not use it). A use maps to its
// definition through the symbol's declarations, so a method called on an instance of a
// generic class (whose member symbol is a new, instantiated one) still counts, and the
// overload signatures of a function are part of its definition, not uses. It uses the
// corpus's own
// TypeScript and tsconfig:
//   node tsuses.cjs <corpus>/node_modules/typescript <tsconfig> <scope dir>
const path = require("path");
const ts = require(path.resolve(process.argv[2]));
const tsconfig = path.resolve(process.argv[3]);
const scope = path.resolve(process.argv[4]);
const root = path.dirname(tsconfig);

const cfg = ts.readConfigFile(tsconfig, ts.sys.readFile);
const parsed = ts.parseJsonConfigFileContent(cfg.config, ts.sys, root);
const program = ts.createProgram(parsed.fileNames, parsed.options);
const checker = program.getTypeChecker();
const isTest = (f) => /\.(test|spec)\.tsx?$/.test(f);

function nameOf(node) {
  const n = node.name;
  if (n && (ts.isIdentifier(n) || ts.isPrivateIdentifier(n) || ts.isStringLiteral(n))) return n;
  const p = node.parent;
  if ((ts.isArrowFunction(node) || ts.isFunctionExpression(node)) && p &&
      (ts.isVariableDeclaration(p) || ts.isPropertyAssignment(p) || ts.isPropertyDeclaration(p)) &&
      p.name && ts.isIdentifier(p.name))
    return p.name;
  return null;
}

const resolve = (s) => (s && s.flags & ts.SymbolFlags.Alias ? checker.getAliasedSymbol(s) : s);
const files = program.getSourceFiles().filter((sf) => !sf.fileName.includes("/node_modules/") &&
  sf.fileName.startsWith(root + "/"));
const line = (sf, pos) => sf.getLineAndCharacterOfPosition(pos).line + 1;
const rel = (f) => path.relative(root, f);

// Pass 1: the definitions in scope, by symbol.
const defs = new Map();
const byDecl = new Map();
for (const sf of files) {
  if (!sf.fileName.startsWith(scope + "/") || isTest(sf.fileName) || sf.isDeclarationFile) continue;
  const visit = (node) => {
    if (ts.isFunctionLike(node) && node.body && ts.isBlock(node.body)) {
      const n = nameOf(node);
      const s = n && checker.getSymbolAtLocation(n);
      if (s && !defs.has(s))
        defs.set(s, { file: rel(sf.fileName), name: n.text, line: line(sf, n.getStart(sf)), uses: [], declNames: new Set() });
      if (s) {
        const d = defs.get(s);
        d.declNames.add(n);
        for (const x of s.declarations || []) {
          byDecl.set(x, d);
          if (x.name) d.declNames.add(x.name);
        }
      }
    }
    ts.forEachChild(node, visit);
  };
  visit(sf);
}

// Pass 2: every identifier that resolves to one, with the named function around it.
for (const sf of files) {
  const visit = (node, caller) => {
    if (ts.isFunctionLike(node)) {
      const n = nameOf(node);
      if (n) caller = n.text;
    }
    if (ts.isIdentifier(node) || ts.isPrivateIdentifier(node)) {
      const p = node.parent;
      if (!(p && (ts.isImportSpecifier(p) || ts.isExportSpecifier(p) || ts.isImportClause(p)))) {
        let s = ts.isShorthandPropertyAssignment(p) && p.name === node
          ? checker.getShorthandAssignmentValueSymbol(p) : checker.getSymbolAtLocation(node);
        s = resolve(s);
        const d = s && (defs.get(s) || (s.declarations || []).map((x) => byDecl.get(x)).find(Boolean));
        if (d && !d.declNames.has(node))
          d.uses.push({ file: rel(sf.fileName), line: line(sf, node.getStart(sf)), caller });
      }
    }
    ts.forEachChild(node, (c) => visit(c, caller));
  };
  visit(sf, "");
}

for (const d of defs.values()) {
  const { declNames, ...out } = d;
  out.uses.sort((a, b) => (a.file < b.file ? -1 : a.file > b.file ? 1 : a.line - b.line));
  process.stdout.write(JSON.stringify(out) + "\n");
}
