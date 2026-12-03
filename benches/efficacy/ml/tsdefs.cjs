// tsdefs lists the functions of the non-test .ts/.tsx files under a directory as JSON
// lines, for ml_keys.py: the probe puts its marker at `body`, the UTF-16 offset just
// after the opening brace of the function's block. It uses the corpus's own TypeScript:
//   node tsdefs.cjs <corpus>/node_modules/typescript <dir>
// Functions with no block body (`=> expr`) are left out: a statement cannot go there.
const fs = require("fs");
const path = require("path");
const ts = require(path.resolve(process.argv[2]));
const root = process.argv[3];

function walk(dir, out) {
  for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
    if (e.name.startsWith(".") || e.name === "node_modules") continue;
    const p = path.join(dir, e.name);
    if (e.isDirectory()) walk(p, out);
    else if (/\.tsx?$/.test(e.name) && !/\.(test|spec)\.tsx?$/.test(e.name) && !e.name.endsWith(".d.ts"))
      out.push(p);
  }
  return out;
}

function nameOf(node) {
  const n = node.name;
  if (n && (ts.isIdentifier(n) || ts.isPrivateIdentifier(n) || ts.isStringLiteral(n))) return [n.text, n];
  if (ts.isConstructorDeclaration(node)) return ["constructor", node.getFirstToken()];
  const p = node.parent;
  if ((ts.isArrowFunction(node) || ts.isFunctionExpression(node)) && p) {
    if ((ts.isVariableDeclaration(p) || ts.isPropertyAssignment(p) || ts.isPropertyDeclaration(p)) &&
        p.name && ts.isIdentifier(p.name))
      return [p.name.text, p.name];
  }
  return null;
}

function ownerOf(node) {
  for (let p = node.parent; p; p = p.parent)
    if (ts.isClassLike(p)) return p.name ? p.name.text : "";
  return "";
}

for (const file of walk(root, [])) {
  const text = fs.readFileSync(file, "utf8");
  const sf = ts.createSourceFile(file, text, ts.ScriptTarget.Latest, true,
    file.endsWith(".tsx") ? ts.ScriptKind.TSX : ts.ScriptKind.TS);
  const visit = (node) => {
    if (ts.isFunctionLike(node) && node.body && ts.isBlock(node.body)) {
      const nm = nameOf(node);
      if (nm) {
        const line = sf.getLineAndCharacterOfPosition(nm[1].getStart(sf)).line + 1;
        const end = sf.getLineAndCharacterOfPosition(node.body.end).line + 1;
        process.stdout.write(JSON.stringify({
          file, name: nm[0], recv: ownerOf(node), line, end,
          body: node.body.getStart(sf) + 1,
        }) + "\n");
      }
    }
    ts.forEachChild(node, visit);
  };
  visit(sf);
}
