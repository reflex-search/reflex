"""Step 0 gate of .context/MULTI_LANGUAGE_PLAN.md: for 5 tests questions per repo, run
each key test alone with the marker in place (it must print), and 1 test of the same
file that is not in the key (it must not print). Checks how each runner's test name
was read.

  python3 ml/check_tests_keys.py [fzf hono click]
"""
import json, os, random, re, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import ml_keys as mk

# RFX_TESTS_KEYS: another keys file (a corpus keyed on its own, as rich).
keys = json.load(open(os.environ.get("RFX_TESTS_KEYS") or HERE / "tasks" / "ml_tests_keys.json"))
random.seed(11)


def single(repo, tree, tid, markfile):
    """Run one test by its raw id; True when the marker printed."""
    lang = mk.REPOS[repo]["lang"]
    if lang == "go":
        pkg, name = tid.split(" ", 1)
        d = mk.go_packages(tree)[pkg]
        out = subprocess.run(["go", "test", "-count=1", "-v", "-run", f"^{name}$", "./" + d],
                             cwd=tree, capture_output=True, text=True).stdout
        assert f"--- PASS: {name}" in out or f"--- FAIL: {name}" in out, out[-500:]
        return mk.MARK in out
    if os.path.exists(markfile):
        os.remove(markfile)
    if lang == "ts":
        path, line, _kind, name = tid.split("\0")
        r = subprocess.run([str(tree / "node_modules/.bin/vp"), "test", "--run", "--project", "main",
                            "--coverage.enabled=false", "--includeTaskLocation",
                            f"{os.path.relpath(path, tree)}:{line}"],
                           cwd=tree, capture_output=True, text=True)
        marks = Path(markfile).read_text().splitlines() if os.path.exists(markfile) else []
        lines = {(json.loads(m)[0], json.loads(m)[1]) for m in marks}
        assert lines <= {(path, int(line))}, (lines, path, line)
        both = r.stdout + r.stderr
        # It must have run (an order-dependent test may fail alone; that is fine here).
        assert re.search(r"Tests\s+\d+ (passed|failed)", both), both[-1500:]
        return (path, int(line)) in lines
    r = subprocess.run([str(tree / ".venv/bin/pytest"), "-q", "-p", "no:cacheprovider", tid], cwd=tree,
                       capture_output=True, text=True)
    assert " passed" in r.stdout, r.stdout[-800:]
    return os.path.exists(markfile) and bool(Path(markfile).read_text().strip())


def other_tests(repo, tree, key):
    """Raw ids of tests in the key's files that are not in the key."""
    lang = mk.REPOS[repo]["lang"]
    have = set(key["test_names"])
    files = sorted({t.rsplit(":", 1)[0] for t in key["tests"]})
    out = []
    for f in files:
        src = (tree / f).read_text()
        if lang == "go":
            pkg = key["test_names"][0].split(" ", 1)[0]
            out += [f"{pkg} {n}" for n in re.findall(r"^func (Test\w+)\(", src, re.M) if f"{pkg} {n}" not in have]
        elif lang == "ts":
            keyed = {t for t in key["tests"]}
            for i, l in enumerate(src.split("\n")):
                if re.match(r"\s*(it|test)(\.\w+)*\(", l) and f"{f}:{i + 1}" not in keyed:
                    out.append(f"{tree / f}\0{i + 1}\0test\0")
        elif lang == "python":
            out += [f"{f}::{n}" for n in re.findall(r"^def (test_\w+)\(", src, re.M)
                    if not any(h.startswith(f"{f}::{n}") for h in have)]
    return out


for repo in sys.argv[1:] or mk.REPOS:
    tree = mk.KEYS_WORK / repo
    lang = mk.REPOS[repo]["lang"]
    steps = [s for x in keys["sessions"] if x["repo"] == repo for s in x["steps"]]
    defs = {f"{d['file']}:{d['line']}": d for d in mk.defs(repo, tree)}
    for st in random.sample(steps, min(5, len(steps))):
        k = st["key"]
        d = defs[k["where"]]
        f = tree / d["file"]
        src = f.read_bytes()
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
            mf = os.path.join(tmp, "marks")
            f.write_bytes(mk.with_marker(lang, src, d, mf))
            try:
                names = k["test_names"]
                ids = [n.replace(" :: ", "\0") if lang == "ts" else n for n in names]
                if lang == "python":
                    ids = [re.sub(r"\[.*\]$", "", n) for n in ids]
                pos = [single(repo, tree, t, mf) for t in sorted(set(ids))[:4]]
                neg_pool = other_tests(repo, tree, k)
                neg = [single(repo, tree, t, mf) for t in neg_pool[:1]]
            finally:
                f.write_bytes(src)
        print(f"{repo} {k['name']}: key tests {len(k['tests'])}; alone printed {sum(pos)}/{len(pos)}; "
              f"non-key printed {sum(neg)}/{len(neg)} {neg_pool[:1]}", flush=True)
