#!/usr/bin/env python3
"""Make and check the files of a GitHub release (the Release workflow's host job).

    scripts/release_assets.py extract DIR   # rfx-search-<target>[.exe] from each archive
    scripts/release_assets.py check DIR     # every file the release needs, or exit 1

Both run on a tag push and on a pull request that touches a release file (the dry
run): a step that fails here fails before anything is published. The targets come
from dist-workspace.toml and the version from Cargo.toml, so a new target or a
version bump needs no edit here.

The raw binaries keep the names every release since v1.0.0 uploaded
(rfx-search-<target>); nothing in this repository downloads them, but users may.
"""

import io
import json
import platform
import re
import subprocess
import sys
import tarfile
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = "reflex-search"
NPM_TARBALL = f"{PACKAGE}-npm-package.tar.gz"
INSTALLERS = [f"{PACKAGE}-installer.sh", f"{PACKAGE}-installer.ps1"]
FORMULA = "rfx.rb"  # `formula` in dist-workspace.toml; publish-packages.yml pushes it


def targets():
    with open(ROOT / "dist-workspace.toml", "rb") as f:
        return tomllib.load(f)["dist"]["targets"]


def version():
    with open(ROOT / "Cargo.toml", "rb") as f:
        return tomllib.load(f)["package"]["version"]


def is_windows(target):
    return "windows" in target


def archive_name(target):
    return f"{PACKAGE}-{target}" + (".zip" if is_windows(target) else ".tar.xz")


def binary_name(target):
    return f"rfx-search-{target}" + (".exe" if is_windows(target) else "")


def read_binary(archive):
    """The bytes of the one rfx / rfx.exe in an archive, or None."""
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as z:
            names = [n for n in z.namelist() if n.rsplit("/", 1)[-1] == "rfx.exe"]
            return z.read(names[0]) if len(names) == 1 else None
    with tarfile.open(archive) as t:
        members = [m for m in t.getmembers() if m.isfile() and m.name.rsplit("/", 1)[-1] == "rfx"]
        return t.extractfile(members[0]).read() if len(members) == 1 else None


def extract(dir):
    errors = []
    for target in targets():
        archive = dir / archive_name(target)
        if not archive.is_file():
            errors.append(f"missing archive {archive.name}")
            continue
        data = read_binary(archive)
        if data is None:
            errors.append(f"{archive.name}: no single rfx binary inside")
            continue
        out = dir / binary_name(target)
        out.write_bytes(data)
        out.chmod(0o755)
        print(f"{archive.name} -> {out.name} ({len(data):,} bytes)")
    return errors


def min_glibc():
    with open(ROOT / "dist-workspace.toml", "rb") as f:
        return tuple(int(n) for n in tomllib.load(f)["dist"]["min-glibc-version"]["*"].split("."))


def check_glibc(binary):
    """The installers trust min-glibc-version; a binary that needs more does not start."""
    found = re.findall(rb"GLIBC_(\d+)\.(\d+)", binary.read_bytes())
    need = max(((int(a), int(b)) for a, b in found), default=(0, 0))
    allowed = min_glibc()
    if need > allowed:
        return [f"{binary.name} needs glibc {need[0]}.{need[1]}, but dist-workspace.toml "
                f"min-glibc-version says {allowed[0]}.{allowed[1]}"]
    return []


def check_formula(formula):
    """A url without its sha256 is a formula built without the archives."""
    text = formula.read_text()
    urls = len(re.findall(r'^\s*url "', text, re.M))
    sums = len(re.findall(r'^\s*sha256 "[0-9a-f]{64}"', text, re.M))
    if not urls or urls != sums:
        return [f"{formula.name}: {urls} url lines and {sums} sha256 lines"]
    return []


def check_npm(tarball, want_version):
    """The registry refuses a tarball with links in it (3569b84, a6d0295)."""
    errors = []
    with tarfile.open(tarball) as t:
        members = t.getmembers()
        for m in members:
            if m.issym() or m.islnk():
                kind = "symlink" if m.issym() else "hard link"
                errors.append(f"{tarball.name}: {m.name} is a {kind}; npm refuses links")
            if not (m.name == "package" or m.name.startswith("package/")):
                errors.append(f"{tarball.name}: {m.name} is outside package/")
        manifest = t.extractfile("package/package.json") if "package/package.json" in t.getnames() else None
        if manifest is None:
            errors.append(f"{tarball.name}: no package/package.json")
        else:
            meta = json.load(io.TextIOWrapper(manifest, encoding="utf-8"))
            if meta.get("name") != PACKAGE:
                errors.append(f"{tarball.name}: name {meta.get('name')!r}, want {PACKAGE!r}")
            if meta.get("version") != want_version:
                errors.append(f"{tarball.name}: version {meta.get('version')!r}, want {want_version!r}")
        if not any(n.startswith("package/node_modules/") for n in t.getnames()):
            errors.append(f"{tarball.name}: no package/node_modules (the refreshed shrinkwrap was not packed)")
    return errors


def runs_here(target):
    machine = platform.machine().lower()
    return sys.platform == "linux" and machine in ("x86_64", "amd64") and target.startswith("x86_64-unknown-linux")


def check(dir):
    errors = []
    want_version = version()
    want = set()
    for target in targets():
        for name in (archive_name(target), binary_name(target)):
            want.add(name)
            path = dir / name
            if not path.is_file() or path.stat().st_size == 0:
                errors.append(f"missing or empty {name}")
        binary = dir / binary_name(target)
        if binary.is_file() and target.endswith("-linux-gnu"):
            errors += check_glibc(binary)
        if binary.is_file() and runs_here(target):
            try:
                out = subprocess.run([str(binary), "--version"], capture_output=True, text=True)
            except OSError as e:
                errors.append(f"{binary.name} does not run: {e}")
                continue
            if out.returncode != 0 or want_version not in out.stdout:
                errors.append(f"{binary.name} --version: {out.stdout.strip() or out.stderr.strip()!r}, want {want_version}")
            else:
                print(f"{binary.name} --version: {out.stdout.strip()}")
    for name in INSTALLERS:
        want.add(name)
        if not (dir / name).is_file():
            errors.append(f"missing {name}")
    if (dir / FORMULA).is_file():
        errors += check_formula(dir / FORMULA)
    else:
        errors.append(f"missing {FORMULA}")
    want.add(NPM_TARBALL)
    tarball = dir / NPM_TARBALL
    if tarball.is_file():
        errors += check_npm(tarball, want_version)
    else:
        errors.append(f"missing {NPM_TARBALL}")
    # A binary no target makes (a renamed archive, a stale mapping) is a wrong upload.
    for path in sorted(dir.glob("rfx-*")):
        if path.name not in want:
            errors.append(f"unexpected {path.name}: no target in dist-workspace.toml makes it")
    return errors


def main(argv):
    if len(argv) != 3 or argv[1] not in ("extract", "check"):
        print(__doc__, file=sys.stderr)
        return 2
    dir = Path(argv[2])
    errors = extract(dir) if argv[1] == "extract" else check(dir)
    for e in errors:
        print(f"ERROR: {e}", file=sys.stderr)
    if not errors and argv[1] == "check":
        print(f"release files complete: {len(targets())} targets, version {version()}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
