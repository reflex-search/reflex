# Release Management

Reflex follows **semantic versioning** (SemVer) with a simple manual release workflow powered by cargo-dist.

## Semantic Versioning

Version format: `MAJOR.MINOR.PATCH` (e.g., `0.2.7`)

- **MAJOR**: Breaking changes (incompatible API changes)
- **MINOR**: New features (backward-compatible functionality)
- **PATCH**: Bug fixes (backward-compatible bug fixes)

**Examples:**
- `0.2.6 → 0.2.7`: Bug fix (PATCH bump)
- `0.2.7 → 0.3.0`: New feature like `--timeout` flag (MINOR bump)
- `0.3.0 → 1.0.0`: Breaking change or stable release (MAJOR bump)

## Creating a Release

**Install `cargo-release` (one-time setup):**

```bash
cargo install cargo-release
```

**One command to rule them all:**

```bash
cargo release patch   # bug fix   (e.g. 1.4.0 → 1.4.1)
cargo release minor   # new feature (e.g. 1.4.0 → 1.5.0)
cargo release major   # breaking change (e.g. 1.4.0 → 2.0.0)
```

`cargo-release` automatically:
1. Bumps the version in `Cargo.toml`
2. Commits with `chore: bump version to X.Y.Z`
3. Creates and pushes the `vX.Y.Z` tag

**Alternatively, trigger a release from the GitHub UI** without a local checkout:
1. Go to **Actions → Bump & Release** in the GitHub repository
2. Click **Run workflow**, choose `patch`, `minor`, or `major`, and confirm

**That's it!** When you push the tag, GitHub Actions automatically:
- Builds binaries for every target in `dist-workspace.toml`
- Extracts the raw executables from the cargo-dist archives (`scripts/release_assets.py extract`)
- Checks every release file (`scripts/release_assets.py check`), then creates a GitHub Release with:
  - Raw binaries (e.g., `rfx-search-x86_64-unknown-linux-gnu`, `rfx-search-x86_64-pc-windows-msvc.exe`)
  - The cargo-dist archives, the shell and PowerShell installers and the npm package
  - Release notes from git-cliff
- Publishes to crates.io and npm (`publish-packages.yml`)

## Dry Run on Pull Requests

A pull request that changes a release file runs the whole release, except the
`Create GitHub Release` step. Release files: `release.yml`, `publish-packages.yml`,
`bump-and-release.yml`, `dist-workspace.toml`, `release.toml`, `cliff.toml`,
`Cargo.toml`, `Cargo.lock`, `build.rs`, `rust-toolchain(.toml)` and
`scripts/release_assets.py` (the `RELEASE_FILES` pattern in `release.yml`).

- **Release workflow:** every target is built, the npm package is packed and audited,
  the binaries are extracted, the release files are checked, and the release notes are
  written. Nothing is uploaded to a release.
- **`cargo release patch --no-confirm`** (job `release-config`): cargo-release's own dry
  run. It reads `release.toml` and runs the version replacements (each fails on a
  match count other than `exactly`), and commits, tags and pushes nothing.

Most release fixes so far were found at a tag push: a retired runner (`b771706`), `npm
audit fix` (`3b9a2de`), links in the npm tarball (`3569b84`, `a6d0295`), a
`release.toml` cargo-release could not read (`b0623d9`). The dry run runs the same
steps on a pull request, so failures like these show there, before a tag exists. (A
runner retired after the last release-file pull request still shows only at the tag.)

The dry run cannot run `publish-packages.yml`: its jobs depend on events (a tag push,
`workflow_run` from one) that a pull request does not send. `tests/publish_triggers.rs`
plays those events instead. For each story (a tag release, a prerelease, a failed Release
run, a pull request, a push to `main`, a dispatch, a release made by hand) it reads the
workflow, evaluates its `on:` filters and every `if:`, runs the bash steps that set
outputs, and counts the steps that run `cargo publish` and `npm publish`: once per
release, never for a pull request or a prerelease, and crates.io never on
`workflow_run`. It also puts each past trigger bug (`2efd6f7`, `a20908b`, `808b821`,
`3b416fe`) back into the workflow's text and checks that it fails.

## What Gets Released

The GitHub Release contains, for each target in `dist-workspace.toml`:

- `rfx-search-<target>` (`.exe` on Windows): the raw executable
- `reflex-search-<target>.tar.xz` (`.zip` on Windows): the cargo-dist archive the
  installers and the npm package download

and once:

- `reflex-search-installer.sh`: shell install script (`curl | sh`)
- `reflex-search-installer.ps1`: PowerShell install script
- `reflex-search-npm-package.tar.gz`: the npm package (`npm publish` reads it)

The raw binaries have had the `rfx-search-` prefix since v1.0.0. Nothing in this
repository downloads them, but users may, so `scripts/release_assets.py check` fails
on any other name.

## Workflow Configuration

Releases are configured in:
- **`release.toml`** - cargo-release configuration (tag format, commit message, publish disabled)
- **`dist-workspace.toml`** - cargo-dist configuration (targets, installers, npm package)
- **`cliff.toml`** - git-cliff configuration (the GitHub release notes only)
- **`.github/workflows/release.yml`** - builds, checks and creates the release; the dry run
- **`.github/workflows/publish-packages.yml`** - publishes to crates.io and npm
- **`.github/workflows/bump-and-release.yml`** - workflow_dispatch trigger for UI-initiated releases
- **`scripts/release_assets.py`** - extracts the raw binaries and checks the release files

## CHANGELOG.md Format

`CHANGELOG.md` is written by hand: each change adds its entry under `## [Unreleased]`.
A release adds only `## [x.y.z] - date` under that heading (a `pre-release-replacements`
row in `release.toml`), so the entries above it become the release's section. Until
2026-12-10 a git-cliff hook in `release.toml` rewrote the whole file from commit
titles; the 2.4.0 and 2.5.0 bumps did not run it.

```markdown
# Changelog

All notable changes to Reflex will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [1.1.0] - 2025-11-03

### Added
- Query timeout support with `--timeout` flag
- HTTP API timeout parameter

### Fixed
- Handle empty files without panicking

## [1.0.0] - 2025-11-01

### Added
- Initial release
- Trigram-based full-text search
- Symbol-aware filtering
- Multi-language support
```
