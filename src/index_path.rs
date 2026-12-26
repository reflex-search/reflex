//! The one spelling of a file's path in the index.
//!
//! The stores, `meta.db` and every lookup by path use [`IndexPath`]: relative to the
//! index root, `/` between parts. `Path::join`, `strip_prefix` and a directory walk
//! spell a path the OS's way (`src\util.rs` on Windows), and a lookup with that
//! spelling misses without an error. Clippy refuses `Path::to_string_lossy` and
//! `Path::to_str` (`clippy.toml`), and a test refuses a hand-written `\` → `/`
//! rewrite outside this module, so a path becomes text here or nowhere.

use crate::errors::ReflexError;
use std::borrow::Cow;
use std::fmt;
use std::path::{Component, Path};

/// A file's path as the index stores it: relative to the index root, `/` between
/// parts, no `.`, `..` or empty part. Empty is the index root itself (a directory).
///
/// Build one with [`IndexPath::given`] (an argument), [`IndexPath::under`] (a path on
/// disk), [`IndexPath::parse`] or [`IndexPath::relative`] (a config value, a resolver's
/// answer), or [`IndexPath::stored`] (text read back from the index).
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct IndexPath(String);

impl IndexPath {
    /// `path` relative to `root`. `None` when `path` is not under `root`, or when its
    /// `..` parts climb above it.
    pub fn under(root: &Path, path: &Path) -> Option<Self> {
        Self::relative(path.strip_prefix(root).ok()?)
    }

    /// A file a resolver or an argument names as text: absolute (under `root`) or
    /// relative to `root`.
    pub fn named(root: &Path, text: &str) -> Option<Self> {
        let path = Path::new(text);
        if path.is_absolute() {
            Self::under(root, path)
        } else {
            Self::relative(path)
        }
    }

    /// A relative path given as text. On Windows both `\` and `/` separate parts;
    /// elsewhere only `/` does, and `\` is part of a name. `None` as in
    /// [`IndexPath::relative`].
    pub fn parse(text: &str) -> Option<Self> {
        Self::relative(Path::new(text))
    }

    /// A relative path: `.` parts are dropped and `..` parts fold. `None` for an
    /// absolute path, or when the `..` parts climb above the start.
    pub fn relative(rel: &Path) -> Option<Self> {
        let mut parts: Vec<Cow<str>> = Vec::new();
        for c in rel.components() {
            match c {
                Component::Normal(s) => parts.push(s.to_string_lossy()),
                Component::CurDir => {}
                Component::ParentDir => {
                    parts.pop()?;
                }
                Component::RootDir | Component::Prefix(_) => return None,
            }
        }
        Some(Self(parts.join("/")))
    }

    /// A path a user or an agent gives (an argument of the CLI or of an MCP tool): the
    /// one answer to "is it inside the index?". Inside is a relative path that does not
    /// climb above `root`, or a path that resolves under it (absolute, or
    /// `../root/x.rs`; spelled as given or with links resolved). Any other is an error.
    ///
    /// Each command decided this alone, and `context --path` and `refs --at` did not:
    /// they answered for `/etc` with `can_trust_results: true`.
    pub fn given(root: &Path, text: &str) -> Result<Self, ReflexError> {
        if let Some(rel) = Self::parse(text) {
            return Ok(rel);
        }
        let path = root.join(text);
        let real_root = root.canonicalize().ok();
        let real_path = path.canonicalize().ok();
        [Some(root), real_root.as_deref()]
            .into_iter()
            .flatten()
            .find_map(|r| {
                [Some(path.as_path()), real_path.as_deref()]
                    .into_iter()
                    .flatten()
                    .find_map(|p| Self::under(r, p))
            })
            .ok_or_else(|| {
                ReflexError::InvalidParams(format!(
                    "'{text}' is outside the indexed root ({}); the index covers only files \
                     under it",
                    slash(real_root.as_deref().unwrap_or(root))
                ))
            })
    }

    /// Text already in this spelling: read back from the index (a store, a `meta.db`
    /// row, a search result), or kept as text after an `IndexPath` built it.
    pub fn stored(text: impl Into<String>) -> Self {
        let text = text.into();
        debug_assert!(
            !cfg!(windows) || !text.contains('\\'),
            "not an index path: {text}"
        );
        Self(text)
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    pub fn into_string(self) -> String {
        self.0
    }

    /// The index root itself.
    pub fn is_root(&self) -> bool {
        self.0.is_empty()
    }
}

impl fmt::Display for IndexPath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl AsRef<str> for IndexPath {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl AsRef<Path> for IndexPath {
    fn as_ref(&self) -> &Path {
        Path::new(&self.0)
    }
}

impl std::borrow::Borrow<str> for IndexPath {
    fn borrow(&self) -> &str {
        &self.0
    }
}

impl PartialEq<str> for IndexPath {
    fn eq(&self, other: &str) -> bool {
        self.0 == other
    }
}

impl PartialEq<&str> for IndexPath {
    fn eq(&self, other: &&str) -> bool {
        self.0 == *other
    }
}

impl From<IndexPath> for String {
    fn from(p: IndexPath) -> String {
        p.0
    }
}

/// Any path with `/` between parts, nothing folded: `/x/y` on Unix, `C:/x/y` on
/// Windows. For text that is not an [`IndexPath`] but must read the same on every
/// OS (a resolver's absolute candidate, a digest input).
pub fn slash(path: &Path) -> String {
    let mut out = String::new();
    for c in path.components() {
        match c {
            Component::Prefix(p) => out.push_str(&p.as_os_str().to_string_lossy()),
            Component::RootDir => out.push('/'),
            other => {
                if !out.is_empty() && !out.ends_with('/') {
                    out.push('/');
                }
                out.push_str(&other.as_os_str().to_string_lossy());
            }
        }
    }
    out
}

/// Path text as typed (an argument), with `/` between parts and nothing else
/// changed: a trailing `/` and `.` parts stay. On Windows `\` separates parts too.
pub fn slash_text(text: &str) -> String {
    text.split(std::path::is_separator)
        .collect::<Vec<_>>()
        .join("/")
}

/// `path` relative to `root`, with `/`: the [`IndexPath`] text, `""` for `root`
/// itself. A path outside `root` keeps its absolute spelling, with `/` ([`slash`]).
/// For a directory or file that resolvers and config lists name either way.
pub fn rel_slash(root: &Path, path: &Path) -> String {
    IndexPath::under(root, path).map_or_else(|| slash(path), IndexPath::into_string)
}

/// The names of the directories `path` is in, below `root` (not the file name; a
/// path outside `root` yields none). For filters such as "not in a `vendor/`
/// directory": the directories above the root are not the project's.
pub fn dirs_under<'a>(root: &Path, path: &'a Path) -> impl Iterator<Item = &'a std::ffi::OsStr> {
    let rel = path.strip_prefix(root).unwrap_or(Path::new(""));
    let mut parts: Vec<&std::ffi::OsStr> = rel
        .components()
        .filter_map(|c| match c {
            Component::Normal(s) => Some(s),
            _ => None,
        })
        .collect();
    parts.pop();
    parts.into_iter()
}

/// `dir/rel` with `.` and `..` folded without touching the disk, `/`-separated.
/// An absolute `dir` (or `rel`) stays absolute. `None` when `..` climbs above the
/// start or nothing is left. Either separator is read in both arguments, on every
/// OS: these are paths written in config files and import strings.
///
/// Resolvers used `canonicalize()`, which reads the disk relative to the process's
/// working directory: a root-relative path resolved only when the process ran in
/// the root.
pub fn fold_path(dir: &str, rel: &str) -> Option<String> {
    let rel = rel.replace('\\', "/");
    let dir = dir.replace('\\', "/");
    let (absolute, joined) = if rel.starts_with('/') {
        (true, rel)
    } else {
        (dir.starts_with('/'), format!("{dir}/{rel}"))
    };
    let mut parts: Vec<&str> = Vec::new();
    for seg in joined.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                parts.pop()?;
            }
            s => parts.push(s),
        }
    }
    if parts.is_empty() {
        return None;
    }
    let body = parts.join("/");
    Some(if absolute { format!("/{body}") } else { body })
}

/// The directory part of a `/`-separated file path (`""` for a bare name).
pub fn parent_dir(file: &str) -> &str {
    file.rsplit_once('/').map_or("", |(dir, _)| dir)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn a_path_under_the_root_is_relative_with_slashes() {
        let root = PathBuf::from("/work/repo");
        let file = root.join("src").join("cli").join("mod.rs");
        assert_eq!(IndexPath::under(&root, &file).unwrap(), "src/cli/mod.rs");
        assert_eq!(IndexPath::under(&root, &root).unwrap(), "");
        assert!(IndexPath::under(&root, Path::new("/elsewhere/a.rs")).is_none());
    }

    #[test]
    fn dots_fold_and_climbing_out_is_refused() {
        assert_eq!(IndexPath::parse("./src/./a.rs").unwrap(), "src/a.rs");
        assert_eq!(IndexPath::parse("src/x/../a.rs").unwrap(), "src/a.rs");
        assert!(IndexPath::parse("../a.rs").is_none());
        assert!(IndexPath::parse("/abs/a.rs").is_none());
    }

    #[cfg(windows)]
    #[test]
    fn windows_backslashes_are_separators() {
        assert_eq!(IndexPath::parse(r"src\util.rs").unwrap(), "src/util.rs");
        let root = PathBuf::from(r"C:\work\repo");
        let file = PathBuf::from(r"C:\work\repo\crates\a\Cargo.toml");
        assert_eq!(
            IndexPath::under(&root, &file).unwrap(),
            "crates/a/Cargo.toml"
        );
        assert_eq!(slash(&file), "C:/work/repo/crates/a/Cargo.toml");
    }

    #[cfg(unix)]
    #[test]
    fn a_unix_backslash_is_part_of_a_name() {
        assert_eq!(IndexPath::parse(r"src\util.rs").unwrap(), r"src\util.rs");
        assert_eq!(slash(Path::new(r"/x/a\b")), r"/x/a\b");
    }

    #[test]
    fn slash_keeps_absolute_paths_absolute() {
        assert_eq!(slash(Path::new("a/b")), "a/b");
        assert_eq!(slash(&PathBuf::from("/").join("x").join("y")), "/x/y");
    }

    /// Every `.rs` file of the crate, its tests and its build script. Gitignored trees
    /// are left out: the benchmark corpora under `benches/efficacy/corpus/` are other
    /// projects' code.
    fn rust_sources() -> Vec<PathBuf> {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let mut out = vec![root.join("build.rs")];
        for dir in ["src", "tests", "benches"] {
            let walk = crate::walk_order::walk_builder(root.join(dir))
                .require_git(false)
                .build();
            out.extend(
                walk.flatten()
                    .map(|e| e.into_path())
                    .filter(|p| p.extension().is_some_and(|x| x == "rs")),
            );
        }
        out.sort();
        out
    }

    /// A separator rewritten by hand (`.replace('\\', "/")`, `MAIN_SEPARATOR`) is
    /// the fix each earlier Windows path bug needed where it was missing (REF-173,
    /// 9721504, 734cf05, 02fb4f7, a2de86e). Paths become text in this module only; Clippy refuses the conversions elsewhere
    /// (`clippy.toml`), and this test refuses the rewrites.
    #[test]
    fn separators_are_rewritten_only_here() {
        // `replace('\\', "/")` or `replace("\\", '/')` as source text; a PHP or C#
        // string unescape (`replace("\\\\", "\\")`) is not a path.
        let rewrite =
            regex::Regex::new(r#"replace\(\s*(?:'\\\\'|"\\\\")\s*,\s*(?:"/"|'/')|MAIN_SEPARATOR"#)
                .unwrap();
        let here = Path::new(file!()).file_name().unwrap();
        let mut found = Vec::new();
        for path in rust_sources() {
            if path.ends_with(Path::new("src").join(here)) {
                continue;
            }
            let text = std::fs::read_to_string(&path).unwrap();
            for (i, line) in text.lines().enumerate() {
                if rewrite.is_match(line) {
                    found.push(format!("{}:{}: {}", path.display(), i + 1, line.trim()));
                }
            }
        }
        assert!(
            found.is_empty(),
            "separators rewritten outside src/index_path.rs; build the text with \
             IndexPath, rel_slash, slash or slash_text instead:\n{}",
            found.join("\n")
        );
    }

    #[test]
    fn fold_path_joins_and_folds() {
        assert_eq!(fold_path("src/a", "../b.rs").unwrap(), "src/b.rs");
        assert_eq!(fold_path("/abs", "./x").unwrap(), "/abs/x");
        assert_eq!(fold_path("", r"lib\x.rb").unwrap(), "lib/x.rb");
        assert!(fold_path("", "../x").is_none());
    }
}
