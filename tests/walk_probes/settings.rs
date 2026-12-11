//! Settings: `mid` returns before it calls the target when `c.term` is not set, `sets`
//! sets `term` and `never` does not, and both call `mid`. The walk must keep `sets`,
//! leave `never` out, and list it in `unset` under the need `term`.

use super::{Probe, test_names};
use reflex::models::Language;
use serde_json::Value;

fn shows(walk: &Value) -> Result<(), String> {
    let tests: Vec<String> = test_names(walk)
        .into_iter()
        .map(|t| t.to_lowercase())
        .collect();
    if !tests.iter().any(|t| t.contains("sets")) {
        return Err(format!("the walk lists the tests {tests:?}, not `sets`"));
    }
    if tests.iter().any(|t| t.contains("never")) {
        return Err(format!(
            "the walk lists `never`, which does not set what the guard needs: {tests:?}"
        ));
    }
    let unset = walk["unset"].as_array().ok_or("the walk has no `unset`")?;
    let needs: Vec<&str> = unset.iter().filter_map(|u| u["needs"].as_str()).collect();
    if walk["unset_count"] == 1 && needs.iter().any(|n| n.to_lowercase().contains("term")) {
        Ok(())
    } else {
        Err(format!(
            "unset_count is {}, needs {needs:?}; expected 1 test needing `term`",
            walk["unset_count"]
        ))
    }
}

pub fn probe(lang: Language) -> Option<Probe> {
    let (files, target, at): (Vec<(&'static str, &str)>, _, _) = match lang {
        Language::Rust => (
            vec![
                ("src/lib.rs", "pub mod a;\n"),
                (
                    "src/a.rs",
                    "#[derive(Default)]\n\
                     pub struct Cfg { pub term: Option<u8> }\n\
                     impl Cfg {\n\
                     \x20   pub fn term(mut self, t: Option<u8>) -> Self { self.term = t; self }\n\
                     }\n\
                     pub fn leaf() -> u32 { 1 }\n\
                     pub fn mid(c: &Cfg) -> u32 {\n\
                     \x20   if c.term.is_none() {\n\
                     \x20       return 0;\n\
                     \x20   }\n\
                     \x20   leaf()\n\
                     }\n\
                     #[cfg(test)]\n\
                     mod tests {\n\
                     \x20   use super::*;\n\
                     \x20   #[test]\n\
                     \x20   fn sets() { mid(&Cfg::default().term(Some(1))); }\n\
                     \x20   #[test]\n\
                     \x20   fn never() { mid(&Cfg::default()); }\n\
                     }\n",
                ),
            ],
            "leaf",
            ("src/a.rs", "pub fn leaf"),
        ),
        // Gap: the setting check reads Rust source only.
        Language::Go => (
            vec![
                (
                    "a.go",
                    "package p\n\n\
                     type Cfg struct{ Term *byte }\n\n\
                     func Leaf() int { return 1 }\n\n\
                     func Mid(c Cfg) int {\n\
                     \tif c.Term == nil {\n\
                     \t\treturn 0\n\
                     \t}\n\
                     \treturn Leaf()\n\
                     }\n",
                ),
                (
                    "a_test.go",
                    "package p\n\n\
                     import \"testing\"\n\n\
                     func TestSets(t *testing.T) {\n\
                     \tb := byte(1)\n\
                     \tMid(Cfg{Term: &b})\n\
                     }\n\n\
                     func TestNever(t *testing.T) { Mid(Cfg{}) }\n",
                ),
            ],
            "Leaf",
            ("a.go", "func Leaf"),
        ),
        // Gap: the setting check reads Rust source only.
        Language::Python => (
            vec![
                (
                    "a.py",
                    "class Cfg:\n\
                     \x20   def __init__(self, term=None):\n\
                     \x20       self.term = term\n\n\n\
                     def leaf():\n\
                     \x20   return 1\n\n\n\
                     def mid(c):\n\
                     \x20   if c.term is None:\n\
                     \x20       return 0\n\
                     \x20   return leaf()\n",
                ),
                (
                    "test_a.py",
                    "from a import Cfg, mid\n\n\n\
                     def test_sets():\n\
                     \x20   mid(Cfg(term=1))\n\n\n\
                     def test_never():\n\
                     \x20   mid(Cfg())\n",
                ),
            ],
            "leaf",
            ("a.py", "def leaf"),
        ),
        _ => return None,
    };
    Some(Probe {
        files: files.into_iter().map(|(p, t)| (p, t.to_string())).collect(),
        target,
        at,
        shows,
    })
}
