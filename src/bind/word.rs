//! Word edges: whether a match of a name in source text is the whole name.
//!
//! Read by char, as a whole-identifier search reads them (`\b`): a wide letter next
//! to a name is part of it, so `中stats` and `stats中` do not name `stats`. The byte
//! test `b.is_ascii_alphanumeric() || b == b'_'` made every byte of a wide char an
//! edge: C and C++ `--at` took `中target()` as a call of `target` (2.8.0).
//!
//! Two languages keep their own rule: Zig names are ASCII only, and PHP and Ruby take
//! every byte past 0x7F as part of a name.

use super::cut::Cut;

/// Whether `c` can be part of a name: a letter or digit of any script, or `_`.
pub(crate) fn word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// Whether the char that ends at byte `i` of `s` is a word char or one of `extra`
/// (`$` in JavaScript and Java, `@` in C#). False at the start of `s`.
pub(crate) fn word_before(s: &str, i: usize, extra: &[char]) -> bool {
    s.cut(..i)
        .chars()
        .next_back()
        .is_some_and(|c| word_char(c) || extra.contains(&c))
}

/// Whether the char that starts at byte `i` of `s` is a word char or one of `extra`.
/// False at the end of `s`.
pub(crate) fn word_at(s: &str, i: usize, extra: &[char]) -> bool {
    s.cut(i..)
        .chars()
        .next()
        .is_some_and(|c| word_char(c) || extra.contains(&c))
}

/// Whether `s[a..b]` is a whole word: no word char (nor one of `extra`) touches it.
pub(crate) fn whole(s: &str, a: usize, b: usize, extra: &[char]) -> bool {
    !word_before(s, a, extra) && !word_at(s, b, extra)
}

/// Whether `s` names `w` as a whole word.
pub(crate) fn names(s: &str, w: &str) -> bool {
    s.match_indices(w)
        .any(|(i, _)| whole(s, i, i + w.len(), &[]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_wide_letter_is_part_of_a_name() {
        for s in ["中stats", "stats中", "éstats", "statsé", "_stats", "stats1"] {
            assert!(!names(s, "stats"), "{s}");
        }
        for s in [
            "stats",
            "(stats)",
            "…stats…",
            "a.stats()",
            "→stats",
            "stats—x",
        ] {
            assert!(names(s, "stats"), "{s}");
        }
        assert!(names("中stats stats", "stats"), "the second one is whole");
    }

    #[test]
    fn edges_read_the_char_next_to_the_offset() {
        let s = "中ab…";
        assert!(word_before(s, 3, &[]), "中 ends at byte 3");
        assert!(!word_before(s, 0, &[]), "nothing before the start");
        assert!(!word_at(s, 5, &[]), "… is no word char");
        assert!(!word_at(s, s.len(), &[]), "nothing after the end");
        assert!(whole("$a", 1, 2, &[]));
        assert!(!whole("$a", 1, 2, &['$']), "an extra char is a word char");
        assert!(!whole("a@", 0, 1, &['@']));
    }
}
