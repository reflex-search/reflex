//! The one way `bind/` cuts text: [`Cut::cut`], which cannot panic.
//!
//! `bind/` reads source text by bytes: it finds a name, then slices around it. A
//! byte offset inside a multi-byte char (`…`, `é`, `中`) made `&s[a..b]` panic,
//! and one panic failed the whole `find_references` call (c034367: `last_name`
//! sliced at `rfind(..) + 1`, the byte after a `…`; three more were found by
//! `tests/wide_chars.rs`). `clippy::string_slice` refuses `s[a..b]` in `bind/`.
//!
//! A cut moves a start inside a char forward to the next char and an end inside a
//! char back to its first byte, and clamps both to the text: the text around a
//! name is still read, and a wrong offset gives a little less text, never a panic.

use std::ops::{Bound, RangeBounds};

pub(crate) trait Cut {
    /// `&self[range]`, with a start inside a char moved to the next char, an end
    /// inside a char moved back to it, both clamped to the text (empty when the
    /// end comes before the start).
    fn cut(&self, range: impl RangeBounds<usize>) -> &str;
}

impl Cut for str {
    #[expect(
        clippy::string_slice,
        reason = "both ends are char boundaries, clamped to the text"
    )]
    fn cut(&self, range: impl RangeBounds<usize>) -> &str {
        let start = match range.start_bound() {
            Bound::Included(&s) => s,
            Bound::Excluded(&s) => s.saturating_add(1),
            Bound::Unbounded => 0,
        };
        let end = match range.end_bound() {
            Bound::Included(&e) => e.saturating_add(1),
            Bound::Excluded(&e) => e,
            Bound::Unbounded => self.len(),
        };
        let start = self.ceil_char_boundary(start.min(self.len()));
        let end = self.floor_char_boundary(end.min(self.len())).max(start);
        &self[start..end]
    }
}

#[cfg(test)]
mod tests {
    use super::Cut;

    #[test]
    fn a_cut_on_boundaries_is_the_slice() {
        let s = "let x = a…b;";
        for a in 0..=s.len() {
            for b in a..=s.len() {
                if s.is_char_boundary(a) && s.is_char_boundary(b) {
                    assert_eq!(s.cut(a..b), s.get(a..b).unwrap());
                }
            }
        }
        assert_eq!(s.cut(..), s);
        assert_eq!(s.cut(4..), "x = a…b;");
        assert_eq!(s.cut(..=2), "let");
    }

    #[test]
    fn a_cut_inside_a_char_moves_to_the_chars_around_it() {
        let s = "x…args"; // `…` is bytes 1..4
        // A start inside `…` moves past it; an end inside it moves back before it.
        assert_eq!(s.cut(2..), "args");
        assert_eq!(s.cut(..2), "x");
        assert_eq!(s.cut(2..3), "");
        // Past the end, and an end before the start.
        assert_eq!(s.cut(4..99), "args");
        assert_eq!(s.cut(99..), "");
        let (a, b) = (5, 4);
        assert_eq!(s.cut(a..b), "");
    }
}
