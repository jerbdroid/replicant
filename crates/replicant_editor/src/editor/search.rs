//! Pure-Rust in-file search engine supporting plain text, case-sensitivity,
//! whole-word matching, and lightweight regular expressions.

use std::ops::Range;

/// Options controlling how in-file search matches text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SearchOptions {
    pub case_sensitive: bool,
    pub whole_word: bool,
    pub regex: bool,
}

/// A single search match expressed in document char indices and 0-based line numbers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchMatch {
    /// Half-open char-index range `[start, end)` in the document.
    pub char_range: Range<usize>,
    /// 0-based line index where the match starts.
    pub start_line: usize,
    /// 0-based line index where the match ends (inclusive).
    pub end_line: usize,
}

/// Result of running a search query over a document buffer.
#[derive(Debug, Clone, Default)]
pub struct SearchResult {
    pub matches: Vec<SearchMatch>,
    pub error: Option<String>,
}

/// Finds all non-overlapping matches of `query` in `text` according to `options`.
#[must_use]
pub fn find_matches(text: &str, query: &str, options: SearchOptions) -> SearchResult {
    if query.is_empty() {
        return SearchResult::default();
    }

    let chars: Vec<char> = text.chars().collect();
    if chars.is_empty() {
        return SearchResult::default();
    }

    // Precompute line index for every char position so match line lookup is O(1).
    let mut char_lines = Vec::with_capacity(chars.len() + 1);
    let mut current_line = 0usize;
    for &ch in &chars {
        char_lines.push(current_line);
        if ch == '\n' {
            current_line += 1;
        }
    }
    char_lines.push(current_line);

    let raw_ranges = if options.regex {
        match Regex::compile(query, options.case_sensitive) {
            Ok(re) => re.find_all(&chars, options.whole_word),
            Err(err) => {
                return SearchResult {
                    matches: Vec::new(),
                    error: Some(err),
                };
            }
        }
    } else {
        find_plain_matches(&chars, query, options)
    };

    let matches = raw_ranges
        .into_iter()
        .map(|char_range| {
            let start_line = char_lines[char_range.start];
            let end_idx = if char_range.end > char_range.start {
                char_range.end - 1
            } else {
                char_range.start
            };
            let end_line = char_lines[end_idx];
            SearchMatch {
                char_range,
                start_line,
                end_line,
            }
        })
        .collect();

    SearchResult {
        matches,
        error: None,
    }
}

/// Returns the index of the first match starting at or after `from_char`, wrapping around to `0`.
#[must_use]
pub fn nearest_match_index(matches: &[SearchMatch], from_char: usize) -> Option<usize> {
    if matches.is_empty() {
        return None;
    }
    let idx = matches.partition_point(|m| m.char_range.start < from_char);
    if idx < matches.len() {
        Some(idx)
    } else {
        Some(0)
    }
}

/// Returns `(byte_range_in_line, is_active)` for all matches overlapping `line_idx`.
#[must_use]
pub fn line_match_byte_ranges(
    matches: &[SearchMatch],
    active_index: Option<usize>,
    line_idx: usize,
    line_text: &str,
    line_char_range: Range<usize>,
) -> Vec<(Range<usize>, bool)> {
    if matches.is_empty() {
        return Vec::new();
    }

    // Binary search for the first match whose `end_line >= line_idx`.
    let first = matches.partition_point(|m| m.end_line < line_idx);
    if first >= matches.len() {
        return Vec::new();
    }

    let mut out = Vec::new();
    for (idx, m) in matches.iter().enumerate().skip(first) {
        if m.start_line > line_idx {
            break;
        }
        let s = m.char_range.start.max(line_char_range.start);
        let e = m.char_range.end.min(line_char_range.end);
        if s < e {
            let sb = char_col_to_byte(line_text, s - line_char_range.start);
            let eb = char_col_to_byte(line_text, e - line_char_range.start);
            if sb < eb {
                out.push((sb..eb, active_index == Some(idx)));
            }
        }
    }
    out
}

/// Replaces all `matches` in `text` with `replacement` in a single pass.
#[must_use]
pub fn replace_all_in_text(text: &str, matches: &[SearchMatch], replacement: &str) -> String {
    if matches.is_empty() {
        return text.to_owned();
    }
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut cursor = 0usize;
    for m in matches {
        if m.char_range.start < cursor || m.char_range.end > chars.len() {
            continue;
        }
        for &c in &chars[cursor..m.char_range.start] {
            out.push(c);
        }
        out.push_str(replacement);
        cursor = m.char_range.end;
    }
    for &c in &chars[cursor..] {
        out.push(c);
    }
    out
}

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

fn check_whole_word(chars: &[char], start: usize, end: usize) -> bool {
    let before_ok = start == 0 || !is_word_char(chars[start - 1]);
    let after_ok = end >= chars.len() || !is_word_char(chars[end]);
    before_ok && after_ok
}

fn chars_equal(a: char, b: char, case_sensitive: bool) -> bool {
    if case_sensitive || a == b {
        return a == b;
    }
    if a.is_ascii() && b.is_ascii() {
        return a.eq_ignore_ascii_case(&b);
    }
    a.to_lowercase().eq(b.to_lowercase())
}

fn find_plain_matches(
    chars: &[char],
    query: &str,
    options: SearchOptions,
) -> Vec<Range<usize>> {
    let needle: Vec<char> = query.chars().collect();
    if needle.is_empty() || needle.len() > chars.len() {
        return Vec::new();
    }

    let mut out = Vec::new();
    let mut i = 0usize;
    let limit = chars.len() - needle.len();
    while i <= limit {
        let mut matched = true;
        for j in 0..needle.len() {
            if !chars_equal(chars[i + j], needle[j], options.case_sensitive) {
                matched = false;
                break;
            }
        }
        if matched {
            let end = i + needle.len();
            if !options.whole_word || check_whole_word(chars, i, end) {
                out.push(i..end);
                i = end;
                continue;
            }
        }
        i += 1;
    }
    out
}

fn char_col_to_byte(line: &str, col_chars: usize) -> usize {
    line.char_indices()
        .nth(col_chars)
        .map_or(line.len(), |(byte_idx, _)| byte_idx)
}

// =============================================================================
// Compact Pure-Rust Regex Engine (supports common in-editor search syntax)
// =============================================================================

const REGEX_MAX_STEPS_PER_START: usize = 50_000;

#[derive(Debug, Clone)]
enum Expr {
    Empty,
    Concat(Vec<Expr>),
    Alt(Vec<Expr>),
    Atom(Atom),
    Repeat {
        expr: Box<Expr>,
        min: usize,
        max: Option<usize>,
        lazy: bool,
    },
}

#[derive(Debug, Clone)]
enum Atom {
    Literal(char),
    Any, // '.' (matches any char except '\n')
    Class { negated: bool, items: Vec<ClassItem> },
    StartLine,     // '^'
    EndLine,       // '$'
    WordBoundary,  // '\b'
    NonWordBound,  // '\B'
}

#[derive(Debug, Clone)]
enum ClassItem {
    Single(char),
    Range(char, char),
    Digit,
    NonDigit,
    Word,
    NonWord,
    Space,
    NonSpace,
}

struct Regex {
    expr: Expr,
    case_sensitive: bool,
}

impl Regex {
    fn compile(pattern: &str, case_sensitive: bool) -> Result<Self, String> {
        let chars: Vec<char> = pattern.chars().collect();
        let mut parser = RegexParser {
            chars: &chars,
            pos: 0,
        };
        let expr = parser.parse_alt()?;
        if parser.pos < chars.len() {
            return Err(format!(
                "Unexpected '{}' at column {}",
                chars[parser.pos],
                parser.pos + 1
            ));
        }
        Ok(Self {
            expr,
            case_sensitive,
        })
    }

    fn find_all(&self, chars: &[char], whole_word: bool) -> Vec<Range<usize>> {
        let mut out = Vec::new();
        let mut i = 0usize;
        while i <= chars.len() {
            let mut steps = 0usize;
            if let Some(end) = self.match_at(chars, i, &mut steps) {
                if end > i {
                    if !whole_word || check_whole_word(chars, i, end) {
                        out.push(i..end);
                        i = end;
                        continue;
                    }
                }
            }
            i += 1;
        }
        out
    }

    fn match_at(&self, chars: &[char], start: usize, steps: &mut usize) -> Option<usize> {
        let mut ends = Vec::new();
        self.eval(&self.expr, chars, start, steps, &mut ends);
        ends.into_iter().next()
    }

    /// Evaluates `expr` starting at `pos`, pushing candidate end positions in priority order
    /// (first candidate is preferred, respecting greedy/lazy order).
    fn eval(
        &self,
        expr: &Expr,
        chars: &[char],
        pos: usize,
        steps: &mut usize,
        out: &mut Vec<usize>,
    ) {
        *steps += 1;
        if *steps > REGEX_MAX_STEPS_PER_START {
            return;
        }

        match expr {
            Expr::Empty => out.push(pos),
            Expr::Atom(atom) => {
                if let Some(next) = self.match_atom(atom, chars, pos) {
                    out.push(next);
                }
            }
            Expr::Concat(parts) => {
                self.eval_concat(parts, 0, chars, pos, steps, out);
            }
            Expr::Alt(branches) => {
                for branch in branches {
                    self.eval(branch, chars, pos, steps, out);
                    if *steps > REGEX_MAX_STEPS_PER_START {
                        break;
                    }
                }
            }
            Expr::Repeat {
                expr: inner,
                min,
                max,
                lazy,
            } => {
                self.eval_repeat(inner, *min, *max, *lazy, 0, chars, pos, steps, out);
            }
        }
    }

    fn eval_concat(
        &self,
        parts: &[Expr],
        idx: usize,
        chars: &[char],
        pos: usize,
        steps: &mut usize,
        out: &mut Vec<usize>,
    ) {
        if idx >= parts.len() {
            out.push(pos);
            return;
        }
        let mut mids = Vec::new();
        self.eval(&parts[idx], chars, pos, steps, &mut mids);
        // Deduplicate intermediate positions while preserving priority order.
        let mut seen = Vec::with_capacity(mids.len());
        for mid in mids {
            if seen.contains(&mid) {
                continue;
            }
            seen.push(mid);
            self.eval_concat(parts, idx + 1, chars, mid, steps, out);
            if *steps > REGEX_MAX_STEPS_PER_START {
                break;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_repeat(
        &self,
        inner: &Expr,
        min: usize,
        max: Option<usize>,
        lazy: bool,
        count: usize,
        chars: &[char],
        pos: usize,
        steps: &mut usize,
        out: &mut Vec<usize>,
    ) {
        *steps += 1;
        if *steps > REGEX_MAX_STEPS_PER_START {
            return;
        }

        let can_stop = count >= min;
        let can_continue = max.is_none_or(|m| count < m);

        if lazy && can_stop {
            out.push(pos);
        }

        if can_continue {
            let mut nexts = Vec::new();
            self.eval(inner, chars, pos, steps, &mut nexts);
            let mut seen = Vec::with_capacity(nexts.len());
            for next in nexts {
                // Prevent infinite loop on zero-width repetitions after reaching `min`.
                if next == pos && count >= min {
                    continue;
                }
                if seen.contains(&next) {
                    continue;
                }
                seen.push(next);
                self.eval_repeat(inner, min, max, lazy, count + 1, chars, next, steps, out);
                if *steps > REGEX_MAX_STEPS_PER_START {
                    break;
                }
            }
        }

        if !lazy && can_stop {
            out.push(pos);
        }
    }

    fn match_atom(&self, atom: &Atom, chars: &[char], pos: usize) -> Option<usize> {
        match atom {
            Atom::Literal(expected) => {
                let &ch = chars.get(pos)?;
                chars_equal(ch, *expected, self.case_sensitive).then_some(pos + 1)
            }
            Atom::Any => {
                let &ch = chars.get(pos)?;
                (ch != '\n').then_some(pos + 1)
            }
            Atom::Class { negated, items } => {
                let &ch = chars.get(pos)?;
                let mut hit = false;
                for item in items {
                    if self.match_class_item(item, ch) {
                        hit = true;
                        break;
                    }
                }
                if *negated {
                    (!hit && ch != '\n').then_some(pos + 1)
                } else {
                    hit.then_some(pos + 1)
                }
            }
            Atom::StartLine => {
                let ok = pos == 0 || chars.get(pos - 1) == Some(&'\n');
                ok.then_some(pos)
            }
            Atom::EndLine => {
                let ok = pos == chars.len() || chars.get(pos) == Some(&'\n');
                ok.then_some(pos)
            }
            Atom::WordBoundary => {
                let before = pos > 0 && is_word_char(chars[pos - 1]);
                let after = pos < chars.len() && is_word_char(chars[pos]);
                (before != after).then_some(pos)
            }
            Atom::NonWordBound => {
                let before = pos > 0 && is_word_char(chars[pos - 1]);
                let after = pos < chars.len() && is_word_char(chars[pos]);
                (before == after).then_some(pos)
            }
        }
    }

    fn match_class_item(&self, item: &ClassItem, ch: char) -> bool {
        match item {
            ClassItem::Single(c) => chars_equal(ch, *c, self.case_sensitive),
            ClassItem::Range(lo, hi) => {
                if self.case_sensitive {
                    ch >= *lo && ch <= *hi
                } else {
                    let c = ch.to_ascii_lowercase();
                    let l = lo.to_ascii_lowercase();
                    let h = hi.to_ascii_lowercase();
                    (ch >= *lo && ch <= *hi) || (c >= l && c <= h)
                }
            }
            ClassItem::Digit => ch.is_ascii_digit(),
            ClassItem::NonDigit => !ch.is_ascii_digit(),
            ClassItem::Word => is_word_char(ch),
            ClassItem::NonWord => !is_word_char(ch),
            ClassItem::Space => ch.is_whitespace(),
            ClassItem::NonSpace => !ch.is_whitespace(),
        }
    }
}

struct RegexParser<'a> {
    chars: &'a [char],
    pos: usize,
}

impl<'a> RegexParser<'a> {
    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn next(&mut self) -> Option<char> {
        let ch = self.peek()?;
        self.pos += 1;
        Some(ch)
    }

    fn parse_alt(&mut self) -> Result<Expr, String> {
        let mut branches = vec![self.parse_concat()?];
        while self.peek() == Some('|') {
            self.pos += 1;
            branches.push(self.parse_concat()?);
        }
        if branches.len() == 1 {
            Ok(branches.pop().unwrap())
        } else {
            Ok(Expr::Alt(branches))
        }
    }

    fn parse_concat(&mut self) -> Result<Expr, String> {
        let mut parts = Vec::new();
        while let Some(ch) = self.peek() {
            if ch == ')' || ch == '|' {
                break;
            }
            parts.push(self.parse_quantified()?);
        }
        match parts.len() {
            0 => Ok(Expr::Empty),
            1 => Ok(parts.pop().unwrap()),
            _ => Ok(Expr::Concat(parts)),
        }
    }

    fn parse_quantified(&mut self) -> Result<Expr, String> {
        let mut expr = self.parse_primary()?;
        while let Some(ch) = self.peek() {
            let (min, max) = match ch {
                '*' => {
                    self.pos += 1;
                    (0, None)
                }
                '+' => {
                    self.pos += 1;
                    (1, None)
                }
                '?' => {
                    self.pos += 1;
                    (0, Some(1))
                }
                '{' => {
                    let saved = self.pos;
                    if let Some((lo, hi)) = self.try_parse_brace_quantifier()? {
                        (lo, hi)
                    } else {
                        self.pos = saved;
                        break;
                    }
                }
                _ => break,
            };
            let lazy = if self.peek() == Some('?') {
                self.pos += 1;
                true
            } else {
                false
            };
            expr = Expr::Repeat {
                expr: Box::new(expr),
                min,
                max,
                lazy,
            };
        }
        Ok(expr)
    }

    fn try_parse_brace_quantifier(&mut self) -> Result<Option<(usize, Option<usize>)>, String> {
        if self.next() != Some('{') {
            return Ok(None);
        }
        let Some(min) = self.parse_number() else {
            return Ok(None);
        };
        let max = if self.peek() == Some(',') {
            self.pos += 1;
            if self.peek() == Some('}') {
                None
            } else {
                let Some(hi) = self.parse_number() else {
                    return Ok(None);
                };
                if hi < min {
                    return Err("Invalid repetition range {min,max}: max < min".to_string());
                }
                Some(hi)
            }
        } else {
            Some(min)
        };
        if self.next() != Some('}') {
            return Ok(None);
        }
        Ok(Some((min, max)))
    }

    fn parse_number(&mut self) -> Option<usize> {
        let start = self.pos;
        let mut val = 0usize;
        while let Some(ch) = self.peek() {
            if let Some(d) = ch.to_digit(10) {
                val = val.saturating_mul(10).saturating_add(d as usize);
                self.pos += 1;
            } else {
                break;
            }
        }
        (self.pos > start).then_some(val)
    }

    fn parse_primary(&mut self) -> Result<Expr, String> {
        let Some(ch) = self.next() else {
            return Err("Unexpected end of pattern".to_string());
        };
        match ch {
            '(' => {
                // Support non-capturing `(?:...)` transparently.
                if self.peek() == Some('?') && self.chars.get(self.pos + 1) == Some(&':') {
                    self.pos += 2;
                }
                let inner = self.parse_alt()?;
                if self.next() != Some(')') {
                    return Err("Unclosed '(' in regex".to_string());
                }
                Ok(inner)
            }
            '[' => self.parse_class(),
            '.' => Ok(Expr::Atom(Atom::Any)),
            '^' => Ok(Expr::Atom(Atom::StartLine)),
            '$' => Ok(Expr::Atom(Atom::EndLine)),
            '\\' => self.parse_escape(),
            '*' | '+' | '?' => Err(format!("Nothing to repeat before '{ch}'")),
            other => Ok(Expr::Atom(Atom::Literal(other))),
        }
    }

    fn parse_escape(&mut self) -> Result<Expr, String> {
        let Some(ch) = self.next() else {
            return Err("Trailing '\\' in regex".to_string());
        };
        let atom = match ch {
            'd' => Atom::Class {
                negated: false,
                items: vec![ClassItem::Digit],
            },
            'D' => Atom::Class {
                negated: false,
                items: vec![ClassItem::NonDigit],
            },
            'w' => Atom::Class {
                negated: false,
                items: vec![ClassItem::Word],
            },
            'W' => Atom::Class {
                negated: false,
                items: vec![ClassItem::NonWord],
            },
            's' => Atom::Class {
                negated: false,
                items: vec![ClassItem::Space],
            },
            'S' => Atom::Class {
                negated: false,
                items: vec![ClassItem::NonSpace],
            },
            'b' => Atom::WordBoundary,
            'B' => Atom::NonWordBound,
            'n' => Atom::Literal('\n'),
            'r' => Atom::Literal('\r'),
            't' => Atom::Literal('\t'),
            other => Atom::Literal(other),
        };
        Ok(Expr::Atom(atom))
    }

    fn parse_class(&mut self) -> Result<Expr, String> {
        let negated = if self.peek() == Some('^') {
            self.pos += 1;
            true
        } else {
            false
        };
        let mut items = Vec::new();
        let mut first = true;
        while let Some(ch) = self.next() {
            if ch == ']' && !first {
                return Ok(Expr::Atom(Atom::Class { negated, items }));
            }
            first = false;
            if ch == '\\' {
                let Some(esc) = self.next() else {
                    return Err("Trailing '\\' in character class".to_string());
                };
                match esc {
                    'd' => items.push(ClassItem::Digit),
                    'D' => items.push(ClassItem::NonDigit),
                    'w' => items.push(ClassItem::Word),
                    'W' => items.push(ClassItem::NonWord),
                    's' => items.push(ClassItem::Space),
                    'S' => items.push(ClassItem::NonSpace),
                    'n' => items.push(ClassItem::Single('\n')),
                    'r' => items.push(ClassItem::Single('\r')),
                    't' => items.push(ClassItem::Single('\t')),
                    other => items.push(ClassItem::Single(other)),
                }
                continue;
            }
            if self.peek() == Some('-') && self.chars.get(self.pos + 1).is_some_and(|&c| c != ']')
            {
                self.pos += 1; // consume '-'
                let Some(end_ch) = self.next() else {
                    return Err("Unclosed character class '['".to_string());
                };
                let end_ch = if end_ch == '\\' {
                    self.next()
                        .ok_or_else(|| "Trailing '\\' in character class".to_string())?
                } else {
                    end_ch
                };
                if end_ch < ch {
                    return Err(format!("Invalid character range '{ch}-{end_ch}'"));
                }
                items.push(ClassItem::Range(ch, end_ch));
            } else {
                items.push(ClassItem::Single(ch));
            }
        }
        Err("Unclosed character class '['".to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_case_insensitive_and_sensitive() {
        let text = "fn Foo() {\n    let foo = FOO + 1;\n}";
        let res = find_matches(text, "foo", SearchOptions::default());
        assert!(res.error.is_none());
        assert_eq!(res.matches.len(), 3);
        assert_eq!(res.matches[0].start_line, 0);
        assert_eq!(res.matches[1].start_line, 1);
        assert_eq!(res.matches[2].start_line, 1);

        let res_cs = find_matches(
            text,
            "foo",
            SearchOptions {
                case_sensitive: true,
                ..Default::default()
            },
        );
        assert_eq!(res_cs.matches.len(), 1);
        assert_eq!(res_cs.matches[0].start_line, 1);
    }

    #[test]
    fn plain_whole_word() {
        let text = "let bar = bar_baz + foobar + bar;";
        let res = find_matches(
            text,
            "bar",
            SearchOptions {
                whole_word: true,
                ..Default::default()
            },
        );
        assert_eq!(res.matches.len(), 2);
        assert_eq!(res.matches[0].char_range, 4..7);
        assert_eq!(res.matches[1].char_range, 29..32);
    }

    #[test]
    fn unicode_char_ranges_and_line_bytes() {
        let text = "let π = 3;\nlet α_foo = foo;";
        let res = find_matches(text, "foo", SearchOptions::default());
        assert_eq!(res.matches.len(), 2);
        let line1 = "let α_foo = foo;";
        let line1_char_start = "let π = 3;\n".chars().count();
        let line1_char_end = line1_char_start + line1.chars().count();
        let byte_ranges = line_match_byte_ranges(
            &res.matches,
            Some(1),
            1,
            line1,
            line1_char_start..line1_char_end,
        );
        assert_eq!(byte_ranges.len(), 2);
        assert_eq!(&line1[byte_ranges[0].0.clone()], "foo");
        assert!(!byte_ranges[0].1);
        assert_eq!(&line1[byte_ranges[1].0.clone()], "foo");
        assert!(byte_ranges[1].1);
    }

    #[test]
    fn regex_search_patterns() {
        let text = "fn update_1(dt: f32) {}\nfn update_22(dt: f64) {}";
        let res = find_matches(
            text,
            r"update_\d+",
            SearchOptions {
                regex: true,
                ..Default::default()
            },
        );
        assert!(res.error.is_none());
        assert_eq!(res.matches.len(), 2);
        assert_eq!(res.matches[0].char_range, 3..11);
        assert_eq!(res.matches[1].char_range, 27..36);

        let res_alt = find_matches(
            text,
            r"f(32|64)",
            SearchOptions {
                regex: true,
                ..Default::default()
            },
        );
        assert_eq!(res_alt.matches.len(), 2);

        let res_anchor = find_matches(
            text,
            r"^fn\s+\w+",
            SearchOptions {
                regex: true,
                ..Default::default()
            },
        );
        assert_eq!(res_anchor.matches.len(), 2);
    }

    #[test]
    fn invalid_regex_reports_error() {
        let res = find_matches(
            "hello",
            "(unclosed",
            SearchOptions {
                regex: true,
                ..Default::default()
            },
        );
        assert!(res.matches.is_empty());
        assert!(res.error.is_some());
    }

    #[test]
    fn nearest_match_wraps_around() {
        let res = find_matches("a b a b a", "a", SearchOptions::default());
        assert_eq!(nearest_match_index(&res.matches, 0), Some(0));
        assert_eq!(nearest_match_index(&res.matches, 1), Some(1));
        assert_eq!(nearest_match_index(&res.matches, 4), Some(1));
        assert_eq!(nearest_match_index(&res.matches, 5), Some(2));
        assert_eq!(nearest_match_index(&res.matches, 9), Some(0));
    }

    #[test]
    fn replace_all_replaces_every_match() {
        let text = "foo bar foo baz FOO";
        let res = find_matches(text, "foo", SearchOptions::default());
        let replaced = replace_all_in_text(text, &res.matches, "qux");
        assert_eq!(replaced, "qux bar qux baz qux");
    }
}
