//! Fuzzy string matching and highlight span computation for Quick Open,
//! Command Palette, and Go to Symbol.

use std::ops::Range;

/// Result of a successful fuzzy match against a candidate string.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FuzzyMatch {
    /// Higher is better.
    pub score: i32,
    /// Sorted, strictly increasing char indices into the candidate string.
    pub indices: Vec<usize>,
}

const BONUS_EXACT_CASE: i32 = 4;
const BONUS_START_OF_STRING: i32 = 24;
const BONUS_AFTER_PATH_SEP: i32 = 22;
const BONUS_AFTER_WORD_SEP: i32 = 18;
const BONUS_CAMEL_CASE: i32 = 16;
const BONUS_CONSECUTIVE: i32 = 14;
const PENALTY_GAP_CHAR: i32 = 2;
const MAX_GAP_PENALTY: i32 = 16;
const BONUS_FILENAME_MATCH: i32 = 30;
const NEG_INF: i32 = i32::MIN / 4;

/// Matches `query` against `candidate` using case-insensitive subsequence matching
/// with word-boundary, camelCase, path-separator, and consecutive-run scoring.
///
/// Returns `None` if `query` is not a subsequence of `candidate`.
#[must_use]
pub fn fuzzy_match(query: &str, candidate: &str) -> Option<FuzzyMatch> {
    let q_chars: Vec<char> = query.chars().collect();
    if q_chars.is_empty() {
        return Some(FuzzyMatch {
            score: 0,
            indices: Vec::new(),
        });
    }

    let c_chars: Vec<char> = candidate.chars().collect();
    let q_len = q_chars.len();
    let c_len = c_chars.len();
    if q_len > c_len {
        return None;
    }

    let q_lower: Vec<char> = q_chars.iter().map(|c| c.to_ascii_lowercase()).collect();
    let c_lower: Vec<char> = c_chars.iter().map(|c| c.to_ascii_lowercase()).collect();

    // Fast O(C) subsequence pre-check to reject non-matches without allocating DP tables.
    {
        let mut qi = 0;
        for &cc in &c_lower {
            if cc == q_lower[qi] {
                qi += 1;
                if qi == q_len {
                    break;
                }
            }
        }
        if qi < q_len {
            return None;
        }
    }

    // Precompute positional bonuses for each character in `candidate`.
    let mut pos_bonus = vec![0i32; c_len];
    for i in 0..c_len {
        if i == 0 {
            pos_bonus[i] = BONUS_START_OF_STRING;
        } else {
            let prev = c_chars[i - 1];
            let curr = c_chars[i];
            pos_bonus[i] = if matches!(prev, '/' | '\\') {
                BONUS_AFTER_PATH_SEP
            } else if matches!(prev, '_' | '-' | ' ' | ':' | '.') {
                BONUS_AFTER_WORD_SEP
            } else if prev.is_lowercase() && curr.is_uppercase() {
                BONUS_CAMEL_CASE
            } else {
                0
            };
        }
    }

    // For very long inputs, fall back to greedy boundary-biased matching to avoid large DP tables.
    if q_len * c_len > 16_384 {
        return greedy_fuzzy_match(&q_chars, &q_lower, &c_chars, &c_lower, &pos_bonus);
    }

    // DP tables:
    // `dp[qi * c_len + ci]` = best score matching `q[0..=qi]` ending at `c[ci]`.
    // `parent[qi * c_len + ci]` = previous `ci` for `qi - 1`.
    let mut dp = vec![NEG_INF; q_len * c_len];
    let mut parent = vec![usize::MAX; q_len * c_len];

    // Row 0: match q[0] at any matching position ci.
    for ci in 0..c_len {
        if c_lower[ci] == q_lower[0] {
            let case_bonus = if c_chars[ci] == q_chars[0] {
                BONUS_EXACT_CASE
            } else {
                0
            };
            // Prefer earlier matches slightly when bonuses are tied.
            let lead_penalty = (ci as i32).min(12);
            dp[ci] = pos_bonus[ci] + case_bonus - lead_penalty;
        }
    }

    // Subsequent rows: match q[qi] at ci after some prev_ci < ci.
    for qi in 1..q_len {
        let row_offset = qi * c_len;
        let prev_row_offset = (qi - 1) * c_len;

        // Track best non-consecutive predecessor score so far:
        // `best_gap_score` = max_{p < ci - 1} (dp[qi-1, p] - gap_penalty(ci - p - 1))
        // Because gap penalty is capped, we scan a small window + track best capped prefix.
        let mut best_capped_score = NEG_INF;
        let mut best_capped_idx = usize::MAX;
        let cap_dist = (MAX_GAP_PENALTY / PENALTY_GAP_CHAR) as usize;

        for ci in qi..c_len {
            // Promote elements that have fallen beyond `cap_dist` into `best_capped_score`.
            if ci > cap_dist + 1 {
                let aged = ci - cap_dist - 1;
                let s = dp[prev_row_offset + aged];
                if s > best_capped_score {
                    best_capped_score = s;
                    best_capped_idx = aged;
                }
            }

            if c_lower[ci] != q_lower[qi] {
                continue;
            }

            let case_bonus = if c_chars[ci] == q_chars[qi] {
                BONUS_EXACT_CASE
            } else {
                0
            };
            let base = pos_bonus[ci] + case_bonus;

            let mut best_prev_score = NEG_INF;
            let mut best_prev_idx = usize::MAX;

            // 1. Consecutive match (prev = ci - 1).
            let prev_consec = dp[prev_row_offset + ci - 1];
            if prev_consec > NEG_INF {
                let s = prev_consec + BONUS_CONSECUTIVE;
                if s > best_prev_score {
                    best_prev_score = s;
                    best_prev_idx = ci - 1;
                }
            }

            // 2. Short gaps within `cap_dist`.
            let window_start = ci.saturating_sub(cap_dist + 1).max(qi - 1);
            if ci >= 2 {
                for p in window_start..=(ci - 2) {
                    let prev_s = dp[prev_row_offset + p];
                    if prev_s <= NEG_INF {
                        continue;
                    }
                    let gap = (ci - p - 1) as i32;
                    let s = prev_s - (gap * PENALTY_GAP_CHAR).min(MAX_GAP_PENALTY);
                    if s > best_prev_score {
                        best_prev_score = s;
                        best_prev_idx = p;
                    }
                }
            }

            // 3. Longer gaps with capped penalty.
            if best_capped_score > NEG_INF {
                let s = best_capped_score - MAX_GAP_PENALTY;
                if s > best_prev_score {
                    best_prev_score = s;
                    best_prev_idx = best_capped_idx;
                }
            }

            if best_prev_score > NEG_INF {
                dp[row_offset + ci] = best_prev_score + base;
                parent[row_offset + ci] = best_prev_idx;
            }
        }
    }

    // Pick best ending position in the last row.
    let last_row = (q_len - 1) * c_len;
    let mut best_end_score = NEG_INF;
    let mut best_end_ci = usize::MAX;
    for ci in (q_len - 1)..c_len {
        let s = dp[last_row + ci];
        if s > best_end_score {
            best_end_score = s;
            best_end_ci = ci;
        }
    }
    if best_end_ci == usize::MAX {
        return None;
    }

    // Backtrack matched char indices.
    let mut indices = vec![0usize; q_len];
    let mut cur_ci = best_end_ci;
    for qi in (0..q_len).rev() {
        indices[qi] = cur_ci;
        if qi > 0 {
            cur_ci = parent[qi * c_len + cur_ci];
        }
    }

    // Slight tie-breaker favoring shorter candidates.
    let length_penalty = (c_len.saturating_sub(q_len) / 4) as i32;
    Some(FuzzyMatch {
        score: best_end_score - length_penalty,
        indices,
    })
}

/// Fuzzy-matches a workspace-relative path (`rel_path`), giving an extra boost when
/// the query matches the filename portion directly (when the query contains no path separator).
#[must_use]
pub fn fuzzy_match_path(query: &str, rel_path: &str) -> Option<FuzzyMatch> {
    if query.is_empty() {
        return Some(FuzzyMatch {
            score: 0,
            indices: Vec::new(),
        });
    }

    let query_has_sep = query.contains('/') || query.contains('\\');
    let full_match = fuzzy_match(query, rel_path)?;

    if query_has_sep {
        return Some(full_match);
    }

    // Find filename start in char indices.
    let filename_byte_start = rel_path
        .rfind(['/', '\\'])
        .map(|idx| idx + 1)
        .unwrap_or(0);
    let filename = &rel_path[filename_byte_start..];
    if let Some(mut name_match) = fuzzy_match(query, filename) {
        let char_offset = rel_path[..filename_byte_start].chars().count();
        for idx in &mut name_match.indices {
            *idx += char_offset;
        }
        name_match.score += BONUS_FILENAME_MATCH;
        if name_match.score >= full_match.score {
            return Some(name_match);
        }
    }

    Some(full_match)
}

/// Converts sorted char indices into merged contiguous UTF-8 byte ranges suitable for
/// `gpui::StyledText::with_highlights`.
#[must_use]
pub fn char_indices_to_byte_ranges(text: &str, char_indices: &[usize]) -> Vec<Range<usize>> {
    if char_indices.is_empty() || text.is_empty() {
        return Vec::new();
    }

    let mut ranges: Vec<Range<usize>> = Vec::new();
    let mut target_pos = 0usize;

    for (char_idx, (byte_start, ch)) in text.char_indices().enumerate() {
        while target_pos < char_indices.len() && char_indices[target_pos] < char_idx {
            target_pos += 1;
        }
        if target_pos >= char_indices.len() {
            break;
        }
        if char_indices[target_pos] == char_idx {
            let byte_end = byte_start + ch.len_utf8();
            if let Some(last) = ranges.last_mut()
                && last.end == byte_start
            {
                last.end = byte_end;
            } else {
                ranges.push(byte_start..byte_end);
            }
            target_pos += 1;
        }
    }

    ranges
}

fn greedy_fuzzy_match(
    q_chars: &[char],
    q_lower: &[char],
    c_chars: &[char],
    c_lower: &[char],
    pos_bonus: &[i32],
) -> Option<FuzzyMatch> {
    let mut indices = Vec::with_capacity(q_chars.len());
    let mut score = 0i32;
    let mut qi = 0usize;
    let mut prev_ci: Option<usize> = None;

    for ci in 0..c_lower.len() {
        if c_lower[ci] == q_lower[qi] {
            indices.push(ci);
            score += pos_bonus[ci];
            if c_chars[ci] == q_chars[qi] {
                score += BONUS_EXACT_CASE;
            }
            if let Some(prev) = prev_ci {
                if ci == prev + 1 {
                    score += BONUS_CONSECUTIVE;
                } else {
                    let gap = (ci - prev - 1) as i32;
                    score -= (gap * PENALTY_GAP_CHAR).min(MAX_GAP_PENALTY);
                }
            }
            prev_ci = Some(ci);
            qi += 1;
            if qi == q_lower.len() {
                break;
            }
        }
    }

    if qi == q_lower.len() {
        Some(FuzzyMatch { score, indices })
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_query_matches_with_zero_score() {
        let m = fuzzy_match("", "scripts/src/player.rs").expect("should match");
        assert_eq!(m.score, 0);
        assert!(m.indices.is_empty());
    }

    #[test]
    fn rejects_non_subsequence() {
        assert!(fuzzy_match("xyz", "scripts/src/player.rs").is_none());
        assert!(fuzzy_match("longquery", "short").is_none());
    }

    #[test]
    fn prefers_camel_case_boundaries() {
        let m = fuzzy_match("gse", "GoToSymbolEditor").expect("should match");
        // 'G' (0), 'S' (4), 'E' (10)
        assert_eq!(m.indices, vec![0, 4, 10]);
    }

    #[test]
    fn ranks_prefix_above_scattered_subsequence() {
        let prefix = fuzzy_match("play", "player_controller.rs").expect("should match");
        let scattered = fuzzy_match("play", "path_to_layout.rs").expect("should match");
        assert!(
            prefix.score > scattered.score,
            "expected prefix ({}) > scattered ({})",
            prefix.score,
            scattered.score
        );
    }

    #[test]
    fn path_match_prefers_filename_match_over_directory_match() {
        let file_hit = fuzzy_match_path("main", "scripts/src/main.rs").expect("should match");
        let dir_hit = fuzzy_match_path("main", "main_assets/sprite.png").expect("should match");
        assert!(
            file_hit.score > dir_hit.score,
            "expected filename match ({}) > dir match ({})",
            file_hit.score,
            dir_hit.score
        );
    }

    #[test]
    fn path_match_with_separator_matches_across_segments() {
        let m = fuzzy_match_path("src/pl", "scripts/src/player.rs").expect("should match");
        assert_eq!(m.indices.len(), 6);
    }

    #[test]
    fn converts_char_indices_to_merged_utf8_byte_ranges() {
        let text = "café_fn";
        // 'c' (0..1), 'a' (1..2), 'é' (3..5), 'f' (6..7)
        let ranges = char_indices_to_byte_ranges(text, &[0, 1, 3, 5]);
        assert_eq!(ranges, vec![0..2, 3..5, 6..7]);
    }
}
