//! Command-line tokenizer, typed argument reader, and fuzzy command suggestion.

use std::str::FromStr;

/// Splits a raw input line into one or more command strings separated by unquoted `;`.
#[must_use]
pub fn split_command_lines(input: &str) -> Vec<String> {
    let mut commands = Vec::new();
    let mut current = String::new();
    let mut in_quotes = false;
    let mut escaped = false;

    for ch in input.chars() {
        if escaped {
            current.push(ch);
            escaped = false;
            continue;
        }
        if ch == '\\' && in_quotes {
            current.push(ch);
            escaped = true;
            continue;
        }
        if ch == '"' {
            in_quotes = !in_quotes;
            current.push(ch);
            continue;
        }
        if ch == ';' && !in_quotes {
            let trimmed = current.trim();
            if !trimmed.is_empty() {
                commands.push(trimmed.to_string());
            }
            current.clear();
            continue;
        }
        current.push(ch);
    }

    let trimmed = current.trim();
    if !trimmed.is_empty() {
        commands.push(trimmed.to_string());
    }
    commands
}

/// Tokenizes a single command string into whitespace-delimited arguments,
/// honoring `"quoted strings"` and `\"` / `\\` escapes inside quotes.
pub fn tokenize_command(input: &str) -> Result<Vec<String>, String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut in_token = false;
    let mut in_quotes = false;
    let mut escaped = false;

    for ch in input.chars() {
        if escaped {
            match ch {
                'n' => current.push('\n'),
                't' => current.push('\t'),
                other => current.push(other),
            }
            escaped = false;
            continue;
        }

        if in_quotes {
            match ch {
                '\\' => escaped = true,
                '"' => in_quotes = false,
                other => current.push(other),
            }
            continue;
        }

        match ch {
            '"' => {
                in_quotes = true;
                in_token = true;
            }
            c if c.is_whitespace() => {
                if in_token {
                    tokens.push(std::mem::take(&mut current));
                    in_token = false;
                }
            }
            other => {
                current.push(other);
                in_token = true;
            }
        }
    }

    if in_quotes {
        return Err("unterminated double-quoted string".to_string());
    }
    if in_token {
        tokens.push(current);
    }
    Ok(tokens)
}

/// Parsed arguments passed to a console command handler.
#[derive(Debug, Clone)]
pub struct CommandArgs {
    command: String,
    args: Vec<String>,
}

impl CommandArgs {
    #[must_use]
    pub fn new(command: String, args: Vec<String>) -> Self {
        Self { command, args }
    }

    #[inline]
    #[must_use]
    pub fn command(&self) -> &str {
        &self.command
    }

    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.args.len()
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.args.is_empty()
    }

    #[inline]
    #[must_use]
    pub fn all(&self) -> &[String] {
        &self.args
    }

    #[inline]
    #[must_use]
    pub fn str(&self, index: usize) -> Option<&str> {
        self.args.get(index).map(String::as_str)
    }

    /// Parses argument `index` as `T`, returning a user-friendly error message on failure.
    pub fn get<T: FromStr>(&self, index: usize) -> Result<T, String> {
        let Some(raw) = self.args.get(index) else {
            return Err(format!("missing argument #{}", index + 1));
        };
        raw.parse::<T>()
            .map_err(|_| format!("invalid value '{raw}' for argument #{}", index + 1))
    }

    /// Joins arguments starting at `index` with single spaces.
    #[must_use]
    pub fn rest(&self, index: usize) -> String {
        if index >= self.args.len() {
            String::new()
        } else {
            self.args[index..].join(" ")
        }
    }
}

/// Computes Levenshtein edit distance for "did you mean ...?" command suggestions.
#[must_use]
pub fn levenshtein(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    if a.is_empty() {
        return b.len();
    }
    if b.is_empty() {
        return a.len();
    }
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut curr = vec![0usize; b.len() + 1];
    for (i, &ca) in a.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in b.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[b.len()]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_semicolon_separated_commands_respecting_quotes() {
        let lines = split_command_lines(r#"echo "a; b"; set time.scale 0.5; ; help"#);
        assert_eq!(
            lines,
            vec![
                r#"echo "a; b""#.to_string(),
                "set time.scale 0.5".to_string(),
                "help".to_string(),
            ]
        );
    }

    #[test]
    fn tokenizes_quotes_and_escapes() {
        let tokens = tokenize_command(r#"echo "hello \"world\"" 42"#).unwrap();
        assert_eq!(tokens, vec!["echo", "hello \"world\"", "42"]);
        assert!(tokenize_command(r#"echo "unterminated"#).is_err());
    }

    #[test]
    fn levenshtein_finds_close_typos() {
        assert_eq!(levenshtein("hlep", "help"), 2);
        assert_eq!(levenshtein("clera", "clear"), 2);
        assert_eq!(levenshtein("stats", "stats"), 0);
    }
}
