//! JSON-RPC 2.0 `Content-Length` stdio framing for Language Server Protocol messages.

use std::io::{BufRead, Write};

use serde_json::Value;

/// Writes a single JSON-RPC 2.0 message framed with `Content-Length: <n>\r\n\r\n`.
pub fn write_message(writer: &mut impl Write, payload: &Value) -> std::io::Result<()> {
    let body = serde_json::to_vec(payload)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    write!(writer, "Content-Length: {}\r\n\r\n", body.len())?;
    writer.write_all(&body)?;
    writer.flush()
}

/// Reads a single `Content-Length`-framed JSON-RPC 2.0 message from `reader`.
///
/// Returns `Ok(None)` on clean EOF before any header bytes are read.
pub fn read_message(reader: &mut impl BufRead) -> std::io::Result<Option<Value>> {
    let mut content_length: Option<usize> = None;
    let mut line = String::new();
    let mut saw_any_header = false;

    loop {
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            if !saw_any_header {
                return Ok(None);
            }
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "EOF while reading LSP headers",
            ));
        }
        saw_any_header = true;
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((key, val)) = trimmed.split_once(':')
            && key.trim().eq_ignore_ascii_case("Content-Length")
        {
            let parsed = val.trim().parse::<usize>().map_err(|e| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("invalid Content-Length header: {e}"),
                )
            })?;
            content_length = Some(parsed);
        }
    }

    let len = content_length.ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "missing Content-Length header in LSP message",
        )
    })?;

    let mut body = vec![0u8; len];
    reader.read_exact(&mut body)?;
    let value = serde_json::from_slice(&body)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    Ok(Some(value))
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use serde_json::json;

    use super::*;

    #[test]
    fn roundtrips_multiple_framed_json_rpc_messages() {
        let m1 = json!({"jsonrpc": "2.0", "id": 1, "method": "initialize"});
        let m2 = json!({"jsonrpc": "2.0", "method": "initialized", "params": {}});

        let mut buf = Vec::new();
        write_message(&mut buf, &m1).unwrap();
        write_message(&mut buf, &m2).unwrap();

        let mut cursor = Cursor::new(buf);
        assert_eq!(read_message(&mut cursor).unwrap(), Some(m1));
        assert_eq!(read_message(&mut cursor).unwrap(), Some(m2));
        assert_eq!(read_message(&mut cursor).unwrap(), None);
    }
}
