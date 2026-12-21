use replicant_io::VfsPath;

use crate::error::GltfError;

/// Result of resolving a glTF buffer or image URI against the owning `.gltf` file's [`VfsPath`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResolvedUri {
    /// External file located within the same [`replicant_io::StorageDomain`].
    Vfs(VfsPath),
    /// Inline `data:` URI payload already decoded into raw bytes.
    Data {
        mime_type: Option<String>,
        bytes: Vec<u8>,
    },
}

/// Resolves a glTF URI (either a `data:` URI or a relative path such as `../shared/albedo.png`
/// or `textures/helmet%20base.png`) against `base_file`'s parent directory.
pub fn resolve_gltf_uri(base_file: &VfsPath, raw_uri: &str) -> Result<ResolvedUri, GltfError> {
    if let Some(rest) = raw_uri.strip_prefix("data:") {
        return parse_data_uri(rest);
    }

    if raw_uri.contains("://") {
        return Err(GltfError::Uri(format!(
            "external URI schemes are not supported in VFS glTF loading: '{raw_uri}'"
        )));
    }
    if raw_uri.starts_with('/') {
        return Err(GltfError::Uri(format!(
            "absolute URI paths are not allowed: '{raw_uri}'"
        )));
    }

    let decoded = percent_decode_utf8(raw_uri)?;
    let normalized = decoded.replace('\\', "/");

    let parent_path = base_file.parent();
    let mut segments: Vec<&str> = match &parent_path {
        Some(parent) => parent.segments().collect(),
        None => Vec::new(),
    };

    for seg in normalized.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                if segments.pop().is_none() {
                    return Err(GltfError::Uri(format!(
                        "relative URI '{raw_uri}' escapes VFS root from '{base_file}'"
                    )));
                }
            }
            other => segments.push(other),
        }
    }

    if segments.is_empty() {
        return Err(GltfError::Uri(format!(
            "relative URI '{raw_uri}' resolved to empty path"
        )));
    }

    let joined = segments.join("/");
    let path = VfsPath::new(&joined)
        .map_err(|err| GltfError::Uri(format!("invalid resolved VFS path '{joined}': {err}")))?;
    Ok(ResolvedUri::Vfs(path))
}

fn parse_data_uri(rest: &str) -> Result<ResolvedUri, GltfError> {
    let Some((meta, payload)) = rest.split_once(',') else {
        return Err(GltfError::Uri(
            "malformed data: URI (missing ',' separator)".to_string(),
        ));
    };

    let mut is_base64 = false;
    let mut mime_type: Option<String> = None;

    for (idx, part) in meta.split(';').enumerate() {
        let trimmed = part.trim();
        if idx == 0 && !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case("base64") {
            mime_type = Some(trimmed.to_string());
        } else if trimmed.eq_ignore_ascii_case("base64") {
            is_base64 = true;
        }
    }

    let bytes = if is_base64 {
        decode_base64(payload)?
    } else {
        percent_decode_bytes(payload)?
    };

    Ok(ResolvedUri::Data { mime_type, bytes })
}

fn percent_decode_utf8(input: &str) -> Result<String, GltfError> {
    let bytes = percent_decode_bytes(input)?;
    String::from_utf8(bytes)
        .map_err(|err| GltfError::Uri(format!("percent-decoded URI is not valid UTF-8: {err}")))
}

fn percent_decode_bytes(input: &str) -> Result<Vec<u8>, GltfError> {
    let raw = input.as_bytes();
    let mut out = Vec::with_capacity(raw.len());
    let mut i = 0;
    while i < raw.len() {
        if raw[i] == b'%' {
            if i + 2 >= raw.len() {
                return Err(GltfError::Uri(format!(
                    "truncated percent-escape in URI '{input}'"
                )));
            }
            let hi = hex_nibble(raw[i + 1]).ok_or_else(|| {
                GltfError::Uri(format!("invalid hex digit in percent-escape in '{input}'"))
            })?;
            let lo = hex_nibble(raw[i + 2]).ok_or_else(|| {
                GltfError::Uri(format!("invalid hex digit in percent-escape in '{input}'"))
            })?;
            out.push((hi << 4) | lo);
            i += 3;
        } else {
            out.push(raw[i]);
            i += 1;
        }
    }
    Ok(out)
}

#[inline]
fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Decodes standard RFC 4648 base64 (ignoring ASCII whitespace).
pub fn decode_base64(input: &str) -> Result<Vec<u8>, GltfError> {
    let mut cleaned = Vec::with_capacity(input.len());
    for &b in input.as_bytes() {
        if !b.is_ascii_whitespace() {
            cleaned.push(b);
        }
    }

    if !cleaned.len().is_multiple_of(4) {
        return Err(GltfError::Base64(format!(
            "base64 payload length ({}) is not a multiple of 4",
            cleaned.len()
        )));
    }

    let mut out = Vec::with_capacity((cleaned.len() / 4) * 3);
    for chunk in cleaned.chunks_exact(4) {
        let a = b64_val(chunk[0])?;
        let b = b64_val(chunk[1])?;
        let c_pad = chunk[2] == b'=';
        let d_pad = chunk[3] == b'=';

        if c_pad && !d_pad {
            return Err(GltfError::Base64("invalid base64 padding".to_string()));
        }

        out.push((a << 2) | (b >> 4));

        if !c_pad {
            let c = b64_val(chunk[2])?;
            out.push((b << 4) | (c >> 2));
            if !d_pad {
                let d = b64_val(chunk[3])?;
                out.push((c << 6) | d);
            }
        }
    }

    Ok(out)
}

#[inline]
fn b64_val(b: u8) -> Result<u8, GltfError> {
    match b {
        b'A'..=b'Z' => Ok(b - b'A'),
        b'a'..=b'z' => Ok(b - b'a' + 26),
        b'0'..=b'9' => Ok(b - b'0' + 52),
        b'+' => Ok(62),
        b'/' => Ok(63),
        _ => Err(GltfError::Base64(format!(
            "invalid base64 character 0x{b:02x}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_relative_and_percent_encoded_vfs_uris() {
        let base = VfsPath::new("models/helmet/damaged_helmet.gltf").unwrap();

        assert_eq!(
            resolve_gltf_uri(&base, "helmet.bin").unwrap(),
            ResolvedUri::Vfs(VfsPath::new("models/helmet/helmet.bin").unwrap())
        );
        assert_eq!(
            resolve_gltf_uri(&base, "./textures/albedo%20map.png").unwrap(),
            ResolvedUri::Vfs(VfsPath::new("models/helmet/textures/albedo map.png").unwrap())
        );
        assert_eq!(
            resolve_gltf_uri(&base, "../shared/normal.png").unwrap(),
            ResolvedUri::Vfs(VfsPath::new("models/shared/normal.png").unwrap())
        );

        // Escaping above VFS root and external schemes must fail.
        assert!(resolve_gltf_uri(&base, "../../../secret.bin").is_err());
        assert!(resolve_gltf_uri(&base, "https://example.com/tex.png").is_err());
        assert!(resolve_gltf_uri(&base, "/abs/path.bin").is_err());
    }

    #[test]
    fn decodes_base64_and_data_uris() {
        let base = VfsPath::new("models/cube.gltf").unwrap();
        let resolved =
            resolve_gltf_uri(&base, "data:application/octet-stream;base64,SGVsbG8h").unwrap();
        assert_eq!(
            resolved,
            ResolvedUri::Data {
                mime_type: Some("application/octet-stream".to_string()),
                bytes: b"Hello!".to_vec(),
            }
        );

        assert_eq!(decode_base64("TQ==").unwrap(), b"M");
        assert_eq!(decode_base64("TWE=").unwrap(), b"Ma");
        assert_eq!(decode_base64("TWFu").unwrap(), b"Man");
        assert!(decode_base64("abc").is_err());
    }
}
