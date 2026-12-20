//! Source translation of `jax/_src/pallas/mosaic/error_handling.py`.

use std::fmt;

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

pub const MODULE_NAME: &str = "error_handling";

pub const MLIR_ERR_PREFIX: &str =
    "Pallas encountered an internal verification error. \
     Please file a bug at https://github.com/jax-ml/jax/issues/new/choose. \
     Error details: ";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawFrame {
    pub func_name: String,
    pub filename: String,
    pub lineno: usize,
    pub colno: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MosaicError {
    pub message: String,
}

impl fmt::Display for MosaicError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for MosaicError {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerificationError {
    pub message: String,
}

impl VerificationError {
    pub fn new(message: &str) -> Self {
        Self {
            message: format!("{MLIR_ERR_PREFIX}{message}"),
        }
    }
}

impl fmt::Display for VerificationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for VerificationError {}

fn find_location_span(s: &str) -> Option<(usize, usize)> {
    let start = s.find("loc(\"")?;
    let rest = &s[start..];
    let mut depth = 0_usize;
    for (idx, ch) in rest.char_indices() {
        if ch == '(' {
            depth += 1;
        } else if ch == ')' {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return Some((start, start + idx + 1));
            }
        }
    }
    None
}

/// Removes the line containing the first `loc("..."...)` string from `err_msg`.
pub fn redact_locations(err_msg: &str) -> String {
    let Some((start, end)) = find_location_span(err_msg) else {
        return err_msg.to_owned();
    };
    let line_start = err_msg[..start]
        .rfind('\n')
        .map_or(start, |rel| rel + 1);
    let line_end = err_msg[start..].find('\n').map_or(end, |rel| start + rel);
    let after = if line_end < err_msg.len() {
        &err_msg[line_end + 1..]
    } else {
        ""
    };
    format!("{}{}", &err_msg[..line_start], after)
}

/// Parses `loc("name"(callsite("fn"("file":line:col))))` into `(name, frames)`.
pub fn parse_location_string(location_string: &str) -> Result<(String, Vec<RawFrame>), CoreIrError> {
    let Some((start, end)) = find_location_span(location_string) else {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!("Could not find location in string {location_string}"),
        )));
    };
    if find_location_span(&location_string[end..]).is_some() {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!("More than one location found in string: {location_string}"),
        )));
    }
    let inner = &location_string[start + 4..end - 1];
    let name_end = inner[1..].find('"').ok_or_else(|| {
        CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!("Could not find location in string {location_string}"),
        ))
    })? + 1;
    let loc_name = inner[1..name_end].to_owned();
    let frame_str = &inner[name_end + 1..];

    let mut frames = Vec::new();
    let mut cursor = frame_str;
    while let Some(fn_start) = cursor.find('"') {
        let after_fn_open = &cursor[fn_start + 1..];
        let Some(fn_close) = after_fn_open.find('"') else {
            break;
        };
        let func_name = after_fn_open[..fn_close].to_owned();
        let after_fn = &after_fn_open[fn_close + 1..];
        if !after_fn.starts_with("(\"") {
            cursor = after_fn;
            continue;
        }
        let after_file_open = &after_fn[2..];
        let Some(file_close) = after_file_open.find('"') else {
            break;
        };
        let filename = after_file_open[..file_close].to_owned();
        let after_file = &after_file_open[file_close + 1..];
        if let Some(rest) = after_file.strip_prefix(':') {
            let line_end = rest.find(':').unwrap_or(rest.len());
            let lineno = rest[..line_end].parse::<usize>().unwrap_or(0);
            let col_rest = rest.get(line_end + 1..).unwrap_or("");
            let col_end = col_rest
                .find(|c: char| !c.is_ascii_digit())
                .unwrap_or(col_rest.len());
            let colno = col_rest[..col_end].parse::<usize>().unwrap_or(0);
            frames.push(RawFrame {
                func_name,
                filename,
                lineno,
                colno,
            });
            cursor = &col_rest[col_end..];
        } else {
            cursor = after_file;
        }
    }
    Ok((loc_name, frames))
}

// ---------------------------------------------------------------------------
// Runtime-error reformatting
// ---------------------------------------------------------------------------

/// Source `_handle_xla_runtime_error` (portable string form).
///
/// Returns `None` when the message is not a Mosaic error or carries no
/// location string, matching the source's skip path. The Python traceback
/// attachment needs the runtime traceback objects, which are not translated.
pub fn mosaic_error_from_runtime_error(
    message: &str,
) -> Result<Option<MosaicError>, CoreIrError> {
    if !message.contains("Mosaic") {
        return Ok(None);
    }
    let parsed = parse_location_string(message);
    let Ok(_) = parsed else {
        return Ok(None);
    };
    Ok(Some(MosaicError {
        message: redact_locations(message),
    }))
}

/// Source `_get_diagnostic_message`: append notes with a single-space indent.
pub fn verification_message(message: &str, notes: &[String]) -> String {
    let mut current = message.to_owned();
    for note in notes {
        current.push_str("\n ");
        current.push_str(&verification_message(note, &[]));
    }
    current
}

/// Source `mlir_error_to_verification_error` for the diagnostic message and
/// notes (location-based traceback attachment needs MLIR bindings).
pub fn mlir_error_to_verification_error(
    message: &str,
    notes: &[String],
) -> VerificationError {
    VerificationError::new(&verification_message(message, notes))
}

/// Source `compiler.register_xla_runtime_error_handler` installation.
///
/// Provider boundary: the compiler error-handler registry is not translated.
pub fn register_runtime_error_handler() -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::NotImplementedError,
        "compiler.register_xla_runtime_error_handler is not translated",
    ))
}
