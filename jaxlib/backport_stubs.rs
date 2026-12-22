//! Rust equivalent of the generated-stub backport utility.

use std::io;
use std::path::{Path, PathBuf};

fn is_word_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

fn replace_capsule_type(content: &str) -> (String, usize) {
    const NEEDLE: &str = "types.CapsuleType";
    let bytes = content.as_bytes();
    let mut output = String::with_capacity(content.len());
    let mut cursor = 0;
    let mut replacements = 0;
    while let Some(relative) = content[cursor..].find(NEEDLE) {
        let start = cursor + relative;
        let end = start + NEEDLE.len();
        let left_ok = start == 0 || !is_word_byte(bytes[start - 1]);
        let right_ok = end == bytes.len() || !is_word_byte(bytes[end]);
        if left_ok && right_ok {
            output.push_str(&content[cursor..start]);
            output.push_str("CapsuleType");
            cursor = end;
            replacements += 1;
        } else {
            output.push_str(&content[cursor..start + NEEDLE.len()]);
            cursor = end;
        }
    }
    output.push_str(&content[cursor..]);
    (output, replacements)
}

fn has_capsule_import(content: &str) -> bool {
    content.lines().any(|line| {
        line.starts_with("from typing_extensions import") && line.contains("CapsuleType")
    })
}

fn transform_import_types(content: &str, remove: bool) -> String {
    let mut output = String::with_capacity(content.len());
    for line in content.split_inclusive('\n') {
        if line == "import types\n" {
            if !remove {
                output.push_str("from typing_extensions import CapsuleType\n");
                output.push_str(line);
            }
        } else {
            output.push_str(line);
        }
    }
    output
}

pub fn backport(content: &str) -> String {
    let (mut content, replacements) = replace_capsule_type(content);
    if replacements != 0 && !has_capsule_import(&content) {
        content = transform_import_types(&content, false);
    }
    if !content.contains("types.") {
        content = transform_import_types(&content, true);
    }
    content
}

pub fn backport_file(path: impl AsRef<Path>) -> io::Result<()> {
    let path = path.as_ref();
    let content = std::fs::read_to_string(path)?;
    std::fs::write(path, backport(&content))
}

pub fn backport_files(paths: &[PathBuf]) -> io::Result<()> {
    for path in paths {
        backport_file(path)?;
    }
    Ok(())
}
