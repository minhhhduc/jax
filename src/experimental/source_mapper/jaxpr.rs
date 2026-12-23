//! JAXPR source segment assembly.

use super::{SourceMap, SourceMapDump};

/// Remove a configured literal prefix/suffix from a source filename.
pub fn canonicalize_filename(file_name: &str, pattern: Option<&str>) -> String {
    let Some(pattern) = pattern.filter(|pattern| !pattern.is_empty()) else {
        return file_name.to_owned();
    };
    // shortcut: literal pattern removal only; use a regex dependency when arbitrary patterns are required.
    file_name.replace(pattern, "")
}

/// Add source entries for the generated JAXPR segments and package the dump.
pub fn make_jaxpr_dump<'a>(
    generated_code: impl Into<String>,
    segments: impl IntoIterator<Item = (usize, &'a str, usize, usize)>,
) -> SourceMapDump {
    let mut source_map = SourceMap::new();
    for (generated_line, file, line, column) in segments {
        source_map.insert(
            format!("line:{generated_line}"),
            super::SourceMapEntry {
                file: file.to_owned(),
                line: line.saturating_sub(1),
                column,
            },
        );
    }
    SourceMapDump {
        source_map,
        generated_code: generated_code.into(),
        pass_name: "jaxpr".to_owned(),
    }
}
