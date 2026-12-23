//! HLO debug metadata parsing for old and new dump formats.

use std::collections::BTreeMap;

use super::{SourceMap, SourceMapEntry, SourceMapperError};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HloPass {
    StableHlo,
    Original,
    Optimized,
}

impl HloPass {
    pub const fn name(self) -> &'static str {
        match self {
            Self::StableHlo => "hlo:stable-hlo",
            Self::Original => "hlo:original",
            Self::Optimized => "hlo:optimized",
        }
    }
}

fn quoted_value(line: &str, key: &str) -> Option<String> {
    let start = line.find(key)? + key.len();
    let end = line[start..].find('"')?;
    Some(line[start..start + end].to_owned())
}

fn numeric_value(line: &str, key: &str) -> Option<usize> {
    let start = line.find(key)? + key.len();
    line[start..]
        .chars()
        .take_while(char::is_ascii_digit)
        .collect::<String>()
        .parse()
        .ok()
}

fn first_column(line: &str) -> usize {
    line.len() - line.trim_start().len()
}

fn parse_hlo_old_format(lines: &[&str]) -> SourceMap {
    let mut output = SourceMap::new();
    for (index, line) in lines.iter().enumerate() {
        let Some(file) = quoted_value(line, "source_file=\"") else {
            continue;
        };
        let Some(source_line) = numeric_value(line, "source_line=") else {
            continue;
        };
        output.insert(
            format!("line:{index}"),
            SourceMapEntry {
                file,
                line: source_line.saturating_sub(1),
                column: first_column(line),
            },
        );
    }
    output
}

fn parse_hlo_new_format(lines: &[&str]) -> Result<SourceMap, SourceMapperError> {
    let mut section = "";
    let mut files: BTreeMap<usize, String> = BTreeMap::new();
    let mut file_locations = BTreeMap::new();
    let mut stack_frames = BTreeMap::new();
    for line in lines {
        let line = line.trim();
        if matches!(line, "FileNames" | "FileLocations" | "StackFrames") {
            section = line;
            continue;
        }
        let Some(id) = line
            .split_whitespace()
            .next()
            .and_then(|value| value.parse().ok())
        else {
            continue;
        };
        match section {
            "FileNames" => {
                if let Some(file) = quoted_value(line, "\"") {
                    files.insert(id, file);
                }
            }
            "FileLocations" => {
                if let (Some(file_id), Some(source_line), Some(column)) = (
                    numeric_value(line, "file_name_id="),
                    numeric_value(line, "line="),
                    numeric_value(line, "column="),
                ) {
                    file_locations.insert(id, (file_id, source_line, column));
                }
            }
            "StackFrames" => {
                if let Some(location_id) = numeric_value(line, "file_location_id=") {
                    stack_frames.insert(id, location_id);
                }
            }
            _ => {}
        }
    }

    let mut output = SourceMap::new();
    for (index, line) in lines.iter().enumerate() {
        let Some(frame_id) = numeric_value(line, "stack_frame_id=") else {
            continue;
        };
        let Some(location_id) = stack_frames.get(&frame_id) else {
            return Err(SourceMapperError::Callback(format!(
                "Could not find stack frame {frame_id}"
            )));
        };
        let Some((file_id, source_line, column)) = file_locations.get(location_id) else {
            return Err(SourceMapperError::Callback(format!(
                "Could not find file location {location_id}"
            )));
        };
        let Some(file) = files.get(file_id) else {
            return Err(SourceMapperError::Callback(format!(
                "Could not find file name {file_id}"
            )));
        };
        output.insert(
            format!("line:{index}"),
            SourceMapEntry {
                file: file.clone(),
                line: source_line.saturating_sub(1),
                column: *column,
            },
        );
    }
    Ok(output)
}

pub fn parse_hlo_dump(text: &str) -> Result<SourceMap, SourceMapperError> {
    let lines = text.lines().collect::<Vec<_>>();
    if text.contains("FileNames") {
        parse_hlo_new_format(&lines)
    } else {
        Ok(parse_hlo_old_format(&lines))
    }
}
