//! MLIR location-table parsing used by source-map generation.

use std::collections::BTreeMap;

use super::{SourceMap, SourceMapEntry, SourceMapperError};

#[derive(Clone, Debug)]
enum LocationNode {
    Direct(SourceMapEntry),
    Redirect(usize),
    Callsite { callee: usize, caller: usize },
}

fn integer_after(line: &str, key: &str) -> Option<usize> {
    let start = line.find(key)? + key.len();
    let digits = line[start..]
        .chars()
        .take_while(char::is_ascii_digit)
        .collect::<String>();
    (!digits.is_empty()).then(|| digits.parse().ok()).flatten()
}

fn quoted_after(line: &str, marker: &str) -> Option<String> {
    let start = line.find(marker)? + marker.len();
    let end = line[start..].find('"')?;
    Some(line[start..start + end].to_owned())
}

fn location_id(line: &str) -> Option<usize> {
    let rest = line.strip_prefix("#loc")?;
    rest.chars()
        .take_while(char::is_ascii_digit)
        .collect::<String>()
        .parse()
        .ok()
}

fn resolve(
    id: usize,
    locations: &BTreeMap<usize, LocationNode>,
    visited: &mut Vec<usize>,
) -> Option<SourceMapEntry> {
    if visited.contains(&id) {
        return None;
    }
    visited.push(id);
    let result = match locations.get(&id)? {
        LocationNode::Direct(entry) => Some(entry.clone()),
        LocationNode::Redirect(target) => resolve(*target, locations, visited),
        LocationNode::Callsite { callee, caller } => {
            resolve(*callee, locations, visited).or_else(|| resolve(*caller, locations, visited))
        }
    };
    visited.pop();
    result
}

/// Parse MLIR `#loc` definitions and map each annotated output line to a source entry.
pub fn create_mlir_sourcemap(mlir_dump: &str) -> Result<SourceMap, SourceMapperError> {
    let lines = mlir_dump.lines().collect::<Vec<_>>();
    let mut locations = BTreeMap::new();
    for line in &lines {
        let Some(id) = location_id(line) else {
            continue;
        };
        if let Some(file) = quoted_after(line, "loc(\"") {
            let after_file = line
                .split_once(&format!("loc(\"{file}\":"))
                .map(|(_, rest)| rest)
                .unwrap_or_default();
            let line_number = after_file
                .split(':')
                .next()
                .and_then(|value| value.parse::<usize>().ok())
                .ok_or_else(|| {
                    SourceMapperError::Callback(format!("invalid MLIR location: {line}"))
                })?;
            let column = after_file
                .split(':')
                .nth(1)
                .and_then(|value| {
                    value
                        .chars()
                        .take_while(char::is_ascii_digit)
                        .collect::<String>()
                        .parse()
                        .ok()
                })
                .unwrap_or(0);
            locations.insert(
                id,
                LocationNode::Direct(SourceMapEntry {
                    file,
                    line: line_number.saturating_sub(1),
                    column,
                }),
            );
        } else if line.contains("loc(unknown)") {
            continue;
        } else if line.contains("loc(callsite(") {
            let callee = integer_after(line, "loc(callsite(#loc").ok_or_else(|| {
                SourceMapperError::Callback(format!("invalid MLIR callsite: {line}"))
            })?;
            let caller = integer_after(line, " at #loc").ok_or_else(|| {
                SourceMapperError::Callback(format!("invalid MLIR callsite: {line}"))
            })?;
            locations.insert(id, LocationNode::Callsite { callee, caller });
        } else if let Some(target) = integer_after(line, "(#loc") {
            locations.insert(id, LocationNode::Redirect(target));
        }
    }

    let mut output = SourceMap::new();
    for (line_index, line) in lines.iter().enumerate() {
        let Some(start) = line.find("loc(#loc") else {
            continue;
        };
        let id_start = start + "loc(#loc".len();
        let id = line[id_start..]
            .chars()
            .take_while(char::is_ascii_digit)
            .collect::<String>()
            .parse::<usize>()
            .map_err(|_| SourceMapperError::Callback(format!("invalid MLIR location: {line}")))?;
        if let Some(entry) = resolve(id, &locations, &mut Vec::new()) {
            output.insert(format!("line:{line_index}"), entry);
        }
    }
    Ok(output)
}

pub fn parse_mlir_locations(
    mlir_dump: &str,
) -> Result<BTreeMap<usize, SourceMapEntry>, SourceMapperError> {
    let map = create_mlir_sourcemap(mlir_dump)?;
    Ok(map
        .entries()
        .filter_map(|(key, value)| {
            key.strip_prefix("line:")?
                .parse()
                .ok()
                .map(|line| (line, value.clone()))
        })
        .collect())
}
