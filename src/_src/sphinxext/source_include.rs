//! Contracts from `jax/docs/sphinxext/source_include.py`.

use std::fmt;
use std::path::Path;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SourceIncludeError(pub String);

impl fmt::Display for SourceIncludeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl std::error::Error for SourceIncludeError {}

pub fn parse_lines_spec(spec: &str) -> Result<Vec<isize>, SourceIncludeError> {
    if spec.is_empty() {
        return Ok(Vec::new());
    }
    let mut result = Vec::new();
    for part in spec.split(',').map(str::trim) {
        if let Some((start, end)) = part.split_once('-') {
            let start = start.parse::<isize>().map_err(|_| SourceIncludeError(format!("invalid line: {part}")))?;
            let end = end.parse::<isize>().map_err(|_| SourceIncludeError(format!("invalid line: {part}")))?;
            if start <= end {
                result.extend(start..=end);
            }
        } else {
            result.push(part.parse::<isize>().map_err(|_| SourceIncludeError(format!("invalid line: {part}")))?);
        }
    }
    Ok(result)
}

fn select_indices(spec: &str, len: usize) -> Result<Vec<usize>, SourceIncludeError> {
    if spec.starts_with('[') && spec.ends_with(']') {
        return spec[1..spec.len() - 1]
            .split(',')
            .filter(|item| !item.trim().is_empty())
            .map(|item| {
                let index = item.trim().parse::<isize>().map_err(|_| SourceIncludeError(format!("invalid index: {item}")))?;
                normalize_index(index, len)
            })
            .collect();
    }
    if spec.contains(':') {
        let parts = spec.split(':').collect::<Vec<_>>();
        if parts.len() > 3 {
            return Err(SourceIncludeError(format!("invalid slice: {spec}")));
        }
        let parse = |part: Option<&&str>| -> Result<Option<isize>, SourceIncludeError> {
            part.filter(|part| !part.trim().is_empty())
                .map(|part| part.trim().parse::<isize>().map_err(|_| SourceIncludeError(format!("invalid slice: {spec}"))))
                .transpose()
        };
        let start = parse(parts.first())?;
        let stop = parse(parts.get(1))?;
        let step = parse(parts.get(2))?.unwrap_or(1);
        if step == 0 {
            return Err(SourceIncludeError("slice step cannot be zero".to_owned()));
        }
        let length = len as isize;
        let (start, stop) = if step > 0 {
            let start = start.unwrap_or(0).clamp(0, length);
            let stop = stop.unwrap_or(length).clamp(0, length);
            (start, stop)
        } else {
            let last = length - 1;
            let start = start.unwrap_or(last).clamp(-1, last);
            let stop = stop.unwrap_or(-1).clamp(-1, last);
            (start, stop)
        };
        let mut indices = Vec::new();
        let mut index = start;
        while (step > 0 && index < stop) || (step < 0 && index > stop) {
            if index >= 0 && (index as usize) < len {
                indices.push(index as usize);
            }
            index += step;
        }
        return Ok(indices);
    }
    Ok(vec![normalize_index(spec.parse::<isize>().map_err(|_| SourceIncludeError(format!("invalid index: {spec}")))?, len)?])
}

fn normalize_index(index: isize, len: usize) -> Result<usize, SourceIncludeError> {
    let index = if index < 0 { len as isize + index } else { index };
    if index < 0 || index as usize >= len {
        return Err(SourceIncludeError("source line index out of range".to_owned()));
    }
    Ok(index as usize)
}

pub fn get_tagged_block(filepath: impl AsRef<Path>, tag: &str, lines_spec: Option<&str>) -> String {
    let filepath = filepath.as_ref();
    let fallback = || format!("Error processing tagged_block for tag '{tag}' in '{}'.", filepath.display());
    let content_full = match std::fs::read_to_string(filepath) {
        Ok(content) => content,
        Err(_) => return fallback(),
    };
    let marker = format!("# tag: {tag}");
    let start = match content_full.find(&(marker.clone() + "\n")) {
        Some(start) => start + marker.len() + 1,
        None => return fallback(),
    };
    let end = match content_full[start..].find(&marker) {
        Some(end) => start + end,
        None => return fallback(),
    };
    let content = content_full[start..end].trim_end().trim_matches('\n').to_owned();
    let Some(lines_spec) = lines_spec else { return content; };
    let lines = content.lines().map(str::to_owned).collect::<Vec<_>>();
    let indices = match select_indices(lines_spec, lines.len()) {
        Ok(indices) => indices,
        Err(_) => return fallback(),
    };
    let selected = indices.iter().map(|index| lines[*index].clone()).collect::<Vec<_>>();
    if selected.is_empty() {
        return String::new();
    }
    let indent = selected[0].len() - selected[0].trim_start().len();
    selected
        .into_iter()
        .map(|line| line.get(indent..).unwrap_or("").to_owned())
        .collect::<Vec<_>>()
        .join("\n")
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LiteralBlock {
    pub code: String,
    pub language: &'static str,
    pub highlight_lines: Vec<isize>,
}

pub fn tagged_block(
    filepath: impl AsRef<Path>,
    tag: &str,
    lines_spec: Option<&str>,
    highlight_spec: Option<&str>,
) -> LiteralBlock {
    LiteralBlock {
        code: get_tagged_block(filepath, tag, lines_spec),
        language: "python",
        highlight_lines: highlight_spec.and_then(|spec| parse_lines_spec(spec).ok()).unwrap_or_default(),
    }
}

pub const fn setup() -> (&'static str, bool, bool, &'static str) {
    ("0.1", true, true, "tagged-block")
}
