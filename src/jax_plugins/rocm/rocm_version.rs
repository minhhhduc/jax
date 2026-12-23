//! ROCm version resolution used by plugin wheel metadata.

pub const DEFAULT_ROCM_PATH: &str = "/opt/rocm";

pub fn _rocm_version_from_wheel_suffix(suffix: &str) -> Option<String> {
    if suffix.is_empty() {
        return None;
    }
    let local = suffix.rsplit('+').next().unwrap_or(suffix).trim_start_matches('+');
    let lower = local.to_ascii_lowercase();
    let index = lower.rfind("rocm")?;
    Some(local[index + 4..].to_owned()).filter(|version| !version.is_empty())
}

pub fn detect_rocm_version(path: &str, tag: Option<&str>) -> String {
    if let Some(tag) = tag.filter(|tag| !tag.is_empty()) {
        return tag.to_owned();
    }
    if let Some(version) = _rocm_version_from_wheel_suffix(
        &std::env::var("WHEEL_VERSION_SUFFIX").unwrap_or_default(),
    ) {
        return version;
    }
    if let Ok(version) = std::env::var("ROCM_VERSION") {
        if !version.is_empty() {
            return version;
        }
    }
    for candidate in [
        Some(path.to_owned()),
        std::fs::canonicalize(path)
            .ok()
            .and_then(|path| path.to_str().map(str::to_owned)),
    ]
    .into_iter()
    .flatten()
    {
        let chars: Vec<_> = candidate.char_indices().collect();
        for (start, (_, ch)) in chars.iter().enumerate() {
            if !ch.is_ascii_digit() {
                continue;
            }
            let mut end = start + 1;
            while end < chars.len()
                && (chars[end].1.is_ascii_digit()
                    || matches!(chars[end].1, '.' | '_' | '-')
                    || chars[end].1.is_ascii_alphabetic())
            {
                end += 1;
            }
            let version = &candidate[chars[start].0..chars.get(end).map_or(candidate.len(), |item| item.0)];
            if version.contains('.') {
                return version.to_owned();
            }
        }
    }
    "unknown".to_owned()
}
