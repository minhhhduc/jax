//! Port of `jax/_src/test_loader.py` (lightweight test filter helper).

/// Matches a test name against an optional substring filter.
pub fn matches_filter(test_name: &str, filter: Option<&str>) -> bool {
    match filter {
        None | Some("") => true,
        Some(f) => test_name.contains(f),
    }
}
