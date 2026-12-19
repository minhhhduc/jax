//! Port of `jax/_src/test_loader.py` (test filter helpers).

/// Matches a test name against an optional substring filter.
pub fn matches_filter(test_name: &str, filter: Option<&str>) -> bool {
    match filter {
        None | Some("") => true,
        Some(f) => test_name.contains(f),
    }
}

/// Filters a slice of test names by an optional substring filter.
pub fn filter_tests<'a>(tests: &[&'a str], filter: Option<&str>) -> Vec<&'a str> {
    tests
        .iter()
        .copied()
        .filter(|name| matches_filter(name, filter))
        .collect()
}
