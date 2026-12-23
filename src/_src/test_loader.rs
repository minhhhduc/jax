//! Frontend contracts from `jax/_src/test_loader.py`.

use std::env;

use crate::_src::core::{SourceError, SourceErrorClass};
use crate::_src::test_warning_util::python_re_match;

/// Matches a test name against an optional substring filter.
pub fn matches_filter(test_name: &str, filter: Option<&str>) -> bool {
    match filter {
        None | Some("") => true,
        Some(f) => test_name.contains(f),
    }
}

fn regex_search(pattern: &str, text: &str) -> bool {
    if pattern.is_empty() {
        return true;
    }
    if pattern.starts_with('^') {
        return python_re_match(pattern, text);
    }
    if python_re_match(pattern, text) {
        return true;
    }
    text.char_indices()
        .skip(1)
        .any(|(offset, _)| python_re_match(pattern, &text[offset..]))
}

/// Values backing `JAX_TEST_TARGETS`, `JAX_EXCLUDE_TEST_TARGETS` and
/// `JAX_TEST_NUM_THREADS`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TestLoaderConfig {
    pub targets: Option<String>,
    pub exclude_targets: Option<String>,
    pub num_threads: usize,
}

impl TestLoaderConfig {
    pub fn new(targets: Option<&str>, exclude_targets: Option<&str>, num_threads: usize) -> Self {
        Self {
            targets: targets.filter(|value| !value.is_empty()).map(str::to_owned),
            exclude_targets: exclude_targets
                .filter(|value| !value.is_empty())
                .map(str::to_owned),
            num_threads,
        }
    }

    pub fn from_env() -> Result<Self, SourceError> {
        let raw_threads = env::var("JAX_TEST_NUM_THREADS").unwrap_or_else(|_| "0".to_owned());
        let num_threads = raw_threads.parse::<usize>().map_err(|_| {
            SourceError::new(
                SourceErrorClass::ValueError,
                format!("invalid JAX_TEST_NUM_THREADS value: {raw_threads:?}"),
            )
        })?;
        Ok(Self::new(
            env::var("JAX_TEST_TARGETS").ok().as_deref(),
            env::var("JAX_EXCLUDE_TEST_TARGETS").ok().as_deref(),
            num_threads,
        ))
    }

    pub fn matches(&self, test_name: &str) -> bool {
        self.targets
            .as_deref()
            .is_none_or(|pattern| regex_search(pattern, test_name))
            && self
                .exclude_targets
                .as_deref()
                .is_none_or(|pattern| !regex_search(pattern, test_name))
    }

    pub fn filter_case_names<'a>(&self, class_name: &str, names: &[&'a str]) -> Vec<&'a str> {
        names
            .iter()
            .copied()
            .filter(|name| self.matches(&format!("{class_name}.{name}")))
            .collect()
    }
}

/// Rust-side marker corresponding to the source decorator.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ThreadSafety {
    thread_unsafe: bool,
}

impl ThreadSafety {
    pub const fn new(thread_unsafe: bool) -> Self {
        Self { thread_unsafe }
    }

    pub const fn is_thread_unsafe(self) -> bool {
        self.thread_unsafe
    }
}

pub const fn thread_unsafe_test(condition: bool) -> ThreadSafety {
    ThreadSafety::new(condition)
}

pub const fn thread_unsafe_test_class(condition: bool) -> ThreadSafety {
    ThreadSafety::new(condition)
}

/// Filters a slice of test names by an optional substring filter.
pub fn filter_tests<'a>(tests: &[&'a str], filter: Option<&str>) -> Vec<&'a str> {
    tests
        .iter()
        .copied()
        .filter(|name| matches_filter(name, filter))
        .collect()
}
