//! Upstream `jax/scipy/optimize` translation.

pub mod line_search;
pub mod minimize;

pub const OPTIMIZE_PUBLIC_EXPORTS: &[&str] = &["OptimizeResults", "minimize"];

pub fn has_optimize_export(name: &str) -> bool {
    OPTIMIZE_PUBLIC_EXPORTS.contains(&name)
}
