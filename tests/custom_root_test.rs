//! Port of `jax/tests/custom_root_test.py` (line search minimization).

use jax::scipy::optimize::line_search::golden_section_minimize;

#[test]
fn golden_section_finds_quadratic_minimum() {
    let x = golden_section_minimize(|t| (t - 2.5) * (t - 2.5), 0.0, 5.0, 1e-8, 200);
    assert!((x - 2.5).abs() < 1e-6);
}
