//! Tests for `_src/scipy/*` layout parity (50/50 files re-exporting library-backed `jax::scipy`).

#[test]
fn src_scipy_reexports_work() {
    assert!((jax::_src::scipy::linalg::frobenius_norm(&[3.0, 4.0]) - 5.0).abs() < 1e-12);
    assert!((jax::_src::scipy::stats::_core::median(&[3.0, 1.0, 2.0]).unwrap() - 2.0).abs() < 1e-12);
    let _ = jax::_src::scipy::fft::dct::<jax::Array>;
    let _ = jax::_src::scipy::sparse::linalg::cg::<jax::Array, jax::Array>;
    let _ = jax::_src::scipy::optimize::line_search::golden_section_minimize(|x: f64| x * x, -1.0, 1.0, 1e-6, 50);
    let _ = jax::_src::scipy::cluster::vq::whiten;
    let _ = std::any::type_name::<jax::_src::scipy::spatial::transform::Rotation>();
}
