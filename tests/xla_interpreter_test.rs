//! Port of `jax/tests/xla_interpreter_test.py`.

use jax::_src::linalg_adapter::matmul;

#[test]
fn host_interpreter_matmul_matches_expected() {
    let c = matmul(&[1.0, 2.0, 3.0, 4.0], 2, 2, &[2.0, 0.0, 0.0, 2.0], 2);
    assert_eq!(c, vec![2.0, 4.0, 6.0, 8.0]);
}
