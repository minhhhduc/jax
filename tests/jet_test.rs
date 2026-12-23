//! Port of core cases from `jax/tests/jet_test.py`.
use jax::experimental::jet::{jet_add, jet_exp, jet_mul};

#[test]
fn jet_taylor_identities() {
    assert_eq!(jet_add((2.0, &[1.0]), (3.0, &[4.0])), (5.0, vec![5.0]));
    let (p, s) = jet_mul((2.0, &[1.0, 0.0]), (3.0, &[1.0, 0.0]));
    assert_eq!(p, 6.0);
    assert_eq!(s, vec![5.0, 2.0]);
    let (ep, es) = jet_exp((0.0, &[1.0, 0.0]));
    assert!((ep - 1.0).abs() < 1e-12);
    assert!((es[0] - 1.0).abs() < 1e-12);
    assert!((es[1] - 1.0).abs() < 1e-12);
}
