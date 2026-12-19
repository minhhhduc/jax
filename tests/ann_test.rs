//! Port of `jax/tests/ann_test.py`.

use jax::_src::lax::ann::top_k;

#[test]
fn top_k_returns_largest_values_and_indices_descending() {
    let (vals, idxs) = top_k(&[3.0, 1.0, 7.0, 2.0, 5.0], 3).unwrap();
    assert_eq!(vals, vec![7.0, 5.0, 3.0]);
    assert_eq!(idxs, vec![2, 4, 0]);
}
