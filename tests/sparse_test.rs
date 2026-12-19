//! Port of core cases from `jax/tests/sparse_test.py`.
use jax::experimental::sparse::{BCOO, CSR};

#[test]
fn bcoo_and_csr_agree_on_matvec() {
    let dense = vec![2.0, 0.0, 1.0, 0.0, 3.0, 4.0];
    let x = vec![1.0, -1.0, 2.0];
    let bcoo = BCOO::fromdense(&dense, [2, 3]).unwrap();
    let csr = CSR::fromdense(&dense, [2, 3]).unwrap();
    assert_eq!(bcoo.matvec(&x).unwrap(), csr.matvec(&x).unwrap());
}
