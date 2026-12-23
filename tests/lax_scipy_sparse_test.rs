//! Port of core cases from `jax/tests/lax_scipy_sparse_test.py`.
use jax::experimental::sparse::CSR;

#[test]
fn csr_sprs_round_trip_and_transpose() {
    let dense = vec![1.0, 0.0, 2.0, 0.0, 3.0, 0.0];
    let csr = CSR::fromdense(&dense, [2, 3]).unwrap();
    assert_eq!(csr.todense().unwrap(), dense);
    assert_eq!(csr.matvec(&[1.0, 2.0, 3.0]).unwrap(), vec![7.0, 6.0]);
    assert_eq!(csr.transpose().unwrap().transpose().unwrap().todense().unwrap(), dense);
}
