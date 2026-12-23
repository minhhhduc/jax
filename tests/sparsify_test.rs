//! Port of `jax/tests/sparsify_test.py` (CSR transpose and dense matmul via sprs).

use jax::experimental::sparse::CSR;

#[test]
fn csr_transpose_and_matmul_dense_match_reference() {
    // A = [[1, 0], [0, 2], [3, 4]] (3x2)
    let csr = CSR::fromdense(&[1.0, 0.0, 0.0, 2.0, 3.0, 4.0], [3, 2]).unwrap();
    let t = csr.transpose().unwrap();
    assert_eq!(t.todense().unwrap(), vec![1.0, 0.0, 3.0, 0.0, 2.0, 4.0]);

    // B = [[1, 2], [3, 4]] (2x2) -> A*B = [[1, 2], [6, 8], [15, 22]]
    let prod = csr.matmul_dense(&[1.0, 2.0, 3.0, 4.0], 2).unwrap();
    assert_eq!(prod, vec![1.0, 2.0, 6.0, 8.0, 15.0, 22.0]);
}
