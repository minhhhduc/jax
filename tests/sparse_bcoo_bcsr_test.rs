//! Port of `jax/tests/sparse_bcoo_bcsr_test.py`.

use jax::experimental::sparse::{BCOO, CSR};

#[test]
fn bcoo_and_csr_roundtrip_and_matvec() {
    let dense = vec![1.0, 0.0, 0.0, 2.0, 3.0, 0.0];
    let bcoo = BCOO::fromdense(&dense, [2, 3]).unwrap();
    assert_eq!(bcoo.nse(), 3);
    assert_eq!(bcoo.todense().unwrap(), dense);
    assert_eq!(bcoo.matvec(&[10.0, 20.0, 30.0]).unwrap(), vec![10.0, 80.0]);

    let csr = CSR::fromdense(&dense, [2, 3]).unwrap();
    assert_eq!(csr.nse(), 3);
    assert_eq!(csr.todense().unwrap(), dense);
    assert_eq!(csr.matvec(&[10.0, 20.0, 30.0]).unwrap(), vec![10.0, 80.0]);
}
