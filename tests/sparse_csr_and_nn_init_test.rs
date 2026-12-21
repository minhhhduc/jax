use jax::experimental::sparse::CSR;
use jax::nn::initializers::zeros;

#[test]
fn csr_and_nn_initializers_reexport_work() {
    let dense = vec![1.0, 0.0, 2.0, 0.0, 3.0, 0.0];
    let csr = CSR::fromdense(&dense, [2, 3]).unwrap();
    assert_eq!(csr.nse(), 3);
    assert_eq!(csr.todense().unwrap(), dense);
    let y = csr.matvec(&[10.0, 20.0, 30.0]).unwrap();
    assert_eq!(y, vec![70.0, 60.0]);
    assert!(csr.matvec(&[1.0]).is_err());

    assert_eq!(zeros(2), vec![0.0, 0.0]);

    let t = csr.transpose().unwrap();
    assert_eq!(t.shape, [3, 2]);
    assert_eq!(t.todense().unwrap(), vec![1.0, 0.0, 0.0, 3.0, 2.0, 0.0]);

    // [2, 3] * [3, 2]
    let prod = csr.matmul_dense(&[1.0, 0.0, 0.0, 1.0, 1.0, 1.0], 2).unwrap();
    assert_eq!(prod, vec![3.0, 2.0, 0.0, 3.0]);
}
