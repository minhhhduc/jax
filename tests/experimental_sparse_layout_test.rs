//! Tests for expanded `jax/experimental/sparse/*` layout and `random_csr`.

use jax::_src::random::prng::PrngKey;
use jax::experimental::sparse::random::random_csr;
use jax::experimental::sparse::{bcoo, csr, linalg};

#[test]
fn experimental_sparse_submodules_and_random_csr() {
    let mat = random_csr(PrngKey::from_seed(9), [4, 4], 0.5).unwrap();
    assert!(mat.nse() > 0 && mat.nse() <= 16);
    assert_eq!(mat.todense().unwrap().len(), 16);
    let _ = std::any::type_name::<bcoo::BCOO>();
    let _ = std::any::type_name::<csr::CSR>();
    let _ = linalg::jacobi_solve;
}
