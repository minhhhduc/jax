#[path = "common/numeric.rs"]
mod numeric;
use numeric::run;
use jax::scipy::linalg::{qr, svd};

#[test]
fn qr_and_svd_factorize_diagonal_matrix() {
    run("qr_diag", |x, s| {
        let (_, r) = qr(x, s["mode"].as_str().unwrap(), s["pivoting"].as_bool().unwrap()).unwrap();
        jax::numpy::abs(&r).unwrap()
    });
    run("svd_diag", |x, s| {
        svd(x, s["full_matrices"].as_bool().unwrap(), s["compute_uv"].as_bool().unwrap()).unwrap().1
    });
}
