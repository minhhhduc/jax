#[path = "common/numeric.rs"]
mod numeric;
use numeric::run;
use jax::scipy::linalg::eigh;

#[test]
fn eigh_computes_ascending_eigenvalues_for_symmetric_matrix() {
    run("eigh", |x, s| {
        eigh(x, None, s["lower"].as_bool().unwrap(), s["eigvals_only"].as_bool().unwrap()).unwrap().0
    });
}
