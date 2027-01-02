#[path = "common/numeric.rs"]
mod numeric;
use numeric::run;
use jax::scipy::linalg::svd;

#[test]
fn svd_singular_values_match_jax() {
    run("svd", |x, s| {
        svd(x, s["full_matrices"].as_bool().unwrap(), s["compute_uv"].as_bool().unwrap()).unwrap().1
    });
}
