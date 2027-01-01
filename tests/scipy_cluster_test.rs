#[path = "common/numeric.rs"]
mod numeric;
use jax::scipy::cluster::vq;
use numeric::{case, check, input, operand, run_result};

#[test]
fn vq_matches_upstream_example() {
    for name in ["vq", "vq_unchecked", "vq_rank"] {
        run_result(name, |obs, s| {
            let book = operand(s, "book");
            let (codes, dist) = match s["check_finite"].as_bool() {
                Some(flag) => vq::vq_with_options(obs, &book, flag),
                None => vq::vq(obs, &book),
            }?;
            let d = jax::Array::from_core(dist)?
                .to_host::<f32>()?
                .mapv(f64::from);
            check(
                case(&format!("{name}_distance")),
                d.as_slice().unwrap(),
                d.shape(),
            );
            Ok(codes)
        });
    }
}

#[test]
fn whiten_and_kmeans_lloyd_work() {
    let s = case("whiten");
    let x = input(s, "x");
    let &[rows, cols] = x.shape() else {
        panic!("matrix required")
    };
    let data = x.as_slice().unwrap();
    check(s, &vq::whiten(data, rows, cols).unwrap(), x.shape());
    let s = case("centroids");
    let init = input(s, "initial");
    let (means, dist) = vq::kmeans_lloyd(
        data,
        rows,
        cols,
        init.as_slice().unwrap(),
        init.shape()[0],
        s["max_iter"].as_u64().unwrap() as usize,
    )
    .unwrap();
    check(s, &means, init.shape());
    check(case("distortion"), &[dist], &[]);
}
