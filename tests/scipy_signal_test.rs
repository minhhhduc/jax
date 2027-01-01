#[path = "common/numeric.rs"]
mod numeric;
use numeric::run;
use jax::scipy::signal;
use numeric::{case, check, input};

#[test]
fn convolve_and_correlate_modes() {
    for name in ["convolve_full", "convolve_same", "convolve_valid", "correlate_full"] {
        run(name, |x, s| {
            let y = jax::numpy::asarray(input(s, "y").mapv(|v| v as f32)).unwrap();
            let mode = s["mode"].as_str().unwrap();
            if name == "correlate_full" {
                signal::correlate(x, &y, mode).unwrap()
            } else {
                signal::convolve(x, &y, mode).unwrap()
            }
        });
    }
    let invalid = case("convolve_invalid");
    let arg = |k| jax::numpy::asarray(input(case("convolve_full"), k).mapv(|v| v as f32)).unwrap();
    let err = signal::convolve(&arg("x"), &arg("y"), invalid["mode"].as_str().unwrap()).unwrap_err();
    assert_eq!(err.to_string(), invalid["error"]["message"]);
    assert_eq!(format!("{:?}", err.source_class().unwrap()), invalid["error"]["class"]);
}

#[test]
fn detrend_linear_removes_exact_line() {
    let s = case("detrend");
    let x = input(s, "x");
    check(s, &signal::detrend_linear(x.as_slice().unwrap()), x.shape());
}
