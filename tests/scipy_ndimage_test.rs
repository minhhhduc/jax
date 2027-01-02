#[path = "common/numeric.rs"]
mod numeric;
use jax::scipy::ndimage;
use numeric::{case, check, input, operand, run_result};

#[test]
fn map_coordinates_order_0_and_1_with_boundary_modes() {
    for name in [
        "linear_constant",
        "linear_nearest",
        "nearest_pixel",
        "bilinear",
        "mirrored",
        "unsupported_order",
    ] {
        run_result(name, |x, s| {
            let order = s["order"].as_i64().unwrap() as i32;
            let mode = s["mode"].as_str().unwrap();
            let cval = s["cval"].as_f64().unwrap();
            let coordinates: Vec<_> = s["coordinates"]
                .as_array()
                .unwrap()
                .iter()
                .map(|k| operand(s, k.as_str().unwrap()))
                .collect();
            match coordinates.as_slice() {
                [axis] => ndimage::map_coordinates(x, axis, order, mode, cval),
                axes => ndimage::map_coordinates_nd(x, axes, order, mode, cval),
            }
        });
    }
}

#[test]
fn gaussian_filter1d_preserves_constant() {
    let s = case("gaussian_constant");
    let x = input(s, "x");
    let filter = |key: &str| {
        ndimage::gaussian_filter1d(
            x.as_slice().unwrap(),
            s[key].as_f64().unwrap(),
            s["mode"].as_str().unwrap(),
            s["cval"].as_f64().unwrap(),
        )
    };
    let y = filter("sigma").unwrap();
    check(s, &y, &[y.len()]);
    assert_eq!(filter("zero").unwrap(), x.as_slice().unwrap());
    assert!(filter("invalid").is_err());
}
