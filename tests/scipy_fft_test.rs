#[path = "common/numeric.rs"]
mod numeric;
use jax::scipy::fft;
use numeric::run;
use numeric::run_result;

#[test]
fn dct_and_idct_round_trip() {
    for name in [
        "dct",
        "idct",
        "dct_ortho",
        "idct_ortho",
        "dct_long",
        "dct_short",
        "dct_padded",
        "dct_bad_type",
        "dct_bad_norm",
        "dct_bad_none",
    ] {
        run_result(name, |x, s| {
            let kind = s["type"].as_i64().unwrap() as i32;
            let axis = s["axis"].as_i64().unwrap() as isize;
            let n = s["n"].as_u64().map(|v| v as usize);
            let norm = s["norm"].as_str();
            let y = fft::dct(x, kind, n, axis, norm)?;
            if name.starts_with("idct") {
                fft::idct(&y, kind, n, axis, norm)
            } else {
                Ok(y)
            }
        });
    }
}

#[test]
fn dctn_transforms_each_axis() {
    for name in ["dctn", "idctn"] {
        run(name, |x, s| {
            let kind = s["type"].as_i64().unwrap() as i32;
            let y = fft::dctn(x, kind, None, None, None).unwrap();
            if name == "idctn" {
                fft::idctn(&y, kind, None, None, None).unwrap()
            } else {
                y
            }
        });
    }
}
