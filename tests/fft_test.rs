#[path = "common/numeric.rs"]
mod numeric;
use jax::_src::lax::fft::{FftType, fft};
use jax::scipy::fft::{dct, idct};
use numeric::run;
use numeric::run_result;

#[test]
fn dct_idct_roundtrip_recovers_signal() {
    run("idct_long", |x, s| {
        let kind = s["type"].as_i64().unwrap() as i32;
        let axis = s["axis"].as_i64().unwrap() as isize;
        let norm = s["norm"].as_str();
        let y = dct(x, kind, None, axis, norm).unwrap();
        idct(&y, kind, None, axis, norm).unwrap()
    });
}

#[test]
fn lax_fft_contract_and_multidim_shapes() {
    use FftType::*;
    for (name, kind) in [
        ("lax_rfft", RFFT),
        ("lax_fft", FFT),
        ("fft_bad_length", FFT),
        ("fft_bad_rank", FFT),
        ("rfft_bad_length", RFFT),
        ("irfft_bad_length", IRFFT),
        ("rfft_complex", RFFT),
        ("fft_rank_zero", FFT),
    ] {
        run_result(name, |x, s| {
            let lengths: Vec<usize> = serde_json::from_value(s["lengths"].clone()).unwrap();
            fft(x, kind, &lengths)
        });
    }
}
