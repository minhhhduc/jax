#[path = "common/numeric.rs"]
mod numeric;
use jax::numpy::{NumpyOperand, fft};
use numeric::run;
use numeric::{case, check, run_result};

fn mode_case(name: &str) -> String {
    let mode = if jax::_src::abstract_arrays::dtype_config().enable_x64 {
        "x64"
    } else {
        "x32"
    };
    format!("{name}_{mode}")
}

#[test]
fn fft_ifft_and_rfft_irfft_round_trip() {
    for name in ["fft", "ifft", "rfft", "irfft"] {
        run_result(name, |x, s| {
            let norm = s["norm"].as_str().unwrap();
            let n = s["n"].as_u64().map(|v| v as usize);
            match name {
                "fft" => fft::fft(x, None, norm),
                "ifft" => fft::ifft(&fft::fft(x, None, norm)?, n, norm),
                "rfft" => fft::rfft(x, None, norm),
                _ => fft::irfft(&fft::rfft(x, None, norm)?, n, norm),
            }
        });
    }
    run("fftshift", |x, _| fft::fftshift(x).unwrap());
    run_result("ifftshift", |x, _| fft::ifftshift(&fft::fftshift(x)?));
}

#[test]
fn fftfreq_array_and_rfftfreq_array_match_vec_helpers() {
    for name in ["fftfreq", "rfftfreq"] {
        let s = case(&mode_case(name));
        let n = s["n"].as_u64().unwrap() as usize;
        let d = s["d"].as_f64().unwrap();
        let (freq, array) = if name == "fftfreq" {
            (fft::fftfreq(n, d), fft::fftfreq_array(n, d))
        } else {
            (fft::rfftfreq(n, d), fft::rfftfreq_array(n, d))
        };
        check(s, &freq, &[freq.len()]);
        let values = match s["dtype"].as_str().unwrap() {
            "float64" => array.to_host::<f64>().unwrap(),
            "float32" => array.to_host::<f32>().unwrap().mapv(f64::from),
            other => panic!("{other}"),
        };
        check(s, values.as_slice().unwrap(), values.shape());
    }
}

#[test]
fn fft_shift_contract_returns_scalar_unchanged() {
    run_result("fftshift_scalar", |x, _| fft::fftshift(x));
    run_result("ifftshift_scalar", |x, _| fft::ifftshift(x));
}

#[test]
fn fft_norm_modes_and_invalid_norm() {
    for name in ["ifft_ortho", "ifft_forward"] {
        run_result(&mode_case(name), |x, s| {
            let norm = s["norm"].as_str().unwrap();
            let a = jax::Array::from_core(x.clone())?;
            let y = fft::fft(&a, None, norm);
            fft::ifft(&y, None, norm).core_value()
        });
    }
    run_result("fft_bad_norm", |x, s| {
        fft::fft(x, None, s["norm"].as_str().unwrap())
    });
}
