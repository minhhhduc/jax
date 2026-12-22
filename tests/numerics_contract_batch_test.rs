use jax::_src::host_array::{HostArray, HostStorage};
use jax::_src::lax::{bessel, erf, exp_log, lgamma, trig};
use jax::_src::lax_reference as refs;

fn values(x: &HostArray) -> Vec<f64> {
    match x.storage() {
        HostStorage::F64(v) => v.clone(),
        HostStorage::F32(v) => v.iter().map(|x| f64::from(*x)).collect(),
        other => panic!("expected floating storage, got {:?}", other.dtype()),
    }
}

fn close(actual: f64, expected: f64, tol: f64) {
    assert!((actual - expected).abs() <= tol, "{actual} != {expected}");
}

#[test]
fn reference_exponential_logarithmic_trigonometric_contracts() {
    let x = HostArray::from_vec_f64(vec![0.0, 0.5, 1.0]);
    let exp = values(&refs::exp(&x).unwrap());
    close(exp[0], 1.0, 1e-14);
    close(exp[1], 0.5_f64.exp(), 1e-14);
    let log = values(&refs::log(&x).unwrap());
    assert!(log[0].is_infinite() && log[0].is_sign_negative());
    close(log[2], 0.0, 1e-14);
    close(values(&refs::expm1(&x).unwrap())[1], 0.5_f64.exp_m1(), 1e-14);
    close(values(&refs::log1p(&x).unwrap())[1], 0.5_f64.ln_1p(), 1e-14);
    close(values(&refs::sqrt(&HostArray::from_vec_f64(vec![4.0])).unwrap())[0], 2.0, 1e-14);
    close(values(&refs::cbrt(&HostArray::from_vec_f64(vec![27.0])).unwrap())[0], 3.0, 1e-14);
    close(values(&refs::rsqrt(&HostArray::from_vec_f64(vec![4.0])).unwrap())[0], 0.5, 1e-14);
    close(values(&refs::sinpi(&HostArray::from_vec_f64(vec![0.5])).unwrap())[0], 1.0, 1e-14);
    close(values(&refs::cospi(&HostArray::from_vec_f64(vec![1.0])).unwrap())[0], -1.0, 1e-14);
}

#[test]
fn reference_special_function_contracts() {
    let x = HostArray::from_vec_f64(vec![0.0, 1.0]);
    close(values(&refs::erf(&x).unwrap())[1], 0.842_700_792_949_714_9, 1e-14);
    close(values(&refs::erfc(&x).unwrap())[1], 0.157_299_207_050_285_13, 1e-14);
    close(values(&refs::erf_inv(&refs::erf(&HostArray::from_vec_f64(vec![0.7])).unwrap()).unwrap())[0], 0.7, 1e-12);
    close(values(&refs::lgamma(&HostArray::from_vec_f64(vec![5.0])).unwrap())[0], 24.0_f64.ln(), 1e-13);
    close(values(&refs::digamma(&HostArray::from_vec_f64(vec![1.0])).unwrap())[0], -0.577_215_664_901_532_9, 1e-14);
    close(values(&refs::igamma(&HostArray::from_vec_f64(vec![2.0]), &HostArray::from_vec_f64(vec![1.0])).unwrap())[0], 0.264_241_117_657_115_4, 1e-14);
    close(values(&refs::bessel_i0e(&HostArray::from_vec_f64(vec![2.0])).unwrap())[0], 0.308_508_322_553_671, 1e-14);
    close(values(&refs::bessel_i1e(&HostArray::from_vec_f64(vec![2.0])).unwrap())[0], 0.215_269_289_248_936_1, 1e-14);
}

#[test]
fn scalar_lax_math_contracts() {
    close(exp_log::logistic(0.0), 0.5, 1e-14);
    close(exp_log::log1p(exp_log::expm1(0.25)), 0.25, 1e-14);
    close(trig::sinpi(0.5), 1.0, 1e-14);
    assert_eq!(trig::cospi(1.0), -1.0);
    close(erf::erf(erf::erf_inv(0.5)), 0.5, 1e-12);
    close(bessel::bessel_i0e(0.0), 1.0, 1e-14);
    close(bessel::bessel_i1(-1.5), -bessel::bessel_i1(1.5), 1e-14);
    close(lgamma::lgamma(4.0), 6.0_f64.ln(), 1e-12);
}
