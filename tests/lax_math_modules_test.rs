use jax::_src::lax::{bessel, digamma, erf, exp_log, lgamma, trig};

#[test]
fn lax_math_modules_produce_accurate_values() {
    assert!((bessel::bessel_i0e(0.0) - 1.0).abs() < 1e-12);
    assert!(bessel::bessel_i1e(0.0).abs() < 1e-12);
    assert!((bessel::bessel_i1(-1.5) + bessel::bessel_i1(1.5)).abs() < 1e-12);

    assert!(erf::erf(0.0).abs() < 1e-12);
    assert!((erf::erfc(0.0) - 1.0).abs() < 1e-12);
    assert!((erf::erf(erf::erf_inv(0.5)) - 0.5).abs() < 1e-10);

    // lgamma(4) = ln(3!) = ln(6)
    assert!((lgamma::lgamma(4.0) - 6.0f64.ln()).abs() < 1e-10);
    // digamma(1) = -gamma_euler
    assert!((digamma::digamma(1.0) + 0.577_215_664_901_532_9).abs() < 1e-9);

    assert!((exp_log::logistic(0.0) - 0.5).abs() < 1e-12);
    assert!((exp_log::log1p(exp_log::expm1(0.25)) - 0.25).abs() < 1e-12);

    assert_eq!(trig::sinpi(1.0), 0.0);
    assert_eq!(trig::sinpi(0.5), 1.0);
    assert_eq!(trig::cospi(0.5), 0.0);
    assert_eq!(trig::cospi(1.0), -1.0);
}
