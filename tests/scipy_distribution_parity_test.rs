//! Recorded from JAX f89b64d60e with jaxlib 0.12.1 on CPU, x64 disabled.
//! The f64 helpers use x64. Rounded JAX outputs can coincide with mathematical constants.
#![allow(clippy::approx_constant)]
//! Scalar goldens for jax/_src/scipy/stats and scipy/special.py, JAX 0.12.1.
//! Parameters follow the source order, including explicit location and scale.

use jax::_src::core::{CoreIrError, CoreIrValue};
use jax::_src::ndarray_host::NdArrayStorage;
use jax::Array;
use jax::numpy::lax_numpy::{array_from_f32, array_from_i32, scalar_f32 as s, scalar_i32_val};
use jax::scipy::{special, stats};

#[track_caller]
fn check(result: Result<CoreIrValue, CoreIrError>, expected: f32) {
    let out = Array::from_core(result.unwrap()).unwrap().to_host().unwrap();
    assert!(out.shape().is_empty(), "{out:?}");
    let NdArrayStorage::F32(values) = out.storage() else {
        panic!("expected float32, got {:?}", out.dtype());
    };
    let actual = values[0];
    assert!(
        actual == expected
            || (actual.is_nan() && expected.is_nan())
            || (expected.is_finite() && (actual - expected).abs() <= 2e-6 + 2e-5 * expected.abs()),
        "expected {expected}, got {actual}"
    );
}

// Each output was captured separately, including the log probabilities.
macro_rules! distribution {
    ($dist:ident, $value:ident, $log:ident, ($($x:expr),+), $p:expr, $logp:expr) => {
        #[test]
        fn $dist(){
            check(stats::$dist::$value($(&s($x)),+),$p);
            check(stats::$dist::$log($(&s($x)),+),$logp);
        }
    };
}

distribution!(bernoulli, pmf, logpmf, (3., 0.25, 2.), 0.25, -1.3862944);
distribution!(
    betabinom,
    pmf,
    logpmf,
    (1., 2., 1., 1., 0.),
    0.3333333,
    -1.0986123
);
distribution!(binom, pmf, logpmf, (2., 4., 0.5, 0.), 0.375, -0.98082924);
distribution!(geom, pmf, logpmf, (2., 0.25, 0.), 0.1875, -1.6739764);
distribution!(nbinom, pmf, logpmf, (1., 2., 0.5, 0.), 0.25, -1.3862944);
distribution!(poisson, pmf, logpmf, (2., 1., 1.), 0.36787945, -1.0);
distribution!(beta, pdf, logpdf, (2., 2., 2., 1., 2.), 0.75, -0.28768206);
distribution!(cauchy, pdf, logpdf, (3., 1., 2.), 0.079577476, -2.5310242);
distribution!(chi2, pdf, logpdf, (2., 2., 0., 1.), 0.18393973, -1.6931472);
distribution!(expon, pdf, logpdf, (3., 1., 2.), 0.18393973, -1.6931472);
distribution!(gamma, pdf, logpdf, (3., 2., 1., 2.), 0.18393973, -1.6931472);
distribution!(gennorm, pdf, logpdf, (1., 1.), 0.18393973, -1.6931472);
distribution!(gumbel_l, pdf, logpdf, (1., 1., 2.), 0.18393973, -1.6931472);
distribution!(gumbel_r, pdf, logpdf, (1., 1., 2.), 0.18393973, -1.6931472);
distribution!(laplace, pdf, logpdf, (3., 1., 2.), 0.09196986, -2.3862944);
distribution!(logistic, pdf, logpdf, (1., 1., 2.), 0.125, -2.0794415);
distribution!(norm, pdf, logpdf, (1., 1., 2.), 0.19947115, -1.6120857);
distribution!(pareto, pdf, logpdf, (5., 2., 1., 2.), 0.125, -2.0794415);
distribution!(t, pdf, logpdf, (1., 1., 1., 2.), 0.15915495, -1.837877);
distribution!(
    truncnorm,
    pdf,
    logpdf,
    (0., -1., 1., 0., 1.),
    0.5843686,
    -0.53722334
);
distribution!(uniform, pdf, logpdf, (2., 1., 4.), 0.25, -1.3862944);
distribution!(vonmises, pdf, logpdf, (1., 0.), 0.15915495, -1.837877);
distribution!(wrapcauchy, pdf, logpdf, (0., 0.5), 0.47746485, -0.7392647);

macro_rules! tails {
    ($name:ident,$dist:ident,($($x:expr),+),$cdf:expr,$lcdf:expr,$sf:expr,$lsf:expr) => {
        #[test]
        fn $name() {
            check(stats::$dist::cdf($(&s($x)),+),$cdf);
            check(stats::$dist::logcdf($(&s($x)),+),$lcdf);
            check(stats::$dist::sf($(&s($x)),+),$sf);
            check(stats::$dist::logsf($(&s($x)),+),$lsf);
        }
    };
}
tails!(
    beta_tails,
    beta,
    (1.5, 2., 1., 1., 2.),
    0.0625,
    -2.7725887,
    0.9375,
    -0.06453852
);
tails!(
    cauchy_tails,
    cauchy,
    (3., 1., 2.),
    0.75,
    -0.2876821,
    0.25,
    -1.3862944
);
tails!(
    chi2_tails,
    chi2,
    (2., 2., 0., 1.),
    0.6321205,
    -0.45867527,
    0.36787945,
    -1.0
);
tails!(
    expon_tails,
    expon,
    (3., 1., 2.),
    0.63212055,
    -0.45867515,
    0.36787945,
    -1.0
);
tails!(
    gamma_tails,
    gamma,
    (3., 2., 1., 2.),
    0.26424113,
    -1.3308933,
    0.7357589,
    -0.3068528
);
tails!(
    gumbel_l_tails,
    gumbel_l,
    (1., 1., 2.),
    0.63212055,
    -0.45867515,
    0.36787945,
    -1.0
);
tails!(
    gumbel_r_tails,
    gumbel_r,
    (1., 1., 2.),
    0.36787945,
    -1.0,
    0.63212055,
    -0.45867515
);
tails!(
    norm_tails,
    norm,
    (3., 1., 2.),
    0.8413448,
    -0.17275378,
    0.15865526,
    -1.8410217
);
tails!(
    pareto_tails,
    pareto,
    (5., 2., 1., 2.),
    0.75,
    -0.2876821,
    0.25,
    -1.3862944
);
tails!(
    truncnorm_tails,
    truncnorm,
    (0., -1., 1., 0., 1.),
    0.5,
    -0.6931472,
    0.5,
    -0.6931472
);

#[test]
fn remaining_cdfs() {
    check(stats::bernoulli::cdf(&s(0.), &s(0.3)), 0.7);
    check(stats::poisson::cdf(&s(0.), &s(1.), &s(0.)), 0.36787945);
    check(stats::gennorm::cdf(&s(0.), &s(2.)), 0.5);
    check(stats::uniform::cdf(&s(3.), &s(1.), &s(4.)), 0.5);
    check(stats::laplace::cdf(&s(1.), &s(1.), &s(2.)), 0.5);
    check(stats::logistic::cdf(&s(1.), &s(1.), &s(2.)), 0.5);
    check(stats::logistic::sf(&s(1.), &s(1.), &s(2.)), 0.5);
}

#[test]
fn quantiles_with_nondefault_location_and_scale() {
    check(stats::bernoulli::ppf(&s(0.75), &s(0.25)), 0.0);
    check(stats::uniform::ppf(&s(0.25), &s(1.), &s(4.)), 2.0);
    check(stats::expon::ppf(&s(0.5), &s(1.), &s(2.)), 2.3862944);
    check(stats::pareto::ppf(&s(0.75), &s(2.), &s(1.), &s(2.)), 5.0);
    check(stats::gumbel_l::ppf(&s(0.5), &s(1.), &s(2.)), 0.26697415);
    check(stats::gumbel_r::ppf(&s(0.5), &s(1.), &s(2.)), 1.7330258);
    for fun in [
        stats::norm::ppf,
        stats::norm::isf,
        stats::cauchy::ppf,
        stats::cauchy::isf,
        stats::logistic::ppf,
        stats::logistic::isf,
    ] {
        check(fun(&s(0.5), &s(1.), &s(2.)), 1.);
    }
}

#[test]
fn fractional_counts_are_out_of_support() {
    check(stats::geom::pmf(&s(1.5), &s(0.25), &s(0.)), 0.0);
    check(stats::nbinom::pmf(&s(1.5), &s(2.), &s(0.5), &s(0.)), 0.0);
    check(stats::poisson::pmf(&s(1.5), &s(1.), &s(0.)), 0.0);
}

#[test]
fn normal_extreme_log_tails_are_finite() {
    check(stats::norm::logcdf(&s(-20.), &s(0.), &s(1.)), -203.91716);
    check(stats::norm::logsf(&s(20.), &s(0.), &s(1.)), -203.91716);
}

#[test]
fn dirichlet_simplex_and_implicit_last_coordinate() {
    let alpha = array_from_f32(&[1., 1., 1.], &[3]).unwrap();
    for coords in [&[0.25, 0.25][..], &[0.25, 0.25, 0.5]] {
        let x = array_from_f32(coords, &[coords.len()]).unwrap();
        check(stats::dirichlet::pdf(&x, &alpha), 2.);
        check(stats::dirichlet::logpdf(&x, &alpha), 0.6931472);
    }
}

#[test]
fn multinomial_counts_must_sum_to_n() {
    let p = array_from_f32(&[0.5, 0.5], &[2]).unwrap();
    let x = array_from_i32(&[1, 1], &[2]).unwrap();
    check(stats::multinomial::pmf(&x, &scalar_i32_val(2), &p), 0.5);
    check(
        stats::multinomial::logpmf(&x, &scalar_i32_val(3), &p),
        f32::NEG_INFINITY,
    );
}

#[test]
fn multivariate_normal_at_origin() {
    let x = array_from_f32(&[0., 0.], &[2]).unwrap();
    let cov = array_from_f32(&[1., 0., 0., 1.], &[2, 2]).unwrap();
    check(stats::multivariate_normal::pdf(&x, &x, &cov), 0.15915495);
    check(
        stats::multivariate_normal::logpdf(&x, &x, &cov, false),
        -1.837877,
    );
}

#[test]
fn kde_symmetry_and_normalization() {
    let kde = stats::gaussian_kde::new(vec![-1., 1.], None, None).unwrap();
    let density = kde.pdf(&[-2., 2.]);
    // The KDE helper takes f64, so this reference used x64.
    for (got, want) in density
        .iter()
        .zip([0.12481642677852911, 0.12481642677852911])
    {
        assert!((got - want).abs() < 1e-12, "expected {want}, got {got}");
    }
    assert!((kde.integrate_box_1d(f64::NEG_INFINITY, 0.).unwrap() - 0.5).abs() < 1e-10);
}

#[test]
fn summary_statistics_ignore_nan_only_when_requested() {
    let x = array_from_f32(&[1., f32::NAN, 3.], &[3]).unwrap();
    check(stats::sem(&x, None, 1., "omit", false), 0.99999994);
    check(stats::sem(&x, None, 1., "propagate", false), f32::NAN);
}

#[test]
fn rank_ties_and_mode() {
    let x = array_from_f32(&[2., 1., 2., 4.], &[4]).unwrap();
    let ranks = stats::rankdata(&x, "average", None).unwrap();
    assert_eq!(
        Array::from_core(ranks).unwrap().to_host().unwrap().storage(),
        &NdArrayStorage::F32(vec![2.5, 1., 2.5, 4.])
    );
    let mode = stats::mode(&x, None, "propagate", false).unwrap();
    check(Ok(mode.mode), 2.);
    assert_eq!(
        Array::from_core(mode.count).unwrap().to_host().unwrap().storage(),
        &NdArrayStorage::I32(vec![2])
    );
}

#[test]
fn special_probability_boundaries() {
    check(special::logit(&s(0.)), f32::NEG_INFINITY);
    check(special::logit(&s(1.)), f32::INFINITY);
    check(special::expit(&s(-1000.)), 0.0);
    check(special::ndtr(&s(0.)), 0.5);
    check(special::ndtri(&s(1.)), f32::INFINITY);
    check(special::log_ndtr(&s(-20.)), -203.91716);
    check(special::erf(&s(0.)), 0.0);
    check(special::erfc(&s(0.)), 1.0);
    check(special::erfinv(&s(-1.)), f32::NEG_INFINITY);
}

#[test]
fn special_gamma_and_beta() {
    check(special::gamma(&s(4.)), 6.0);
    check(special::gammaln(&s(4.)), 1.7917595);
    check(special::digamma(&s(1.)), -0.5772157);
    check(special::beta(&s(2.), &s(3.)), 0.08333333);
    check(special::betaln(&s(2.), &s(3.)), -2.4849067);
    check(special::betainc(&s(2.), &s(1.), &s(0.5)), 0.25);
    check(special::gammainc(&s(1.), &s(1.)), 0.6321205);
    check(special::gammaincc(&s(1.), &s(1.)), 0.36787945);
}

#[test]
fn zero_times_log_and_entropy() {
    for f in [special::xlogy, special::xlog1py] {
        check(f(&s(0.), &s(-2.)), 0.);
        check(f(&s(0.), &s(f32::NAN)), f32::NAN);
    }
    check(special::entr(&s(-1.)), f32::NEG_INFINITY);
    check(special::entr(&s(0.)), -0.0);
    check(special::entr(&s(0.5)), 0.3465736);
}

#[test]
fn combinatorics_support_and_repetition() {
    check(special::factorial(&s(-2.), false), 0.0);
    check(special::factorial(&s(4.), false), 24.0);
    check(special::comb(&s(2.), &s(3.), false), 0.0);
    check(special::comb(&s(2.), &s(3.), true), 4.0);
}

#[test]
fn poisson_entropy_is_translation_invariant() {
    for loc in [0., 3.] {
        check(stats::poisson::entropy(&s(1.), &s(loc)), 1.304842);
    }
}

mod special_edges {
    use super::*;
    use jax::_src::{core::SourceErrorClass, ndarray_host::NdArrayValue};
    use num_complex::Complex32;
    use std::sync::Arc;

    #[test]
    fn beta_negative_half() {
        // B(x, 1) = 1/x, including non-integral negative x.
        check(special::beta(&s(-0.5), &s(1.)), -2.0);
    }
    #[test]
    fn beta_negative_second_argument() {
        check(special::beta(&s(1.), &s(-1.5)), -0.6666667);
    }
    #[test]
    fn beta_negative_zero() {
        check(special::beta(&s(-0.), &s(2.)), f32::NEG_INFINITY);
    }
    #[test]
    fn beta_pole() {
        check(special::beta(&s(-1.), &s(2.5)), f32::NAN);
    }
    #[test]
    fn beta_both_infinite() {
        check(
            special::betaln(&s(f32::INFINITY), &s(f32::INFINITY)),
            f32::NAN,
        );
    }
    #[test]
    fn beta_positive_infinite() {
        check(
            special::betaln(&s(2.), &s(f32::INFINITY)),
            f32::NEG_INFINITY,
        );
    }
    #[test]
    fn gamma_signed_zero() {
        for x in [0., -0.] {
            check(special::gamma(&s(x)), 1. / x);
        }
    }
    #[test]
    fn gamma_negative_integers() {
        for x in [-1., -2., -3.] {
            check(special::gamma(&s(x)), f32::NAN);
        }
    }
    #[test]
    fn gamma_half() {
        check(special::gamma(&s(-0.5)), -3.5449078);
    }
    #[test]
    fn gamma_integer_promotes() {
        check(special::gamma(&scalar_i32_val(5)), 24.0);
    }
    #[test]
    fn entr_integer_promotes_before_negative_infinity() {
        check(special::entr(&scalar_i32_val(-2)), f32::NEG_INFINITY);
    }
    #[test]
    fn factorial_inexact_negative_fraction() {
        check(special::factorial(&s(-0.5), false), 0.0);
    }
    #[test]
    fn factorial_exact_error() {
        let CoreIrError::Source(e) = special::factorial(&s(0.), true).unwrap_err() else {
            panic!()
        };
        assert_eq!(
            (e.class, e.message.as_str()),
            (
                SourceErrorClass::NotImplementedError,
                "factorial with exact=True"
            )
        );
    }
    #[test]
    fn comb_integer_repetition() {
        for (n, k, y) in [(0, 0, 1.), (0, 1, 0.), (1, 4, 1.), (3, 2, 6.), (-1, 0, 0.)] {
            check(
                special::comb(&scalar_i32_val(n), &scalar_i32_val(k), true),
                y,
            );
        }
    }
    #[test]
    fn comb_masks_nan() {
        check(special::comb(&s(f32::NAN), &s(1.), false), 0.0);
        check(special::comb(&s(2.), &s(f32::NAN), false), 0.0);
    }
    #[test]
    fn xlogy_nan_after_integer_zero() {
        check(special::xlogy(&scalar_i32_val(0), &s(f32::NAN)), f32::NAN);
    }
    #[test]
    fn xlog1py_nan_after_integer_zero() {
        check(special::xlog1py(&scalar_i32_val(0), &s(f32::NAN)), f32::NAN);
    }
    #[test]
    fn xlog1py_scalar_nan() {
        assert!(special::xlog1py_f64(0., f64::NAN).is_nan());
    }
    #[test]
    fn kl_nan_p() {
        assert!(special::kl_div_f64(f64::NAN, 1.).is_nan());
    }
    #[test]
    fn kl_nan_q() {
        assert!(special::kl_div_f64(0., f64::NAN).is_nan());
    }
    #[test]
    fn kl_near_one() {
        // Recorded with x64 enabled for the f64 helper.
        let delta = 2f64.powi(-30);
        let expected = 4.336808688595695e-19;
        let actual = special::kl_div_f64(1. + delta, 1.);
        assert!((actual / expected - 1.).abs() < 1e-8, "{actual}");
    }
    #[test]
    fn kl_support() {
        for (p, q, y) in [
            (0., 0., 0.),
            (0., 2., 2.),
            (1., 0., f64::INFINITY),
            (-1., 1., f64::INFINITY),
            (2., 2., 0.),
        ] {
            assert_eq!(special::kl_div_f64(p, q), y);
        }
    }
    fn complex() -> CoreIrValue {
        Arc::new(NdArrayValue::from_vec_c64(vec![Complex32::new(1., 1.)]))
    }
    #[track_caller]
    fn complex_error(result: Result<CoreIrValue, CoreIrError>, name: &str) {
        let CoreIrError::Source(e) = result.unwrap_err() else {
            panic!()
        };
        assert_eq!(e.class, SourceErrorClass::ValueError);
        assert_eq!(
            e.message,
            format!("{name} does not support complex-valued inputs.")
        );
    }
    #[test]
    fn beta_complex() {
        complex_error(special::beta(&complex(), &s(2.)), "beta");
    }
    #[test]
    fn betaln_complex() {
        complex_error(special::betaln(&complex(), &s(2.)), "betaln");
    }
    #[test]
    fn entr_complex() {
        complex_error(special::entr(&complex()), "entr");
    }
}

mod statistics_edges {
    use super::*;
    use jax::_src::core::SourceErrorClass::{self, NotImplementedError, ValueError};

    #[test]
    fn rank_methods_preserve_axis_order() {
        let x = array_from_i32(&[2, 3, 1, 3, 2, 2], &[3, 2]).unwrap();
        for (method, ranks) in [
            ("average", [2.5, 2.5, 1., 2.5, 2.5, 1.]),
            ("ordinal", [2., 2., 1., 3., 3., 1.]),
            ("dense", [2., 2., 1., 2., 2., 1.]),
            ("max", [3., 3., 1., 3., 3., 1.]),
            ("min", [2., 2., 1., 2., 2., 1.]),
        ] {
            for axis in [0, -2] {
                let v = stats::rankdata(&x, method, Some(axis)).unwrap();
                let h = Array::from_core(v).unwrap().to_host().unwrap();
                assert_eq!(h.shape(), [3, 2]);
                assert_eq!(
                    h.storage(),
                    &NdArrayStorage::F32(ranks.to_vec()),
                    "{method} {axis}"
                );
            }
        }
    }

    #[test]
    fn rank_nan_only_contaminates_its_lane() {
        let x = array_from_f32(&[1., f32::NAN, 2., 1.], &[2, 2]).unwrap();
        let v = stats::rankdata(&x, "average", Some(-1)).unwrap();
        let h = Array::from_core(v).unwrap().to_host().unwrap();
        let NdArrayStorage::F32(v) = h.storage() else {
            panic!()
        };
        assert!(v[0].is_nan() && v[1].is_nan());
        assert_eq!(&v[2..], &[2., 1.]);
    }
    #[test]
    fn rank_scalar_with_axis() {
        let e = stats::rankdata(&s(4.), "average", Some(0)).unwrap_err();
        assert_eq!(e.source_class(), Some(ValueError));
    }
    #[test]
    fn mode_empty_axis_float_counts() {
        let x = array_from_i32(&[], &[2, 0]).unwrap();
        let m = stats::mode(&x, Some(-1), "propagate", true).unwrap();
        let h = Array::from_core(m.count).unwrap().to_host().unwrap();
        assert_eq!(h.shape(), [2, 1]);
        assert_eq!(h.storage(), &NdArrayStorage::F32(vec![0., 0.]));
    }
    #[test]
    fn mode_nan_is_one_unique_value() {
        let x = array_from_f32(&[1., f32::NAN, f32::NAN], &[3]).unwrap();
        let m = stats::mode(&x, None, "propagate", false).unwrap();
        check(Ok(m.mode), f32::NAN);
        assert_eq!(
            Array::from_core(m.count).unwrap().to_host().unwrap().storage(),
            &NdArrayStorage::I32(vec![2])
        );
    }
    #[test]
    fn mode_nan_tie_prefers_finite_value() {
        let x = array_from_f32(&[f32::NAN, 2., 1.], &[3]).unwrap();
        check(
            Ok(stats::mode(&x, None, "propagate", false).unwrap().mode),
            1.,
        );
    }
    #[test]
    fn mode_all_axes_keepdims() {
        let x = array_from_i32(&[3, 2, 3, 2], &[2, 2]).unwrap();
        let m = stats::mode(&x, None, "propagate", true).unwrap();
        for v in [m.mode, m.count] {
            let h = Array::from_core(v).unwrap().to_host().unwrap();
            assert_eq!(h.shape(), [1, 1]);
            assert_eq!(h.storage(), &NdArrayStorage::I32(vec![2]));
        }
    }
    #[track_caller]
    fn mode_error(policy: &str, kind: SourceErrorClass, message: &str) {
        let Err(CoreIrError::Source(e)) = stats::mode(&s(1.), Some(-2), policy, false) else {
            panic!("expected {message}")
        };
        assert_eq!((e.class, e.message.as_str()), (kind, message));
    }
    #[test]
    fn mode_negative_axis_diagnostic() {
        mode_error(
            "propagate",
            ValueError,
            "axis -2 is out of bounds for array of dimension 1",
        );
    }
    #[test]
    fn mode_invalid_policy_before_axis() {
        mode_error(
            "bad",
            ValueError,
            "Illegal nan_policy value 'bad'; expected one of {'propagate', 'omit', 'raise'}",
        );
    }
    #[test]
    fn mode_unsupported_policy_before_axis() {
        mode_error(
            "omit",
            NotImplementedError,
            "Logic for `nan_policy` of omit is not implemented",
        );
        mode_error(
            "raise",
            NotImplementedError,
            "In order to best JIT compile `mode`, we cannot know whether `x` contains nans. Please check if nans exist in `x` outside of the `mode` function.",
        );
    }
    #[test]
    fn sem_zero_degrees_of_freedom() {
        let x = array_from_f32(&[1., 3.], &[2]).unwrap();
        check(stats::sem(&x, None, 2., "propagate", false), f32::NAN);
    }
    #[test]
    fn sem_omit_zero_degrees_of_freedom() {
        let x = array_from_f32(&[1., f32::NAN, 3.], &[3]).unwrap();
        check(stats::sem(&x, None, 2., "omit", false), f32::NAN);
    }
    #[test]
    fn sem_negative_degrees_of_freedom_constant() {
        let x = array_from_i32(&[1, 1], &[2]).unwrap();
        check(stats::sem(&x, None, 3., "propagate", false), f32::NAN);
    }
    #[test]
    fn sem_all_nan() {
        let x = array_from_f32(&[f32::NAN; 2], &[2]).unwrap();
        check(stats::sem(&x, None, 1., "omit", false), f32::NAN);
    }
}
