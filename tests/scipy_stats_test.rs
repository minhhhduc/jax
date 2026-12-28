//! `jax.scipy.stats.bernoulli` over host arrays.

use std::any::Any;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use jax::_src::core::CoreIrValue;
use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
use jax::_src::{abstract_arrays, dtypes::DtypeConfig};
use jax::scipy::stats::{
    bernoulli, beta, betabinom, binom, cauchy, chi2, dirichlet, expon, gamma, gennorm, geom,
    gumbel_l, gumbel_r, laplace, logistic, multinomial, nbinom, norm, pareto, poisson, t,
    truncnorm, uniform, vonmises, wrapcauchy,
};

#[test]
fn scipy_stats_public_facade_preserves_distribution_modules() {
    let _ = bernoulli::pmf::<jax::Array, jax::Array, jax::Array>;
    let _ = beta::pdf::<jax::Array, jax::Array, jax::Array, jax::Array, jax::Array>;
    let _ = norm::cdf::<jax::Array, jax::Array, jax::Array>;
    let _ = poisson::pmf::<jax::Array, jax::Array, jax::Array>;
}

#[test]
fn scipy_stats_namespace_reexports_core_helpers() {
    let _ = jax::scipy::stats::mode::<jax::Array>;
    let _ = jax::scipy::stats::rankdata::<jax::Array>;
    let _ = jax::scipy::stats::sem::<jax::Array>;
    assert!(std::mem::size_of::<jax::scipy::stats::gaussian_kde>() > 0);
}

fn arr(values: Vec<f32>) -> CoreIrValue {
    Arc::new(NdArrayValue::from_vec_f32(values)) as CoreIrValue
}

fn scalar(value: f32) -> CoreIrValue {
    arr(vec![value])
}

fn int_arr(values: Vec<i32>) -> CoreIrValue {
    let shape = vec![values.len()];
    Arc::new(NdArrayValue::from_storage(shape, NdArrayStorage::I32(values)).unwrap()) as CoreIrValue
}

fn f32_data(value: &CoreIrValue) -> Vec<f32> {
    let host = (&**value as &dyn Any)
        .downcast_ref::<NdArrayValue>()
        .expect("expected NdArrayValue");
    match host.storage() {
        NdArrayStorage::F32(values) => values.clone(),
        other => panic!("expected f32 storage, got {other:?}"),
    }
}

fn close(actual: f32, expected: f32, tolerance: f32) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{actual} != {expected} (tolerance {tolerance})"
    );
}

static DTYPE_CONFIG_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

struct DtypeConfigGuard {
    previous: DtypeConfig,
    _guard: MutexGuard<'static, ()>,
}

impl DtypeConfigGuard {
    fn install(config: DtypeConfig) -> Self {
        let guard = DTYPE_CONFIG_LOCK
            .get_or_init(|| Mutex::new(()))
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let previous = abstract_arrays::dtype_config();
        abstract_arrays::set_dtype_config(config);
        Self {
            previous,
            _guard: guard,
        }
    }
}

impl Drop for DtypeConfigGuard {
    fn drop(&mut self) {
        abstract_arrays::set_dtype_config(self.previous);
    }
}

#[test]
fn logpmf_and_pmf_follow_the_bernoulli_support() {
    let k = arr(vec![0.0, 1.0, 0.5, 2.0]);
    let p = scalar(0.3);
    let loc = scalar(0.0);
    let logpmf = bernoulli::logpmf(&k, &p, &loc).unwrap();
    let values = f32_data(&logpmf);
    assert!((values[0] - 0.7_f32.ln()).abs() < 1e-6);
    assert!((values[1] - 0.3_f32.ln()).abs() < 1e-6);
    assert_eq!(values[2], f32::NEG_INFINITY);
    assert_eq!(values[3], f32::NEG_INFINITY);

    let pmf = f32_data(&bernoulli::pmf(&k, &p, &loc).unwrap());
    assert!((pmf[0] - 0.7).abs() < 1e-6);
    assert!((pmf[1] - 0.3).abs() < 1e-6);
    assert_eq!(pmf[2], 0.0);
    assert_eq!(pmf[3], 0.0);

    // `loc` shifts the support.
    let shifted = bernoulli::logpmf(&arr(vec![1.0, 2.0]), &p, &scalar(1.0)).unwrap();
    let shifted = f32_data(&shifted);
    assert!((shifted[0] - 0.7_f32.ln()).abs() < 1e-6);
    assert!((shifted[1] - 0.3_f32.ln()).abs() < 1e-6);
}

#[test]
fn cdf_and_ppf_cover_bounds_and_invalid_parameters() {
    let k = arr(vec![-0.5, 0.0, 0.5, 1.0, 2.0, f32::NAN]);
    let p = scalar(0.3);
    let cdf = f32_data(&bernoulli::cdf(&k, &p).unwrap());
    assert_eq!(cdf[..5], [0.0, 0.7, 0.7, 1.0, 1.0]);
    assert!(cdf[5].is_nan());

    let invalid = f32_data(&bernoulli::cdf(&arr(vec![0.0]), &scalar(1.5)).unwrap());
    assert!(invalid[0].is_nan());

    let q = arr(vec![0.0, 0.5, 0.69, 0.71, 1.0, 1.5]);
    let ppf = f32_data(&bernoulli::ppf(&q, &p).unwrap());
    assert_eq!(ppf[..5], [0.0, 0.0, 0.0, 1.0, 1.0]);
    assert!(ppf[5].is_nan());
}

#[test]
fn norm_distribution_functions_match_reference_values() {
    let zero = scalar(0.0);
    let one = scalar(1.0);
    let pdf = f32_data(&norm::pdf(&zero, &zero, &one).unwrap())[0];
    let expected = 1.0 / std::f32::consts::TAU.sqrt();
    close(pdf, expected, 1e-6);
    let logpdf = f32_data(&norm::logpdf(&zero, &zero, &one).unwrap())[0];
    close(logpdf, expected.ln(), 1e-6);

    let x = arr(vec![0.0, 1.96]);
    let cdf = f32_data(&norm::cdf(&x, &zero, &one).unwrap());
    close(cdf[0], 0.5, 1e-6);
    close(cdf[1], 0.975_002_1, 1e-6);

    let ppf = f32_data(&norm::ppf(&scalar(0.975), &zero, &one).unwrap())[0];
    close(ppf, 1.959_964, 1e-4);

    let sf = f32_data(&norm::sf(&arr(vec![1.96]), &zero, &one).unwrap())[0];
    close(sf, 0.024_997_9, 1e-6);
    let logsf = f32_data(&norm::logsf(&arr(vec![1.96]), &zero, &one).unwrap())[0];
    close(logsf, 0.024_997_9_f32.ln(), 1e-5);
    let isf = f32_data(&norm::isf(&scalar(0.025), &zero, &one).unwrap())[0];
    close(isf, 1.959_964, 1e-4);

    // log_ndtr keeps extreme tail values finite.
    let tail = f32_data(&norm::logcdf(&scalar(-10.0), &zero, &one).unwrap())[0];
    assert!(tail.is_finite() && tail < -40.0, "tail was {tail}");
}

#[test]
fn scipy_stats_promotes_integer_distribution_inputs() {
    let _config_guard = DtypeConfigGuard::install(DtypeConfig::default());
    let integer_x =
        Arc::new(NdArrayValue::from_storage(vec![2], NdArrayStorage::I32(vec![0, 1])).unwrap())
            as CoreIrValue;
    let integer_zero =
        Arc::new(NdArrayValue::from_storage(vec![1], NdArrayStorage::I32(vec![0])).unwrap())
            as CoreIrValue;
    let integer_one = Arc::new(NdArrayValue::from_storage(vec![1], NdArrayStorage::I32(vec![1])).unwrap())
        as CoreIrValue;

    let normal = norm::logpdf(&integer_x, &integer_zero, &integer_one).unwrap();
    let normal = (&*normal as &dyn Any).downcast_ref::<NdArrayValue>().unwrap();
    assert!(matches!(normal.storage(), NdArrayStorage::F32(_)));

    let bernoulli = bernoulli::logpmf(&integer_x, &integer_one, &integer_zero).unwrap();
    let bernoulli = (&*bernoulli as &dyn Any)
        .downcast_ref::<NdArrayValue>()
        .unwrap();
    assert!(matches!(bernoulli.storage(), NdArrayStorage::F32(_)));

    let cauchy_ppf = cauchy::ppf(&scalar(0.5), &scalar(2.0), &scalar(3.0)).unwrap();
    close(f32_data(&cauchy_ppf)[0], 2.0, 1e-6);
    let cauchy_isf = cauchy::isf(&scalar(0.5), &scalar(2.0), &scalar(3.0)).unwrap();
    close(f32_data(&cauchy_isf)[0], 2.0, 1e-6);

    let beta = beta::logpdf(
        &integer_x,
        &integer_one,
        &integer_one,
        &integer_zero,
        &integer_one,
    )
    .unwrap();
    assert!(matches!(
        (&*beta as &dyn Any)
            .downcast_ref::<NdArrayValue>()
            .unwrap()
            .storage(),
        NdArrayStorage::F32(_)
    ));
    let chi2 = chi2::logpdf(&integer_x, &integer_one, &integer_zero, &integer_one).unwrap();
    assert!(matches!(
        (&*chi2 as &dyn Any)
            .downcast_ref::<NdArrayValue>()
            .unwrap()
            .storage(),
        NdArrayStorage::F32(_)
    ));
    let gamma = gamma::logpdf(&integer_x, &integer_one, &integer_zero, &integer_one).unwrap();
    assert!(matches!(
        (&*gamma as &dyn Any)
            .downcast_ref::<NdArrayValue>()
            .unwrap()
            .storage(),
        NdArrayStorage::F32(_)
    ));
    let gennorm = gennorm::logpdf(&integer_x, &integer_one).unwrap();
    assert!(matches!(
        (&*gennorm as &dyn Any)
            .downcast_ref::<NdArrayValue>()
            .unwrap()
            .storage(),
        NdArrayStorage::F32(_)
    ));

    let binom = binom::logpmf(&integer_x, &integer_one, &integer_one, &integer_zero).unwrap();
    assert!(matches!(
        (&*binom as &dyn Any)
            .downcast_ref::<NdArrayValue>()
            .unwrap()
            .storage(),
        NdArrayStorage::F32(_)
    ));
    let betabinom = betabinom::logpmf(
        &integer_x,
        &integer_one,
        &integer_one,
        &integer_one,
        &integer_zero,
    )
    .unwrap();
    assert!(matches!(
        (&*betabinom as &dyn Any)
            .downcast_ref::<NdArrayValue>()
            .unwrap()
            .storage(),
        NdArrayStorage::F32(_)
    ));
    let geom = geom::logpmf(&integer_x, &integer_one, &integer_zero).unwrap();
    assert!(matches!(
        (&*geom as &dyn Any)
            .downcast_ref::<NdArrayValue>()
            .unwrap()
            .storage(),
        NdArrayStorage::F32(_)
    ));
    let nbinom = nbinom::logpmf(&integer_x, &integer_one, &integer_one, &integer_zero).unwrap();
    assert!(matches!(
        (&*nbinom as &dyn Any)
            .downcast_ref::<NdArrayValue>()
            .unwrap()
            .storage(),
        NdArrayStorage::F32(_)
    ));
    let poisson = poisson::logpmf(&integer_x, &integer_one, &integer_zero).unwrap();
    assert!(matches!(
        (&*poisson as &dyn Any)
            .downcast_ref::<NdArrayValue>()
            .unwrap()
            .storage(),
        NdArrayStorage::F32(_)
    ));

    let entropy =
        poisson::entropy(&arr(vec![1.0, 10.0, 100.0]), &arr(vec![0.0, 1.0, 2.0])).unwrap();
    let entropy = f32_data(&entropy);
    close(entropy[0], 1.304_842, 1e-4);
    close(entropy[1], 2.561_409, 1e-4);
    close(entropy[2], 3.720_690, 1e-4);

    let zero_entropy = f32_data(&poisson::entropy(&integer_zero, &integer_zero).unwrap());
    assert_eq!(zero_entropy, [0.0]);

    let pareto = pareto::logpdf(&integer_x, &integer_one, &integer_zero, &integer_one).unwrap();
    assert!(matches!(
        (&*pareto as &dyn Any)
            .downcast_ref::<NdArrayValue>()
            .unwrap()
            .storage(),
        NdArrayStorage::F32(_)
    ));

    let gumbel_l = gumbel_l::logpdf(&integer_x, &integer_zero, &integer_one).unwrap();
    assert!(matches!(
        (&*gumbel_l as &dyn Any)
            .downcast_ref::<NdArrayValue>()
            .unwrap()
            .storage(),
        NdArrayStorage::F32(_)
    ));
    let gumbel_r = gumbel_r::logpdf(&integer_x, &integer_zero, &integer_one).unwrap();
    assert!(matches!(
        (&*gumbel_r as &dyn Any)
            .downcast_ref::<NdArrayValue>()
            .unwrap()
            .storage(),
        NdArrayStorage::F32(_)
    ));

    let integer_alpha =
        Arc::new(NdArrayValue::from_storage(vec![2], NdArrayStorage::I32(vec![1, 1])).unwrap())
            as CoreIrValue;
    let dirichlet = dirichlet::logpdf(&integer_x, &integer_alpha).unwrap();
    assert!(matches!(
        (&*dirichlet as &dyn Any)
            .downcast_ref::<NdArrayValue>()
            .unwrap()
            .storage(),
        NdArrayStorage::F32(_)
    ));

    let truncnorm = truncnorm::logpdf(
        &integer_x,
        &integer_zero,
        &integer_one,
        &integer_zero,
        &integer_one,
    )
    .unwrap();
    assert!(matches!(
        (&*truncnorm as &dyn Any)
            .downcast_ref::<NdArrayValue>()
            .unwrap()
            .storage(),
        NdArrayStorage::F32(_)
    ));

    let vonmises = vonmises::logpdf(&integer_x, &integer_one).unwrap();
    assert!(matches!(
        (&*vonmises as &dyn Any)
            .downcast_ref::<NdArrayValue>()
            .unwrap()
            .storage(),
        NdArrayStorage::F32(_)
    ));
    let wrapcauchy = wrapcauchy::logpdf(&integer_x, &integer_one).unwrap();
    assert!(matches!(
        (&*wrapcauchy as &dyn Any)
            .downcast_ref::<NdArrayValue>()
            .unwrap()
            .storage(),
        NdArrayStorage::F32(_)
    ));

    let multinomial = multinomial::logpmf(
        &int_arr(vec![2, 1]),
        &int_arr(vec![3]),
        &arr(vec![0.5, 0.5]),
    )
    .unwrap();
    assert!(matches!(
        (&*multinomial as &dyn Any)
            .downcast_ref::<NdArrayValue>()
            .unwrap()
            .storage(),
        NdArrayStorage::F32(_)
    ));
    let invalid_multinomial = multinomial::logpmf(
        &arr(vec![2.0, 1.0]),
        &int_arr(vec![3]),
        &arr(vec![0.5, 0.5]),
    )
    .unwrap_err();
    assert_eq!(
        invalid_multinomial.source_class(),
        Some(jax::_src::core::SourceErrorClass::ValueError)
    );

    let t = t::logpdf(&integer_x, &integer_one, &integer_zero, &integer_one).unwrap();
    assert!(matches!(
        (&*t as &dyn Any)
            .downcast_ref::<NdArrayValue>()
            .unwrap()
            .storage(),
        NdArrayStorage::F32(_)
    ));
}

#[test]
fn expon_distribution_functions_match_reference_values() {
    let zero = scalar(0.0);
    let one = scalar(1.0);
    let x = arr(vec![1.0, -1.0]);

    let logpdf = f32_data(&expon::logpdf(&x, &zero, &one).unwrap());
    close(logpdf[0], -1.0, 1e-6);
    assert_eq!(logpdf[1], f32::NEG_INFINITY);
    let pdf = f32_data(&expon::pdf(&x, &zero, &one).unwrap());
    close(pdf[0], (-1.0_f32).exp(), 1e-6);
    assert_eq!(pdf[1], 0.0);

    let cdf = f32_data(&expon::cdf(&x, &zero, &one).unwrap());
    close(cdf[0], 1.0 - (-1.0_f32).exp(), 1e-6);
    assert_eq!(cdf[1], 0.0);
    let logcdf = f32_data(&expon::logcdf(&x, &zero, &one).unwrap());
    close(logcdf[0], (1.0 - (-1.0_f32).exp()).ln(), 1e-6);
    assert_eq!(logcdf[1], f32::NEG_INFINITY);

    let sf = f32_data(&expon::sf(&x, &zero, &one).unwrap());
    close(sf[0], (-1.0_f32).exp(), 1e-6);
    assert_eq!(sf[1], 1.0);
    let logsf = f32_data(&expon::logsf(&x, &zero, &one).unwrap());
    close(logsf[0], -1.0, 1e-6);
    assert_eq!(logsf[1], 0.0);

    let ppf = f32_data(&expon::ppf(&scalar(0.5), &zero, &one).unwrap())[0];
    close(ppf, 2.0_f32.ln(), 1e-6);
    let invalid = f32_data(&expon::ppf(&arr(vec![-0.1, 1.5, f32::NAN]), &zero, &one).unwrap());
    assert!(invalid.iter().all(|value| value.is_nan()));

    // Non-default loc/scale shift and stretch the distribution.
    let shifted = f32_data(&expon::cdf(&arr(vec![2.0]), &scalar(2.0), &scalar(3.0)).unwrap())[0];
    close(shifted, 0.0, 1e-7);
    let stretched = f32_data(&expon::ppf(&scalar(0.5), &scalar(2.0), &scalar(3.0)).unwrap())[0];
    close(stretched, 2.0 + 3.0 * 2.0_f32.ln(), 1e-4);
}

#[test]
fn nn_log1mexp_uses_the_stable_branches() {
    use jax::_src::nn::functions::log1mexp;
    let values = arr(vec![1.0, 0.1, 50.0]);
    let out = f32_data(&log1mexp(&values).unwrap());
    close(out[0], (1.0 - (-1.0_f32).exp()).ln(), 1e-6);
    close(out[1], (1.0 - (-0.1_f32).exp()).ln(), 1e-6);
    // Large x: log1p(-exp(-x)) stays finite and close to -exp(-x).
    assert!(out[2].is_finite());
    close(out[2], -(-50.0_f32).exp(), 1e-7);
}

#[test]
fn binom_pmf_matches_reference_values() {
    let n = scalar(5.0);
    let p = scalar(0.5);
    let loc = scalar(0.0);
    let k = arr(vec![0.0, 2.0, 5.0, 5.5, 6.0, -1.0]);
    let pmf = f32_data(&binom::pmf(&k, &n, &p, &loc).unwrap());
    close(pmf[0], 1.0 / 32.0, 1e-6);
    close(pmf[1], 10.0 / 32.0, 1e-6);
    close(pmf[2], 1.0 / 32.0, 1e-6);
    assert_eq!(pmf[3], 0.0);
    assert_eq!(pmf[4], 0.0);
    assert_eq!(pmf[5], 0.0);

    let logpmf = f32_data(&binom::logpmf(&k, &n, &p, &loc).unwrap());
    close(logpmf[1], (10.0_f32 / 32.0).ln(), 1e-6);
    assert_eq!(logpmf[3], f32::NEG_INFINITY);

    // loc shifts the support.
    let shifted = f32_data(&binom::pmf(&arr(vec![3.0, 0.0]), &n, &p, &scalar(1.0)).unwrap());
    close(shifted[0], 10.0 / 32.0, 1e-6);
    assert_eq!(shifted[1], 0.0);

    // n == 0, k == 0 has unit mass.
    let degenerate = f32_data(&binom::pmf(&arr(vec![0.0]), &scalar(0.0), &p, &loc).unwrap());
    close(degenerate[0], 1.0, 1e-6);
}

#[test]
fn beta_distribution_matches_reference_values() {
    let a = scalar(2.0);
    let b = scalar(2.0);
    let zero = scalar(0.0);
    let one = scalar(1.0);
    let x = arr(vec![0.5, -0.5, 1.5]);

    let pdf = f32_data(&beta::pdf(&x, &a, &b, &zero, &one).unwrap());
    close(pdf[0], 1.5, 1e-5);
    assert_eq!(pdf[1], 0.0);
    assert_eq!(pdf[2], 0.0);
    let logpdf = f32_data(&beta::logpdf(&x, &a, &b, &zero, &one).unwrap());
    close(logpdf[0], 1.5_f32.ln(), 1e-5);
    assert_eq!(logpdf[1], f32::NEG_INFINITY);

    let cdf = f32_data(&beta::cdf(&x, &a, &b, &zero, &one).unwrap());
    close(cdf[0], 0.5, 1e-5);
    let sf = f32_data(&beta::sf(&x, &a, &b, &zero, &one).unwrap());
    close(sf[0], 0.5, 1e-5);
    let logcdf = f32_data(&beta::logcdf(&x, &a, &b, &zero, &one).unwrap());
    close(logcdf[0], 0.5_f32.ln(), 1e-5);
    let logsf = f32_data(&beta::logsf(&x, &a, &b, &zero, &one).unwrap());
    close(logsf[0], 0.5_f32.ln(), 1e-5);

    // Non-positive shape parameters produce NaN.
    let invalid = f32_data(&beta::logpdf(&arr(vec![0.5]), &zero, &b, &zero, &one).unwrap());
    assert!(invalid[0].is_nan());

    // loc/scale shift and stretch the support.
    let shifted =
        f32_data(&beta::cdf(&arr(vec![2.0]), &a, &b, &scalar(1.0), &scalar(2.0)).unwrap());
    close(shifted[0], 0.5, 1e-5);
}

#[test]
fn poisson_pmf_and_cdf_match_reference_values() {
    let mu = scalar(1.0);
    let loc = scalar(0.0);
    let k = arr(vec![0.0, 1.0, 2.0, 1.5, -1.0]);
    let pmf = f32_data(&poisson::pmf(&k, &mu, &loc).unwrap());
    close(pmf[0], (-1.0_f32).exp(), 1e-6);
    close(pmf[1], (-1.0_f32).exp(), 1e-6);
    close(pmf[2], (-1.0_f32).exp() / 2.0, 1e-6);
    assert_eq!(pmf[3], 0.0);
    assert_eq!(pmf[4], 0.0);

    let logpmf = f32_data(&poisson::logpmf(&k, &mu, &loc).unwrap());
    close(logpmf[2], ((-1.0_f32).exp() / 2.0).ln(), 1e-6);
    assert_eq!(logpmf[3], f32::NEG_INFINITY);

    let cdf = f32_data(&poisson::cdf(&arr(vec![0.0, 1.0, 2.0, -1.0]), &mu, &loc).unwrap());
    close(cdf[0], (-1.0_f32).exp(), 1e-5);
    close(cdf[1], 2.0 * (-1.0_f32).exp(), 1e-5);
    close(cdf[2], 0.919_698_6, 1e-5);
    assert_eq!(cdf[3], 0.0);

    // loc shifts the support.
    let shifted = f32_data(&poisson::pmf(&arr(vec![3.0, 0.0]), &mu, &scalar(1.0)).unwrap());
    close(shifted[0], (-1.0_f32).exp() / 2.0, 1e-6);
    assert_eq!(shifted[1], 0.0);
}

#[test]
fn gamma_distribution_matches_exponential_reference() {
    let a = scalar(1.0);
    let loc = scalar(0.0);
    let scale = scalar(1.0);
    let x = arr(vec![1.0, -1.0]);

    let logpdf = f32_data(&gamma::logpdf(&x, &a, &loc, &scale).unwrap());
    close(logpdf[0], -1.0, 1e-5);
    assert_eq!(logpdf[1], f32::NEG_INFINITY);
    let pdf = f32_data(&gamma::pdf(&x, &a, &loc, &scale).unwrap());
    close(pdf[0], (-1.0_f32).exp(), 1e-5);
    assert_eq!(pdf[1], 0.0);

    let cdf = f32_data(&gamma::cdf(&x, &a, &loc, &scale).unwrap());
    close(cdf[0], 1.0 - (-1.0_f32).exp(), 1e-5);
    assert_eq!(cdf[1], 0.0);
    let logcdf = f32_data(&gamma::logcdf(&x, &a, &loc, &scale).unwrap());
    close(logcdf[0], (1.0 - (-1.0_f32).exp()).ln(), 1e-5);

    let sf = f32_data(&gamma::sf(&x, &a, &loc, &scale).unwrap());
    close(sf[0], (-1.0_f32).exp(), 1e-5);
    assert_eq!(sf[1], 1.0);
    let logsf = f32_data(&gamma::logsf(&x, &a, &loc, &scale).unwrap());
    close(logsf[0], -1.0, 1e-5);

    // A general shape parameter: Gamma(2, 1) pdf at x = 1 is e^-1.
    let two = scalar(2.0);
    let shaped = f32_data(&gamma::pdf(&arr(vec![1.0]), &two, &loc, &scale).unwrap())[0];
    close(shaped, (-1.0_f32).exp(), 1e-5);
}

#[test]
fn cauchy_distribution_matches_reference_values() {
    let zero = scalar(0.0);
    let one = scalar(1.0);
    let pdf = f32_data(&cauchy::pdf(&zero, &zero, &one).unwrap())[0];
    close(pdf, 1.0 / std::f32::consts::PI, 1e-6);
    let logpdf = f32_data(&cauchy::logpdf(&zero, &zero, &one).unwrap())[0];
    close(logpdf, -(std::f32::consts::PI).ln(), 1e-6);

    let x = arr(vec![0.0, 1.0]);
    let cdf = f32_data(&cauchy::cdf(&x, &zero, &one).unwrap());
    close(cdf[0], 0.5, 1e-6);
    close(cdf[1], 0.75, 1e-5);
    let sf = f32_data(&cauchy::sf(&x, &zero, &one).unwrap());
    close(sf[0], 0.5, 1e-6);
    close(sf[1], 0.25, 1e-5);
    let logcdf = f32_data(&cauchy::logcdf(&x, &zero, &one).unwrap());
    close(logcdf[1], 0.75_f32.ln(), 1e-5);
    let logsf = f32_data(&cauchy::logsf(&x, &zero, &one).unwrap());
    close(logsf[1], 0.25_f32.ln(), 1e-5);

    // loc/scale shift and stretch the distribution.
    let shifted = f32_data(&cauchy::cdf(&arr(vec![3.0]), &scalar(1.0), &scalar(2.0)).unwrap())[0];
    close(shifted, 0.75, 1e-5);
}

#[test]
fn chi2_distribution_matches_reference_values() {
    let df = scalar(2.0);
    let loc = scalar(0.0);
    let scale = scalar(1.0);
    let x = arr(vec![2.0, -1.0]);

    // chi2(df=2) is exponential with rate 1/2.
    let pdf = f32_data(&chi2::pdf(&x, &df, &loc, &scale).unwrap());
    let expected_pdf = 0.5 * (-1.0_f32).exp();
    close(pdf[0], expected_pdf, 1e-6);
    assert_eq!(pdf[1], 0.0);
    let logpdf = f32_data(&chi2::logpdf(&x, &df, &loc, &scale).unwrap());
    close(logpdf[0], expected_pdf.ln(), 1e-5);
    assert_eq!(logpdf[1], f32::NEG_INFINITY);

    let cdf = f32_data(&chi2::cdf(&x, &df, &loc, &scale).unwrap());
    close(cdf[0], 1.0 - (-1.0_f32).exp(), 1e-5);
    assert_eq!(cdf[1], 0.0);
    let logcdf = f32_data(&chi2::logcdf(&x, &df, &loc, &scale).unwrap());
    close(logcdf[0], (1.0 - (-1.0_f32).exp()).ln(), 1e-5);

    let sf = f32_data(&chi2::sf(&x, &df, &loc, &scale).unwrap());
    close(sf[0], (-1.0_f32).exp(), 1e-5);
    assert_eq!(sf[1], 1.0);
    let logsf = f32_data(&chi2::logsf(&x, &df, &loc, &scale).unwrap());
    close(logsf[0], -1.0, 1e-5);

    // loc/scale shift and stretch the distribution.
    let shifted =
        f32_data(&chi2::cdf(&arr(vec![4.0]), &df, &scalar(2.0), &scalar(1.0)).unwrap())[0];
    close(shifted, 1.0 - (-1.0_f32).exp(), 1e-5);
}

#[test]
fn t_distribution_matches_reference_values() {
    let zero = scalar(0.0);
    let one = scalar(1.0);

    // df=1 is the standard Cauchy distribution.
    let cauchy_pdf = f32_data(&t::pdf(&zero, &one, &zero, &one).unwrap())[0];
    close(cauchy_pdf, 1.0 / std::f32::consts::PI, 1e-6);
    let cauchy_logpdf = f32_data(&t::logpdf(&zero, &one, &zero, &one).unwrap())[0];
    close(cauchy_logpdf, -(std::f32::consts::PI).ln(), 1e-6);

    // df=2 at x=0: 1 / (2 * sqrt(2)).
    let two = scalar(2.0);
    let df2_pdf = f32_data(&t::pdf(&zero, &two, &zero, &one).unwrap())[0];
    close(df2_pdf, 1.0 / (2.0 * 2.0_f32.sqrt()), 1e-6);

    // Off-center evaluation and scaling.
    let scaled = f32_data(&t::pdf(&arr(vec![2.0]), &two, &scalar(1.0), &scalar(2.0)).unwrap())[0];
    // pdf_t((x-loc)/scale; df) / scale.
    let expected =
        (1.0 / (2.0 * 2.0_f32.sqrt())) * (1.0 + (0.5_f32).powi(2) / 2.0).powf(-1.5) / 2.0;
    close(scaled, expected, 1e-6);

    // Out-of-support is not clamped for the density: it decays but stays finite.
    let far = f32_data(&t::pdf(&arr(vec![1.0e6]), &two, &zero, &one).unwrap())[0];
    assert!(far > 0.0 && far.is_finite());
}

#[test]
fn uniform_distribution_matches_reference_values() {
    let loc = scalar(0.0);
    let scale = scalar(1.0);
    let x = arr(vec![0.5, -2.0, 2.0, f32::NAN]);

    let logpdf = f32_data(&uniform::logpdf(&x, &loc, &scale).unwrap());
    close(logpdf[0], 0.0, 1e-7);
    assert_eq!(logpdf[1], f32::NEG_INFINITY);
    assert_eq!(logpdf[2], f32::NEG_INFINITY);
    assert!(logpdf[3].is_nan());
    let pdf = f32_data(&uniform::pdf(&x, &loc, &scale).unwrap());
    close(pdf[0], 1.0, 1e-6);

    let cdf = f32_data(&uniform::cdf(&x, &loc, &scale).unwrap());
    close(cdf[0], 0.5, 1e-7);
    assert_eq!(cdf[1], 0.0);
    assert_eq!(cdf[2], 1.0);
    assert!(cdf[3].is_nan(), "clip must propagate NaN");

    let ppf = f32_data(&uniform::ppf(&arr(vec![0.25, -0.1, 1.5, f32::NAN]), &loc, &scale).unwrap());
    close(ppf[0], 0.25, 1e-7);
    assert!(ppf[1].is_nan());
    assert!(ppf[2].is_nan());
    assert!(ppf[3].is_nan());

    // loc/scale shift and stretch the support.
    let shifted = f32_data(&uniform::cdf(&arr(vec![3.0]), &scalar(1.0), &scalar(2.0)).unwrap())[0];
    close(shifted, 1.0, 1e-7);
}

#[test]
fn laplace_distribution_matches_reference_values() {
    let zero = scalar(0.0);
    let one = scalar(1.0);
    let x = arr(vec![0.0, 1.0, -1.0]);

    let logpdf = f32_data(&laplace::logpdf(&x, &zero, &one).unwrap());
    close(logpdf[0], -(2.0_f32).ln(), 1e-6);
    close(logpdf[1], -1.0 - (2.0_f32).ln(), 1e-6);
    close(logpdf[2], -1.0 - (2.0_f32).ln(), 1e-6);
    let pdf = f32_data(&laplace::pdf(&x, &zero, &one).unwrap());
    close(pdf[0], 0.5, 1e-6);
    close(pdf[1], 0.5 * (-1.0_f32).exp(), 1e-6);

    let cdf = f32_data(&laplace::cdf(&x, &zero, &one).unwrap());
    close(cdf[0], 0.5, 1e-6);
    close(cdf[1], 1.0 - 0.5 * (-1.0_f32).exp(), 1e-6);
    close(cdf[2], 0.5 * (-1.0_f32).exp(), 1e-6);

    // loc/scale shift and stretch the distribution.
    let shifted = f32_data(&laplace::cdf(&arr(vec![2.0]), &scalar(1.0), &scalar(2.0)).unwrap())[0];
    close(shifted, 1.0 - 0.5 * (-0.5_f32).exp(), 1e-6);
}

#[test]
fn logistic_distribution_matches_reference_values() {
    let _config_guard = DtypeConfigGuard::install(DtypeConfig::default());
    let loc = scalar(0.0);
    let scale = scalar(1.0);
    let x = arr(vec![0.0, 1.0]);

    let logpdf = f32_data(&logistic::logpdf(&x, &loc, &scale).unwrap());
    close(logpdf[0], -(4.0_f32).ln(), 1e-6);
    let pdf = f32_data(&logistic::pdf(&x, &loc, &scale).unwrap());
    close(pdf[0], 0.25, 1e-6);
    close(pdf[1], 0.196_611_7, 1e-6);

    let cdf = f32_data(&logistic::cdf(&x, &loc, &scale).unwrap());
    close(cdf[0], 0.5, 1e-6);
    close(cdf[1], 0.731_058_6, 1e-6);
    let sf = f32_data(&logistic::sf(&x, &loc, &scale).unwrap());
    close(sf[0], 0.5, 1e-6);
    close(sf[1], 0.268_941_4, 1e-6);

    let ppf = f32_data(&logistic::ppf(&scalar(0.5), &loc, &scale).unwrap())[0];
    close(ppf, 0.0, 1e-6);
    let isf = f32_data(&logistic::isf(&scalar(0.5), &loc, &scale).unwrap())[0];
    close(isf, 0.0, 1e-6);

    // loc/scale shift and stretch the distribution.
    let shifted = f32_data(&logistic::ppf(&scalar(0.5), &scalar(2.0), &scalar(3.0)).unwrap())[0];
    close(shifted, 2.0, 1e-6);
    let stretched =
        f32_data(&logistic::cdf(&arr(vec![2.0]), &scalar(1.0), &scalar(2.0)).unwrap())[0];
    // (2 - 1) / 2 = 0.5, so the CDF is sigmoid(0.5).
    close(stretched, 0.622_459_35, 1e-6);
}

#[test]
fn logistic_promotes_integer_inputs_and_preserves_f64_edges() {
    let _config_guard = DtypeConfigGuard::install(DtypeConfig {
        enable_x64: true,
        ..DtypeConfig::default()
    });
    let integer_x =
        Arc::new(NdArrayValue::from_storage(vec![2], NdArrayStorage::I32(vec![-100, 100])).unwrap())
            as CoreIrValue;
    let integer_zero =
        Arc::new(NdArrayValue::scalar(jax::_src::ndarray_host::NdArrayScalar::I64(0)).unwrap())
            as CoreIrValue;
    let integer_one =
        Arc::new(NdArrayValue::scalar(jax::_src::ndarray_host::NdArrayScalar::I64(1)).unwrap())
            as CoreIrValue;
    let integer_cdf = logistic::cdf(&integer_x, &integer_zero, &integer_one).unwrap();
    let integer_host = (&*integer_cdf as &dyn Any)
        .downcast_ref::<NdArrayValue>()
        .unwrap();
    assert_eq!(integer_host.dtype(), jax::_src::dtypes::DType::Float64);
    match integer_host.storage() {
        NdArrayStorage::F64(values) => {
            assert!(values[0] < 1e-30);
            assert!((1.0 - values[1]) < 1e-30);
        }
        other => panic!("expected promoted f64 output, got {other:?}"),
    }

    let edges = Arc::new(
        NdArrayValue::from_storage(
            vec![5],
            NdArrayStorage::F64(vec![f64::NEG_INFINITY, -1.0, 0.0, f64::INFINITY, f64::NAN]),
        )
        .unwrap(),
    ) as CoreIrValue;
    let two = Arc::new(NdArrayValue::scalar(jax::_src::ndarray_host::NdArrayScalar::F64(2.0)).unwrap())
        as CoreIrValue;
    let cdf = logistic::cdf(&edges, &integer_zero, &two).unwrap();
    let sf = logistic::sf(&edges, &integer_zero, &two).unwrap();
    let cdf = (&*cdf as &dyn Any).downcast_ref::<NdArrayValue>().unwrap();
    let sf = (&*sf as &dyn Any).downcast_ref::<NdArrayValue>().unwrap();
    assert!(matches!(cdf.storage(), NdArrayStorage::F64(_)));
    match (cdf.storage(), sf.storage()) {
        (NdArrayStorage::F64(cdf), NdArrayStorage::F64(sf)) => {
            assert_eq!(cdf[0], 0.0);
            assert_eq!(cdf[3], 1.0);
            assert!(cdf[4].is_nan() && sf[4].is_nan());
            assert!((cdf[1] - 0.3775406688).abs() < 1e-7, "cdf={}", cdf[1]);
            assert!((sf[1] - 0.6224593312).abs() < 1e-7, "sf={}", sf[1]);
        }
        _ => unreachable!(),
    }

    let q = Arc::new(
        NdArrayValue::from_storage(
            vec![5],
            NdArrayStorage::F64(vec![0.0, 0.5, 1.0, -0.1, f64::NAN]),
        )
        .unwrap(),
    ) as CoreIrValue;
    let ppf = logistic::ppf(&q, &integer_zero, &two).unwrap();
    let ppf = (&*ppf as &dyn Any).downcast_ref::<NdArrayValue>().unwrap();
    match ppf.storage() {
        NdArrayStorage::F64(values) => {
            assert_eq!(values[0], f64::NEG_INFINITY);
            assert_eq!(values[2], f64::INFINITY);
            assert!(values[3].is_nan() && values[4].is_nan());
        }
        _ => unreachable!(),
    }
}

#[test]
fn logistic_function_like_macros_share_the_public_functions() {
    let _config_guard = DtypeConfigGuard::install(DtypeConfig::default());
    let x = scalar(1.0);
    let loc = scalar(0.0);
    let scale = scalar(1.0);
    let direct = f32_data(&logistic::cdf(&x, &loc, &scale).unwrap());
    let bang = f32_data(
        &jax::macros::scipy::stats::logistic::cdf!(x.clone(), loc.clone(), scale.clone()).unwrap(),
    );
    assert_eq!(direct, bang);
    let one_arg = jax::macros::scipy::stats::logistic::cdf!(x.clone()).unwrap();
    let default_loc = jax::_src::scipy::stats::logistic::default_integer(0);
    let default_scale = jax::_src::scipy::stats::logistic::default_integer(1);
    assert!((&*default_loc as &dyn Any).downcast_ref::<i64>().is_some());
    let expected = logistic::cdf(&x, &default_loc, &default_scale).unwrap();
    assert_eq!(f32_data(&one_arg), f32_data(&expected));
    let two_arg = jax::macros::scipy::stats::logistic::cdf!(x.clone(), loc.clone()).unwrap();
    let expected = logistic::cdf(&x, &loc, &default_scale).unwrap();
    assert_eq!(f32_data(&two_arg), f32_data(&expected));
    let logaddexp = jax::macros::numpy::logaddexp!(x.clone(), loc.clone()).unwrap();
    let expected = jax::numpy::logaddexp(&x, &loc).unwrap();
    assert_eq!(f32_data(&logaddexp), f32_data(&expected));
    let expit = jax::macros::scipy::special::expit!(x.clone()).unwrap();
    let expected = jax::scipy::special::expit(&x).unwrap();
    assert_eq!(f32_data(&expit), f32_data(&expected));
    let integer = Arc::new(NdArrayValue::scalar(jax::_src::ndarray_host::NdArrayScalar::I64(1)).unwrap())
        as CoreIrValue;
    let promoted = jax::numpy::logaddexp(&integer, &integer).unwrap();
    let promoted = (&*promoted as &dyn Any)
        .downcast_ref::<NdArrayValue>()
        .unwrap();
    assert!(matches!(promoted.storage(), NdArrayStorage::F32(_)));
}

#[test]
fn logistic_reads_live_dtype_config_and_strict_promotion() {
    let x = Arc::new(NdArrayValue::from_storage(vec![1], NdArrayStorage::I64(vec![0])).unwrap())
        as CoreIrValue;
    let _config_guard = DtypeConfigGuard::install(DtypeConfig::default());
    let base = _config_guard.previous;
    abstract_arrays::set_dtype_config(DtypeConfig {
        enable_x64: false,
        ..base
    });
    let value = jax::macros::scipy::stats::logistic::cdf!(x.clone()).unwrap();
    let host = (&*value as &dyn Any).downcast_ref::<NdArrayValue>().unwrap();
    assert!(matches!(host.storage(), NdArrayStorage::F32(_)));

    abstract_arrays::set_dtype_config(DtypeConfig {
        enable_x64: true,
        ..base
    });
    let value = jax::macros::scipy::stats::logistic::cdf!(x.clone()).unwrap();
    let host = (&*value as &dyn Any).downcast_ref::<NdArrayValue>().unwrap();
    assert!(matches!(host.storage(), NdArrayStorage::F64(_)));

    let float = arr(vec![0.0]);
    let integer = Arc::new(NdArrayValue::from_storage(vec![1], NdArrayStorage::I32(vec![0])).unwrap())
        as CoreIrValue;
    abstract_arrays::set_dtype_config(DtypeConfig {
        numpy_dtype_promotion: jax::_src::dtypes::NumpyDtypePromotion::Strict,
        ..DtypeConfig::default()
    });
    let float_x = arr(vec![0.0]);
    let float_loc = arr(vec![0.0]);
    assert!(jax::macros::scipy::stats::logistic::cdf!(float_x.clone()).is_ok());
    assert!(jax::macros::scipy::stats::logistic::cdf!(float_x.clone(), float_loc.clone()).is_ok());
    let expected = "Input dtypes ('float32', 'int32', 'float32') have no available implicit dtype promotion path when jax_numpy_dtype_promotion=strict. Try explicitly casting inputs to the desired output type, or set jax_numpy_dtype_promotion=standard.";
    let error = logistic::cdf(&float, &integer, &float).unwrap_err();
    assert_eq!(
        error.source_class(),
        Some(jax::_src::core::SourceErrorClass::TypeError)
    );
    assert_eq!(error.to_string(), expected);
    let expected = "Input dtypes ('float32', 'int32') have no available implicit dtype promotion path when jax_numpy_dtype_promotion=strict. Try explicitly casting inputs to the desired output type, or set jax_numpy_dtype_promotion=standard.";
    let error = jax::numpy::logaddexp(&float, &integer).unwrap_err();
    assert_eq!(
        error.source_class(),
        Some(jax::_src::core::SourceErrorClass::TypeError)
    );
    assert_eq!(error.to_string(), expected);
    drop(_config_guard);
    assert_eq!(abstract_arrays::dtype_config(), base);
}

#[test]
fn gumbel_r_distribution_matches_reference_values() {
    let loc = scalar(0.0);
    let scale = scalar(1.0);
    let x = arr(vec![0.0, 1.0]);

    let logpdf = f32_data(&gumbel_r::logpdf(&x, &loc, &scale).unwrap());
    close(logpdf[0], -1.0, 1e-6);
    let pdf = f32_data(&gumbel_r::pdf(&x, &loc, &scale).unwrap());
    close(pdf[0], (-1.0_f32).exp(), 1e-6);

    let logcdf = f32_data(&gumbel_r::logcdf(&x, &loc, &scale).unwrap());
    close(logcdf[0], -1.0, 1e-6);
    let cdf = f32_data(&gumbel_r::cdf(&x, &loc, &scale).unwrap());
    close(cdf[0], (-1.0_f32).exp(), 1e-6);

    let sf = f32_data(&gumbel_r::sf(&x, &loc, &scale).unwrap());
    close(sf[0], 1.0 - (-1.0_f32).exp(), 1e-6);
    let logsf = f32_data(&gumbel_r::logsf(&x, &loc, &scale).unwrap());
    close(logsf[0], (1.0 - (-1.0_f32).exp()).ln(), 1e-6);

    let ppf = f32_data(&gumbel_r::ppf(&scalar(0.5), &loc, &scale).unwrap())[0];
    close(ppf, 0.366_512_9, 1e-5);
    let invalid = f32_data(&gumbel_r::ppf(&arr(vec![0.0, 1.0, f32::NAN]), &loc, &scale).unwrap());
    assert!(invalid.iter().all(|value| value.is_nan()));

    // Invalid scale yields NaN across the family.
    let bad = f32_data(&gumbel_r::pdf(&arr(vec![0.0]), &loc, &scalar(0.0)).unwrap());
    assert!(bad[0].is_nan());
}

#[test]
fn gumbel_l_distribution_matches_reference_values() {
    let loc = scalar(0.0);
    let scale = scalar(1.0);
    let x = arr(vec![0.0, -1.0]);

    let logpdf = f32_data(&gumbel_l::logpdf(&x, &loc, &scale).unwrap());
    close(logpdf[0], -1.0, 1e-6);
    let pdf = f32_data(&gumbel_l::pdf(&x, &loc, &scale).unwrap());
    close(pdf[0], (-1.0_f32).exp(), 1e-6);

    let logcdf = f32_data(&gumbel_l::logcdf(&x, &loc, &scale).unwrap());
    close(logcdf[0], (1.0 - (-1.0_f32).exp()).ln(), 1e-6);
    let cdf = f32_data(&gumbel_l::cdf(&x, &loc, &scale).unwrap());
    close(cdf[0], 1.0 - (-1.0_f32).exp(), 1e-6);

    let logsf = f32_data(&gumbel_l::logsf(&x, &loc, &scale).unwrap());
    close(logsf[0], -1.0, 1e-6);
    let sf = f32_data(&gumbel_l::sf(&x, &loc, &scale).unwrap());
    close(sf[0], (-1.0_f32).exp(), 1e-6);

    let ppf = f32_data(&gumbel_l::ppf(&scalar(0.5), &loc, &scale).unwrap())[0];
    close(ppf, -0.366_512_9, 1e-5);
    let invalid = f32_data(&gumbel_l::ppf(&arr(vec![0.0, 1.0, f32::NAN]), &loc, &scale).unwrap());
    assert!(invalid.iter().all(|value| value.is_nan()));
}

#[test]
fn geom_pmf_matches_reference_values() {
    let p = scalar(0.5);
    let loc = scalar(0.0);
    let k = arr(vec![1.0, 2.0, 0.0, 1.5]);
    let pmf = f32_data(&geom::pmf(&k, &p, &loc).unwrap());
    close(pmf[0], 0.5, 1e-6);
    close(pmf[1], 0.25, 1e-6);
    assert_eq!(pmf[2], 0.0);
    assert_eq!(pmf[3], 0.0);
    let logpmf = f32_data(&geom::logpmf(&k, &p, &loc).unwrap());
    close(logpmf[0], 0.5_f32.ln(), 1e-6);
    assert_eq!(logpmf[2], f32::NEG_INFINITY);

    // loc shifts the support.
    let shifted = f32_data(&geom::pmf(&arr(vec![2.0, 1.0]), &p, &scalar(1.0)).unwrap());
    close(shifted[0], 0.5, 1e-6);
    assert_eq!(shifted[1], 0.0);
}

#[test]
fn pareto_distribution_matches_reference_values() {
    let b = scalar(1.0);
    let loc = scalar(0.0);
    let scale = scalar(1.0);
    let x = arr(vec![2.0, 0.5]);

    let logpdf = f32_data(&pareto::logpdf(&x, &b, &loc, &scale).unwrap());
    close(logpdf[0], 0.25_f32.ln(), 1e-6);
    assert_eq!(logpdf[1], f32::NEG_INFINITY);
    let pdf = f32_data(&pareto::pdf(&x, &b, &loc, &scale).unwrap());
    close(pdf[0], 0.25, 1e-6);
    assert_eq!(pdf[1], 0.0);

    let cdf = f32_data(&pareto::cdf(&x, &b, &loc, &scale).unwrap());
    close(cdf[0], 0.5, 1e-6);
    assert_eq!(cdf[1], 0.0);
    let logcdf = f32_data(&pareto::logcdf(&x, &b, &loc, &scale).unwrap());
    close(logcdf[0], 0.5_f32.ln(), 1e-6);
    assert_eq!(logcdf[1], f32::NEG_INFINITY);

    let sf = f32_data(&pareto::sf(&x, &b, &loc, &scale).unwrap());
    close(sf[0], 0.5, 1e-6);
    assert_eq!(sf[1], 1.0);
    let logsf = f32_data(&pareto::logsf(&x, &b, &loc, &scale).unwrap());
    close(logsf[0], 0.5_f32.ln(), 1e-6);
    assert_eq!(logsf[1], 0.0);

    let ppf = f32_data(&pareto::ppf(&scalar(0.5), &b, &loc, &scale).unwrap())[0];
    close(ppf, 2.0, 1e-5);
    let invalid =
        f32_data(&pareto::ppf(&arr(vec![-0.1, 1.5, f32::NAN]), &b, &loc, &scale).unwrap());
    assert!(invalid.iter().all(|value| value.is_nan()));
}

#[test]
fn nbinom_pmf_matches_geometric_special_case() {
    // n = 1 is the geometric distribution with pmf(k) = p * (1-p)^k.
    let n = scalar(1.0);
    let p = scalar(0.5);
    let loc = scalar(0.0);
    let k = arr(vec![0.0, 1.0, 2.0, 1.5, -1.0]);
    let pmf = f32_data(&nbinom::pmf(&k, &n, &p, &loc).unwrap());
    close(pmf[0], 0.5, 1e-6);
    close(pmf[1], 0.25, 1e-6);
    close(pmf[2], 0.125, 1e-6);
    assert_eq!(pmf[3], 0.0);
    assert_eq!(pmf[4], 0.0);

    let logpmf = f32_data(&nbinom::logpmf(&k, &n, &p, &loc).unwrap());
    close(logpmf[1], 0.25_f32.ln(), 1e-6);
    assert_eq!(logpmf[3], f32::NEG_INFINITY);

    // loc shifts the support.
    let shifted = f32_data(&nbinom::pmf(&arr(vec![1.0, 0.0]), &n, &p, &scalar(1.0)).unwrap());
    close(shifted[0], 0.5, 1e-6);
    assert_eq!(shifted[1], 0.0);
}

#[test]
fn truncnorm_distribution_matches_reference_values() {
    let a = scalar(-1.0);
    let b = scalar(1.0);
    let loc = scalar(0.0);
    let scale = scalar(1.0);
    let x = arr(vec![0.0, 2.0]);

    let logpdf = f32_data(&truncnorm::logpdf(&x, &a, &b, &loc, &scale).unwrap());
    // -log(sqrt(2*pi)) - log(ndtr(1) - ndtr(-1))
    let expected = -(std::f32::consts::TAU.sqrt()).ln() - (0.682_689_5_f32).ln();
    close(logpdf[0], expected, 1e-5);
    assert_eq!(logpdf[1], f32::NEG_INFINITY);

    let cdf = f32_data(&truncnorm::cdf(&x, &a, &b, &loc, &scale).unwrap());
    close(cdf[0], 0.5, 1e-5);
    let sf = f32_data(&truncnorm::sf(&x, &a, &b, &loc, &scale).unwrap());
    close(sf[0], 0.5, 1e-5);
    let logcdf = f32_data(&truncnorm::logcdf(&x, &a, &b, &loc, &scale).unwrap());
    close(logcdf[0], 0.5_f32.ln(), 1e-5);
    let logsf = f32_data(&truncnorm::logsf(&x, &a, &b, &loc, &scale).unwrap());
    close(logsf[0], 0.5_f32.ln(), 1e-5);

    // Invalid interval (a >= b) yields NaN.
    let invalid = f32_data(
        &truncnorm::logpdf(&arr(vec![0.0]), &scalar(1.0), &scalar(0.0), &loc, &scale).unwrap(),
    );
    assert!(invalid[0].is_nan());
    let invalid_cdf = f32_data(
        &truncnorm::cdf(&arr(vec![0.0]), &scalar(1.0), &scalar(0.0), &loc, &scale).unwrap(),
    );
    assert!(invalid_cdf[0].is_nan());
}

#[test]
fn betabinom_pmf_matches_uniform_special_case() {
    // BetaBinom(n, 1, 1) is uniform on {0, ..., n}.
    let a = scalar(1.0);
    let b = scalar(1.0);
    let loc = scalar(0.0);
    let n = scalar(2.0);
    let k = arr(vec![0.0, 1.0, 2.0, 1.5, 3.0]);
    let pmf = f32_data(&betabinom::pmf(&k, &n, &a, &b, &loc).unwrap());
    close(pmf[0], 1.0 / 3.0, 1e-6);
    close(pmf[1], 1.0 / 3.0, 1e-6);
    close(pmf[2], 1.0 / 3.0, 1e-6);
    assert_eq!(pmf[3], 0.0);
    assert_eq!(pmf[4], 0.0);

    let logpmf = f32_data(&betabinom::logpmf(&k, &n, &a, &b, &loc).unwrap());
    close(logpmf[0], (1.0_f32 / 3.0).ln(), 1e-6);
    assert_eq!(logpmf[3], f32::NEG_INFINITY);

    // Invalid shape parameters produce NaN.
    let invalid =
        f32_data(&betabinom::logpmf(&arr(vec![0.0]), &n, &scalar(0.0), &b, &loc).unwrap());
    assert!(invalid[0].is_nan());

    // loc shifts the support.
    let shifted =
        f32_data(&betabinom::pmf(&arr(vec![1.0, 0.0]), &n, &a, &b, &scalar(1.0)).unwrap());
    close(shifted[0], 1.0 / 3.0, 1e-6);
    assert_eq!(shifted[1], 0.0);
}

#[test]
fn vonmises_density_matches_reference_values() {
    let x = arr(vec![0.0, 1.0]);

    // kappa = 0 is uniform on the circle.
    let uniform_logpdf = f32_data(&vonmises::logpdf(&x, &scalar(0.0)).unwrap());
    close(uniform_logpdf[0], -(std::f32::consts::TAU).ln(), 1e-6);
    close(uniform_logpdf[1], -(std::f32::consts::TAU).ln(), 1e-6);
    let uniform_pdf = f32_data(&vonmises::pdf(&x, &scalar(0.0)).unwrap());
    close(uniform_pdf[0], 1.0 / std::f32::consts::TAU, 1e-6);

    // kappa = 1, x = 0: -log(2*pi) - log(i0e(1)).
    let logpdf = f32_data(&vonmises::logpdf(&x, &scalar(1.0)).unwrap());
    let expected = -(std::f32::consts::TAU).ln() - (0.465_759_6_f32).ln();
    close(logpdf[0], expected, 1e-5);
    let pdf = f32_data(&vonmises::pdf(&x, &scalar(1.0)).unwrap());
    close(pdf[0], expected.exp(), 1e-6);

    // Negative concentration is invalid.
    let invalid = f32_data(&vonmises::logpdf(&x, &scalar(-1.0)).unwrap());
    assert!(invalid.iter().all(|value| value.is_nan()));
}

#[test]
fn multinomial_pmf_matches_reference_values() {
    let n = int_arr(vec![3]);
    let p = arr(vec![0.5, 0.5]);

    let logpmf = f32_data(&multinomial::logpmf(&int_arr(vec![2, 1]), &n, &p).unwrap())[0];
    close(logpmf, (3.0_f32 / 8.0).ln(), 1e-6);
    let pmf = f32_data(&multinomial::pmf(&int_arr(vec![2, 1]), &n, &p).unwrap())[0];
    close(pmf, 0.375, 1e-6);

    // Outcome not summing to n is out of support.
    let unsupported = f32_data(&multinomial::logpmf(&int_arr(vec![2, 2]), &n, &p).unwrap())[0];
    assert_eq!(unsupported, f32::NEG_INFINITY);

    // Batched rows use the trailing axis for the support check and sum.
    let batched: CoreIrValue =
        Arc::new(NdArrayValue::from_storage(vec![2, 2], NdArrayStorage::I32(vec![2, 1, 3, 0])).unwrap());
    let batched_pmf = f32_data(&multinomial::pmf(&batched, &n, &p).unwrap());
    close(batched_pmf[0], 0.375, 1e-6);
    close(batched_pmf[1], 0.125, 1e-6);
}

#[test]
fn dirichlet_logpdf_matches_reference_values() {
    let alpha = arr(vec![2.0, 2.0]);
    let x = arr(vec![0.5, 0.5]);
    let logpdf = f32_data(&dirichlet::logpdf(&x, &alpha).unwrap());
    // log(sum((a-1)*log x)) - (log Gamma(2)*2 - log Gamma(4))
    close(logpdf[0], 0.405_465_1, 1e-5);
    let pdf = f32_data(&dirichlet::pdf(&x, &alpha).unwrap());
    close(pdf[0], 1.5, 1e-5);

    // The final simplex component may be omitted.
    let partial = arr(vec![0.5]);
    let partial_logpdf = f32_data(&dirichlet::logpdf(&partial, &alpha).unwrap());
    close(partial_logpdf[0], logpdf[0], 1e-5);

    // Points off the simplex are out of support.
    let off = f32_data(&dirichlet::logpdf(&arr(vec![0.6, 0.6]), &alpha).unwrap());
    assert_eq!(off[0], f32::NEG_INFINITY);
    let zero = f32_data(&dirichlet::logpdf(&arr(vec![0.0, 1.0]), &alpha).unwrap());
    assert_eq!(zero[0], f32::NEG_INFINITY);

    // Batched columns share the same alpha.
    let batched: CoreIrValue = Arc::new(
        NdArrayValue::from_vec_f32(vec![0.5, 0.25, 0.5, 0.75])
            .reshape(&[2, 2])
            .unwrap(),
    );
    let batched_logpdf = f32_data(&dirichlet::logpdf(&batched, &alpha).unwrap());
    close(batched_logpdf[0], logpdf[0], 1e-5);
    // Second column is [0.25, 0.75]: (a-1).log(x) sum minus the same normalizer.
    let expected_second = (0.25_f32).ln() + (0.75_f32).ln() + (6.0_f32).ln();
    close(batched_logpdf[1], expected_second, 1e-5);
}

#[test]
fn gennorm_density_and_cdf_match_reference_values() {
    // beta = 2 reduces to the normal distribution up to the scale.
    let logpdf = f32_data(&gennorm::logpdf(&arr(vec![0.0, 1.0]), &scalar(2.0)).unwrap());
    // log(beta/2) - lgamma(1/beta) - |x|**beta
    let expected_zero = -((std::f32::consts::PI).sqrt()).ln();
    close(logpdf[0], expected_zero, 1e-5);
    close(logpdf[1], expected_zero - 1.0, 1e-5);
    let pdf = f32_data(&gennorm::pdf(&arr(vec![0.0]), &scalar(2.0)).unwrap());
    close(pdf[0], (std::f32::consts::PI).sqrt().recip(), 1e-5);

    let cdf = f32_data(&gennorm::cdf(&arr(vec![0.0, 1.0]), &scalar(2.0)).unwrap());
    close(cdf[0], 0.5, 1e-6);
    // 0.5 * (1 + erf(1)).
    close(cdf[1], 0.5 * (1.0 + 0.842_700_8), 1e-5);
}

#[test]
fn wrapcauchy_logpdf_matches_reference_values() {
    let x = arr(vec![0.0, 7.0]);
    let c = scalar(0.5);
    let logpdf = f32_data(&wrapcauchy::logpdf(&x, &c).unwrap());
    // log(1-c^2) - log(2*pi) - log(1+c^2-2c)
    let expected = (0.75_f32).ln() - (std::f32::consts::TAU).ln() - (0.25_f32).ln();
    close(logpdf[0], expected, 1e-6);
    assert_eq!(logpdf[1], f32::NEG_INFINITY);
    let pdf = f32_data(&wrapcauchy::pdf(&arr(vec![0.0]), &c).unwrap());
    close(pdf[0], expected.exp(), 1e-6);

    // c outside (0, 1) is invalid.
    for bad in [0.0, 1.0, 1.5] {
        let invalid = f32_data(&wrapcauchy::logpdf(&arr(vec![0.0]), &scalar(bad)).unwrap());
        assert!(invalid[0].is_nan(), "c={bad} should be NaN");
    }
}
