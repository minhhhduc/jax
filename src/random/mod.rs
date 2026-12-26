//! Translation of `jax/_src/random`.
//!
//! # Key representation seam
//!
//! The source stores PRNG keys as `PRNGKeyArray` values with the extended
//! dtype `key<fry>`; the physical buffer is `uint32` with a trailing axis of
//! size 2 (`prng.KeyTyRules.base_arr_shape_to_keys_shape`). This crate has no
//! abstract-value layer in the host-array execution path yet, so keys are
//! carried as plain `uint32` host arrays of shape `keys_shape + [2]`.
//! Every entry point here validates that physical layout, and
//! [`key_shape`]/[`keys_shape`] expose the same shape rules the source applies.
//! This is an explicit representation seam, not a silent fallback: values that
//! are not `uint32[... , 2]` are rejected as invalid keys.

pub mod core;
pub mod philox;
pub mod threefry2x32;

use std::sync::Arc;

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;
use crate::_src::host_array::{HostArray, HostStorage};

use threefry2x32 as fry;

/// Names exported by the baseline `jax.random` facade.
pub const RANDOM_PUBLIC_EXPORTS: &[&str] = &[
    "Key",
    "PRNGKey",
    "ball",
    "bernoulli",
    "binomial",
    "beta",
    "bits",
    "categorical",
    "cauchy",
    "chisquare",
    "choice",
    "clone",
    "dirichlet",
    "double_sided_maxwell",
    "exponential",
    "f",
    "fold_in",
    "gamma",
    "generalized_normal",
    "geometric",
    "gumbel",
    "key",
    "key_data",
    "key_dtype",
    "key_impl",
    "laplace",
    "logistic",
    "loggamma",
    "lognormal",
    "maxwell",
    "multinomial",
    "multivariate_normal",
    "normal",
    "orthogonal",
    "pareto",
    "permutation",
    "poisson",
    "rademacher",
    "randint",
    "random_gamma_p",
    "rayleigh",
    "split",
    "t",
    "triangular",
    "truncated_normal",
    "uniform",
    "wald",
    "weibull_min",
    "wrap_key_data",
];

pub fn has_random_export(name: &str) -> bool {
    RANDOM_PUBLIC_EXPORTS.contains(&name)
}

pub fn native_boundary(operation: &'static str) -> CoreIrError {
    CoreIrError::UnsupportedProvider { operation }
}

/// Physical shape of a single threefry key (`PRNGImpl.key_shape`).
pub const KEY_SHAPE: [usize; 1] = [2];
/// Implementation name (`PRNGImpl.name`).
pub const IMPL_NAME: &str = "threefry2x32";
/// Implementation tag (`PRNGImpl.tag`), as in `key<fry>`.
pub const IMPL_TAG: &str = "fry";

fn type_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::TypeError, message))
}

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn host(array: &CoreIrValue) -> Result<&HostArray, CoreIrError> {
    (&**array as &dyn std::any::Any)
        .downcast_ref::<HostArray>()
        .ok_or_else(|| type_error("random arguments must be host arrays"))
}

fn host_array(array: HostArray) -> CoreIrValue {
    Arc::new(array) as CoreIrValue
}

fn keys_shape_core(key: &CoreIrValue) -> Result<Vec<usize>, CoreIrError> {
    let array = host(key)?;
    let shape = array.shape();
    if shape.last() != Some(&2) {
        return Err(type_error(format!(
            "{} got invalid prng key shape {shape:?}",
            IMPL_NAME
        )));
    }
    Ok(shape[..shape.len() - 1].to_vec())
}

/// Operand trait for `jax::random::keys_shape` returning `Vec<usize>` or `Result<Vec<usize>, CoreIrError>`.
#[doc(hidden)]
pub trait RandomKeysShapeOperand: crate::numpy::NumpyOperand {
    type KeysShapeOutput;
    fn finish_keys_shape(result: Result<Vec<usize>, CoreIrError>) -> Self::KeysShapeOutput;
}

macro_rules! impl_random_keys_shape_core {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl RandomKeysShapeOperand for $ty {
                type KeysShapeOutput = Result<Vec<usize>, CoreIrError>;
                fn finish_keys_shape(result: Self::KeysShapeOutput) -> Self::KeysShapeOutput {
                    result
                }
            }
        )+
    };
}

macro_rules! impl_random_keys_shape_array {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl RandomKeysShapeOperand for $ty {
                type KeysShapeOutput = Vec<usize>;
                fn finish_keys_shape(result: Result<Vec<usize>, CoreIrError>) -> Self::KeysShapeOutput {
                    crate::array::or_panic(result)
                }
            }
        )+
    };
}

impl_random_keys_shape_core!(CoreIrValue, &CoreIrValue, crate::JaxValue, &crate::JaxValue);
impl_random_keys_shape_array!(crate::Array, &crate::Array);

/// `keys_shaped_array`: logical shape of a key array.
pub fn keys_shape<A: RandomKeysShapeOperand + ?Sized>(key: &A) -> A::KeysShapeOutput {
    A::finish_keys_shape(key.core_value().and_then(|v| keys_shape_core(&v)))
}

/// `random.clone`: return an identical copy of a PRNG key.
pub fn clone<A: crate::numpy::NumpyOperand + ?Sized>(key: &A) -> A::Output {
    A::finish(key.core_value().and_then(|v| {
        let _ = fry::check_key(&v)?;
        Ok(crate::_src::random::clone(&v))
    }))
}

/// `PRNGImpl.key_shape`.
pub fn key_shape() -> &'static [usize] {
    &KEY_SHAPE
}

/// `base_arr_shape_to_keys_shape`: strip the physical key axis.
pub fn base_arr_shape_to_keys_shape(base_arr_shape: &[usize]) -> Option<Vec<usize>> {
    if base_arr_shape.last() == Some(&2) {
        Some(base_arr_shape[..base_arr_shape.len() - 1].to_vec())
    } else {
        None
    }
}

fn random_seed_core(seeds: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let seeds_array = host(seeds)?;
    let dtype = seeds_array.dtype();
    if !matches!(
        dtype,
        DType::Int8
            | DType::Int16
            | DType::Int32
            | DType::Int64
            | DType::Uint8
            | DType::Uint16
            | DType::Uint32
            | DType::Uint64
    ) {
        return Err(type_error(format!(
            "PRNG key seed must be an integer; got dtype {dtype}"
        )));
    }
    let mut keys = Vec::new();
    macro_rules! push_seeds {
        ($values:expr, $cast:expr) => {
            for &value in $values {
                let seed = $cast(value);
                keys.extend_from_slice(&fry::threefry_seed(seed));
            }
        };
    }
    match seeds_array.storage() {
        HostStorage::I8(values) => push_seeds!(values, |value: i8| value as u64),
        HostStorage::I16(values) => push_seeds!(values, |value: i16| value as u64),
        HostStorage::I32(values) => push_seeds!(values, |value: i32| value as u64),
        HostStorage::I64(values) => push_seeds!(values, |value: i64| value as u64),
        HostStorage::U8(values) => push_seeds!(values, |value: u8| value as u64),
        HostStorage::U16(values) => push_seeds!(values, |value: u16| value as u64),
        HostStorage::U32(values) => push_seeds!(values, |value: u32| value as u64),
        HostStorage::U64(values) => push_seeds!(values, |value: u64| value),
        other => {
            return Err(type_error(format!(
                "PRNG key seed must be an integer; got {other:?}"
            )));
        }
    }
    let mut key_shape = seeds_array.shape().to_vec();
    key_shape.push(2);
    let mut array = HostArray::from_vec_u32(keys);
    if key_shape.len() > 1 {
        let shape: Vec<isize> = key_shape.iter().map(|&dim| dim as isize).collect();
        array = array
            .reshape(&shape)
            .map_err(|error| value_error(error.to_string()))?;
    }
    Ok(host_array(array))
}

/// `random_seed`: map integer seeds to threefry keys of shape `seeds.shape + [2]`.
pub fn random_seed<A: crate::numpy::NumpyOperand + ?Sized>(seeds: &A) -> A::Output {
    A::finish(seeds.core_value().and_then(|v| random_seed_core(&v)))
}

/// `random_split` (`threefry_split`): shape `shape + [2]` of derived keys.
pub fn split<A: crate::numpy::NumpyOperand + ?Sized>(key: &A, shape: &[usize]) -> A::Output {
    A::finish(key.core_value().and_then(|v| fry::split(&v, shape)))
}

/// `random_fold_in`: fold a scalar `uint32` message into a key.
pub fn fold_in<A: crate::numpy::NumpyOperand + ?Sized>(key: &A, data: u32) -> A::Output {
    A::finish(key.core_value().and_then(|v| fry::fold_in(&v, data)))
}

/// Build a `jax::Array` PRNG key from a `u64` seed (convenience wrapper over `threefry_seed`).
pub fn key(seed: u64) -> crate::Array {
    let pair = fry::threefry_seed(seed);
    crate::Array::from_host(HostArray::from_vec_u32(vec![pair[0], pair[1]]))
}

/// Build a `jax::Array` PRNG key from a `u64` seed (compatibility alias for [`key`]).
#[allow(non_snake_case)]
pub fn PRNGKey(seed: u64) -> crate::Array {
    key(seed)
}

/// Operand trait for `jax::random::bits` returning `Vec<Array>` or `Result<Vec<CoreIrValue>, CoreIrError>`.
#[doc(hidden)]
pub trait RandomBitsOperand: crate::numpy::NumpyOperand {
    type BitsOutput;
    fn finish_bits(result: Result<Vec<CoreIrValue>, CoreIrError>) -> Self::BitsOutput;
}

macro_rules! impl_random_bits_core {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl RandomBitsOperand for $ty {
                type BitsOutput = Result<Vec<CoreIrValue>, CoreIrError>;
                fn finish_bits(result: Self::BitsOutput) -> Self::BitsOutput {
                    result
                }
            }
        )+
    };
}

macro_rules! impl_random_bits_array {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl RandomBitsOperand for $ty {
                type BitsOutput = Vec<crate::Array>;
                fn finish_bits(result: Result<Vec<CoreIrValue>, CoreIrError>) -> Self::BitsOutput {
                    crate::array::or_panic(
                        result.and_then(|vals| vals.into_iter().map(crate::Array::from_core).collect()),
                    )
                }
            }
        )+
    };
}

impl_random_bits_core!(CoreIrValue, &CoreIrValue, crate::JaxValue, &crate::JaxValue);
impl_random_bits_array!(crate::Array, &crate::Array);

macro_rules! random_with_args {
    ($($name:ident($($arg:ident: $ty:ty),*)),+ $(,)?) => {
        $(
            pub fn $name<A: crate::numpy::NumpyOperand + ?Sized>(key: &A, $($arg: $ty),*) -> A::Output {
                A::finish(key.core_value().and_then(|v| core::$name(&v, $($arg),*)))
            }
        )+
    };
}

random_with_args!(
    uniform(minval: f64, maxval: f64, shape: &[usize], dtype: DType),
    randint(minval: i64, maxval: i64, shape: &[usize], dtype: DType),
    normal(shape: &[usize], dtype: DType),
    exponential(shape: &[usize], dtype: DType),
    laplace(shape: &[usize], dtype: DType),
    logistic(shape: &[usize], dtype: DType),
    cauchy(shape: &[usize], dtype: DType),
    gumbel(shape: &[usize], dtype: DType, mode: &str),
    pareto(b: f64, shape: &[usize], dtype: DType),
    bernoulli(p: f64, shape: &[usize], dtype: DType),
    rademacher(shape: &[usize], dtype: DType),
    truncated_normal(lower: f64, upper: f64, shape: &[usize], dtype: DType, mode: &str),
    beta(a: f64, b: f64, shape: &[usize], dtype: DType),
    chisquare(df: f64, shape: &[usize], dtype: DType),
    t(df: f64, shape: &[usize], dtype: DType),
    maxwell(shape: &[usize], dtype: DType),
    poisson(lam: f64, shape: &[usize], dtype: DType),
    weibull_min(scale: f64, concentration: f64, shape: &[usize], dtype: DType),
    rayleigh(scale: f64, shape: &[usize], dtype: DType),
    lognormal(sigma: f64, shape: &[usize], dtype: DType),
    geometric(p: f64, shape: &[usize], dtype: DType),
    binomial(n: f64, p: f64, shape: &[usize], dtype: DType),
    orthogonal(n: usize, shape: &[usize], dtype: DType),
    ball(d: usize, p: f64, shape: &[usize], dtype: DType),
    key_data(),
    wrap_key_data(),
);

pub fn categorical<
    A: crate::numpy::NumpyOperand + ?Sized,
    B: crate::numpy::NumpyOperand + ?Sized,
>(
    key: &A,
    logits: &B,
    axis: isize,
    shape: Option<&[usize]>,
) -> A::Output {
    A::finish((|| {
        let kv = key.core_value()?;
        let lv = logits.core_value()?;
        core::categorical(&kv, &lv, axis, shape)
    })())
}

pub fn multinomial<
    A: crate::numpy::NumpyOperand + ?Sized,
    B: crate::numpy::NumpyOperand + ?Sized,
>(
    key: &A,
    n: i64,
    p: &B,
    shape: Option<&[usize]>,
    dtype: DType,
) -> A::Output {
    A::finish((|| {
        let kv = key.core_value()?;
        let pv = p.core_value()?;
        core::multinomial(&kv, n, &pv, shape, dtype)
    })())
}

pub fn gamma<A: crate::numpy::NumpyOperand + ?Sized, B: crate::numpy::NumpyOperand + ?Sized>(
    key: &A,
    alpha: &B,
    shape: &[usize],
    dtype: DType,
) -> A::Output {
    A::finish((|| {
        let kv = key.core_value()?;
        let av = alpha.core_value()?;
        core::gamma(&kv, &av, shape, dtype)
    })())
}

pub fn loggamma<A: crate::numpy::NumpyOperand + ?Sized, B: crate::numpy::NumpyOperand + ?Sized>(
    key: &A,
    alpha: &B,
    shape: &[usize],
    dtype: DType,
) -> A::Output {
    A::finish((|| {
        let kv = key.core_value()?;
        let av = alpha.core_value()?;
        core::loggamma(&kv, &av, shape, dtype)
    })())
}

pub fn dirichlet<A: crate::numpy::NumpyOperand + ?Sized, B: crate::numpy::NumpyOperand + ?Sized>(
    key: &A,
    alpha: &B,
    shape: &[usize],
    dtype: DType,
) -> A::Output {
    A::finish((|| {
        let kv = key.core_value()?;
        let av = alpha.core_value()?;
        core::dirichlet(&kv, &av, shape, dtype)
    })())
}

pub fn multivariate_normal<
    A: crate::numpy::NumpyOperand + ?Sized,
    M: crate::numpy::NumpyOperand + ?Sized,
    C: crate::numpy::NumpyOperand + ?Sized,
>(
    key: &A,
    mean: &M,
    cov: &C,
    shape: Option<&[usize]>,
    dtype: DType,
    method: &str,
) -> A::Output {
    A::finish((|| {
        let kv = key.core_value()?;
        let mv = mean.core_value()?;
        let cv = cov.core_value()?;
        core::multivariate_normal(&kv, &mv, &cv, shape, dtype, method)
    })())
}

pub fn choice<A: crate::numpy::NumpyOperand + ?Sized>(
    key: &A,
    population: Option<&A>,
    n_inputs: usize,
    shape: &[usize],
    replace: bool,
    p: Option<&[f64]>,
    mode: &str,
) -> A::Output {
    A::finish((|| {
        let kv = key.core_value()?;
        let pv = population.map(|pop| pop.core_value()).transpose()?;
        core::choice(&kv, pv.as_ref(), n_inputs, shape, replace, p, mode)
    })())
}

pub fn bits<A: RandomBitsOperand + ?Sized>(
    key: &A,
    shape: &[usize],
    dtype: DType,
    num_streams: Option<usize>,
) -> A::BitsOutput {
    A::finish_bits(
        key.core_value()
            .and_then(|v| core::bits(&v, shape, dtype, num_streams)),
    )
}

pub fn shuffle<A: crate::numpy::NumpyOperand + ?Sized, B: crate::numpy::NumpyOperand + ?Sized>(
    key: &A,
    x: &B,
    axis: usize,
) -> A::Output {
    A::finish((|| {
        let kv = key.core_value()?;
        let xv = x.core_value()?;
        core::shuffle(&kv, &xv, axis)
    })())
}

pub fn permutation<
    A: crate::numpy::NumpyOperand + ?Sized,
    B: crate::numpy::NumpyOperand + ?Sized,
>(
    key: &A,
    x: &B,
    axis: usize,
    independent: bool,
) -> A::Output {
    A::finish((|| {
        let kv = key.core_value()?;
        let xv = x.core_value()?;
        core::permutation(&kv, &xv, axis, independent)
    })())
}

/// `random_bits` (`_threefry_random_bits_original`).
pub fn random_bits<A: crate::numpy::NumpyOperand + ?Sized>(
    key: &A,
    bit_width: u32,
    shape: &[usize],
) -> A::Output {
    A::finish(key.core_value().and_then(|v| fry::random_bits(&v, bit_width, shape)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prng_key_and_all_wrapped_samplers_accept_array_and_core_value() {
        let k = PRNGKey(42);
        assert_eq!(k.shape(), &[2]);
        assert_eq!(key_data(&k).shape(), &[2]);
        assert_eq!(wrap_key_data(&k).shape(), &[2]);

        let seed_arr = crate::numpy::array([0_i32, 1]);
        assert_eq!(random_seed(&seed_arr).shape(), &[2, 2]);
        assert_eq!(random_bits(&k, 32, &[4]).shape(), &[4]);

        let alpha = crate::numpy::array([2.0_f32, 3.0]);
        assert_eq!(beta(&k, 2.0, 5.0, &[4], DType::Float32).shape(), &[4]);
        assert_eq!(gamma(&k, &alpha, &[4], DType::Float32).shape(), &[4]);
        assert_eq!(loggamma(&k, &alpha, &[4], DType::Float32).shape(), &[4]);
        assert_eq!(poisson(&k, 3.0, &[4], DType::Int32).shape(), &[4]);
        assert_eq!(chisquare(&k, 4.0, &[4], DType::Float32).shape(), &[4]);
        assert_eq!(t(&k, 5.0, &[4], DType::Float32).shape(), &[4]);
        assert_eq!(maxwell(&k, &[4], DType::Float32).shape(), &[4]);
        assert_eq!(dirichlet(&k, &alpha, &[3], DType::Float32).shape(), &[3, 2]);

        let mean = crate::numpy::array([0.0_f32, 1.0]);
        let cov = crate::numpy::array([[1.0_f32, 0.0], [0.0, 1.0]]);
        assert_eq!(
            multivariate_normal(&k, &mean, &cov, Some(&[4]), DType::Float32, "cholesky").shape(),
            &[4, 2]
        );

        let pop = crate::numpy::array([10.0_f32, 20.0, 30.0]);
        assert_eq!(choice(&k, None, 5, &[4], true, None, "low").shape(), &[4]);
        assert_eq!(
            choice(&k, Some(&pop), 3, &[4], true, None, "low").shape(),
            &[4]
        );

        let b1 = bits(&k, &[4], DType::Uint32, None);
        assert_eq!(b1.len(), 1);
        assert_eq!(b1[0].shape(), &[4]);
        let b2 = bits(&k, &[4], DType::Uint32, Some(2));
        assert_eq!(b2.len(), 2);
        assert_eq!(b2[1].shape(), &[4]);

        // Backwards-compatibility with &CoreIrValue
        let kc: CoreIrValue = Arc::new(HostArray::from_vec_u32(vec![0, 42]));
        let bc: Result<Vec<CoreIrValue>, CoreIrError> = bits(&kc, &[3], DType::Uint32, Some(2));
        assert_eq!(bc.unwrap().len(), 2);
        let cc: Result<CoreIrValue, CoreIrError> = choice(&kc, None, 5, &[3], true, None, "low");
        assert!(cc.is_ok());
    }

    #[test]
    fn audit_wrappers_and_all_new_distributions_work_for_array_and_core() {
        let k = key(123);

        // Audit A+B: clone & keys_shape
        let k_cloned = clone(&k);
        assert_eq!(k_cloned.shape(), &[2]);
        assert_eq!(keys_shape(&k), Vec::<usize>::new());
        let k_split = split(&k, &[3, 4]);
        assert_eq!(keys_shape(&k_split), vec![3, 4]);

        // categorical
        let logits = crate::numpy::array([-1e9_f32, 0.0, -1e9]);
        let cats = categorical(&k, &logits, -1, Some(&[8]));
        assert_eq!(cats.shape(), &[8]);
        assert!(cats.as_i32_vec().unwrap().iter().all(|&c| c == 1));

        // weibull_min
        let wb = weibull_min(&k, 2.0, 1.5, &[16], DType::Float32);
        assert_eq!(wb.shape(), &[16]);
        assert!(wb.as_f32_vec().unwrap().iter().all(|&v| v >= 0.0 && v.is_finite()));

        // rayleigh
        let ray = rayleigh(&k, 2.5, &[16], DType::Float32);
        assert_eq!(ray.shape(), &[16]);
        assert!(ray.as_f32_vec().unwrap().iter().all(|&v| v >= 0.0 && v.is_finite()));

        // lognormal
        let ln = lognormal(&k, 0.5, &[16], DType::Float32);
        assert_eq!(ln.shape(), &[16]);
        assert!(ln.as_f32_vec().unwrap().iter().all(|&v| v > 0.0 && v.is_finite()));

        // geometric
        let geo = geometric(&k, 0.3, &[16], DType::Int32);
        assert_eq!(geo.shape(), &[16]);
        assert!(geo.as_i32_vec().unwrap().iter().all(|&v| v >= 1));
        let geo1 = geometric(&k, 1.0, &[4], DType::Int32);
        assert_eq!(geo1.as_i32_vec().unwrap(), vec![1, 1, 1, 1]);

        // binomial (both BINV small np and BTRS large np)
        let bin_small = binomial(&k, 10.0, 0.3, &[16], DType::Int32);
        assert_eq!(bin_small.shape(), &[16]);
        assert!(bin_small.as_i32_vec().unwrap().iter().all(|&v| (0..=10).contains(&v)));
        let bin_large = binomial(&k, 100.0, 0.4, &[16], DType::Float32);
        assert_eq!(bin_large.shape(), &[16]);
        assert!(bin_large.as_f32_vec().unwrap().iter().all(|&v| (0.0..=100.0).contains(&v)));

        // multinomial (row sums == n)
        let probs = crate::numpy::array([0.2_f32, 0.5, 0.3]);
        let mult = multinomial(&k, 25, &probs, Some(&[6]), DType::Int32);
        assert_eq!(mult.shape(), &[6, 3]);
        let mult_vals = mult.as_i32_vec().unwrap();
        for row in mult_vals.chunks(3) {
            assert_eq!(row.iter().sum::<i32>(), 25);
            assert!(row.iter().all(|&c| c >= 0));
        }

        // orthogonal (Q^T @ Q == I)
        let q = orthogonal(&k, 4, &[2], DType::Float32);
        assert_eq!(q.shape(), &[2, 4, 4]);
        let q2 = orthogonal(&k, 3, &[], DType::Float32);
        let qtq = crate::numpy::linalg::matmul(&crate::numpy::linalg::matrix_transpose(&q2), &q2)
            .as_f32_vec()
            .unwrap();
        for r in 0..3 {
            for c in 0..3 {
                let expected = if r == c { 1.0 } else { 0.0 };
                assert!((qtq[r * 3 + c] - expected).abs() < 1e-4);
            }
        }

        // ball (L2 and L1 norms <= 1.0)
        let b2 = ball(&k, 3, 2.0, &[16], DType::Float32);
        assert_eq!(b2.shape(), &[16, 3]);
        for pt in b2.as_f32_vec().unwrap().chunks(3) {
            let norm = (pt[0] * pt[0] + pt[1] * pt[1] + pt[2] * pt[2]).sqrt();
            assert!(norm <= 1.0 + 1e-5);
        }
        let b1 = ball(&k, 3, 1.0, &[16], DType::Float32);
        assert_eq!(b1.shape(), &[16, 3]);
        for pt in b1.as_f32_vec().unwrap().chunks(3) {
            let norm = pt[0].abs() + pt[1].abs() + pt[2].abs();
            assert!(norm <= 1.0 + 1e-5);
        }

        // Higher-ranked fn-pointer &CoreIrValue backwards compatibility
        let kc: CoreIrValue = Arc::new(HostArray::from_vec_u32(vec![0, 123]));
        let clone_fn: fn(&CoreIrValue) -> Result<CoreIrValue, CoreIrError> = clone;
        assert!(clone_fn(&kc).is_ok());
        let ks_fn: fn(&CoreIrValue) -> Result<Vec<usize>, CoreIrError> = keys_shape;
        assert_eq!(ks_fn(&kc).unwrap(), Vec::<usize>::new());
        let wb_fn: fn(&CoreIrValue, f64, f64, &[usize], DType) -> Result<CoreIrValue, CoreIrError> =
            weibull_min;
        assert!(wb_fn(&kc, 1.0, 2.0, &[4], DType::Float32).is_ok());
        let ray_fn: fn(&CoreIrValue, f64, &[usize], DType) -> Result<CoreIrValue, CoreIrError> =
            rayleigh;
        assert!(ray_fn(&kc, 1.0, &[4], DType::Float32).is_ok());
        let ln_fn: fn(&CoreIrValue, f64, &[usize], DType) -> Result<CoreIrValue, CoreIrError> =
            lognormal;
        assert!(ln_fn(&kc, 1.0, &[4], DType::Float32).is_ok());
        let geo_fn: fn(&CoreIrValue, f64, &[usize], DType) -> Result<CoreIrValue, CoreIrError> =
            geometric;
        assert!(geo_fn(&kc, 0.5, &[4], DType::Int32).is_ok());
        let bin_fn: fn(&CoreIrValue, f64, f64, &[usize], DType) -> Result<CoreIrValue, CoreIrError> =
            binomial;
        assert!(bin_fn(&kc, 5.0, 0.5, &[4], DType::Int32).is_ok());
        let orth_fn: fn(&CoreIrValue, usize, &[usize], DType) -> Result<CoreIrValue, CoreIrError> =
            orthogonal;
        assert!(orth_fn(&kc, 3, &[], DType::Float32).is_ok());
        let ball_fn: fn(
            &CoreIrValue,
            usize,
            f64,
            &[usize],
            DType,
        ) -> Result<CoreIrValue, CoreIrError> = ball;
        assert!(ball_fn(&kc, 3, 2.0, &[4], DType::Float32).is_ok());
        let cat_fn: fn(
            &CoreIrValue,
            &CoreIrValue,
            isize,
            Option<&[usize]>,
        ) -> Result<CoreIrValue, CoreIrError> = categorical;
        let logits_core: CoreIrValue = Arc::new(HostArray::from_vec_f32(vec![0.0, 1.0, 2.0]));
        assert!(cat_fn(&kc, &logits_core, -1, Some(&[4])).is_ok());
        let mult_fn: fn(
            &CoreIrValue,
            i64,
            &CoreIrValue,
            Option<&[usize]>,
            DType,
        ) -> Result<CoreIrValue, CoreIrError> = multinomial;
        let p_core: CoreIrValue = Arc::new(HostArray::from_vec_f32(vec![0.2, 0.3, 0.5]));
        assert!(mult_fn(&kc, 10, &p_core, Some(&[3]), DType::Int32).is_ok());
    }
}
