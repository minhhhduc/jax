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

/// `keys_shaped_array`: logical shape of a key array.
pub fn keys_shape(key: &CoreIrValue) -> Result<Vec<usize>, CoreIrError> {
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
    key_data(),
    wrap_key_data(),
);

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
}
