//! Compatibility facade for the internal `jax/_src/numpy/linalg` module.

use crate::_src::core::{CoreIrError, CoreIrValue};

pub use crate::_src::numpy::linalg::*;
use crate::numpy::NumpyOperand;

/// Operand trait for `jnp::linalg::slogdet` returning `(Array, Array)` or `Result<(CoreIrValue, CoreIrValue), CoreIrError>`.
#[doc(hidden)]
pub trait LinalgTuple2: NumpyOperand {
    type Tuple2Output;
    fn finish_tuple2(
        result: Result<(CoreIrValue, CoreIrValue), CoreIrError>,
    ) -> Self::Tuple2Output;
}

/// Operand trait for `jnp::linalg::qr` returning `(Option<Array>, Array)` or `Result<(Option<CoreIrValue>, CoreIrValue), CoreIrError>`.
#[doc(hidden)]
pub trait LinalgOptFirstTuple2: NumpyOperand {
    type OptFirstTuple2Output;
    fn finish_opt_first_tuple2(
        result: Result<(Option<CoreIrValue>, CoreIrValue), CoreIrError>,
    ) -> Self::OptFirstTuple2Output;
}

/// Operand trait for `jnp::linalg::eigh` returning `(Array, Option<Array>)` or `Result<(CoreIrValue, Option<CoreIrValue>), CoreIrError>`.
#[doc(hidden)]
pub trait LinalgOptSecondTuple2: NumpyOperand {
    type OptSecondTuple2Output;
    fn finish_opt_second_tuple2(
        result: Result<(CoreIrValue, Option<CoreIrValue>), CoreIrError>,
    ) -> Self::OptSecondTuple2Output;
}

/// Operand trait for `jnp::linalg::svd` returning `(Option<Array>, Array, Option<Array>)` or `Result<(Option<CoreIrValue>, CoreIrValue, Option<CoreIrValue>), CoreIrError>`.
#[doc(hidden)]
pub trait LinalgOptTuple3: NumpyOperand {
    type OptTuple3Output;
    fn finish_opt_tuple3(
        result: Result<(Option<CoreIrValue>, CoreIrValue, Option<CoreIrValue>), CoreIrError>,
    ) -> Self::OptTuple3Output;
}

macro_rules! impl_linalg_tuples_core {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl LinalgTuple2 for $ty {
                type Tuple2Output = Result<(CoreIrValue, CoreIrValue), CoreIrError>;
                fn finish_tuple2(result: Self::Tuple2Output) -> Self::Tuple2Output {
                    result
                }
            }
            impl LinalgOptFirstTuple2 for $ty {
                type OptFirstTuple2Output = Result<(Option<CoreIrValue>, CoreIrValue), CoreIrError>;
                fn finish_opt_first_tuple2(
                    result: Self::OptFirstTuple2Output,
                ) -> Self::OptFirstTuple2Output {
                    result
                }
            }
            impl LinalgOptSecondTuple2 for $ty {
                type OptSecondTuple2Output = Result<(CoreIrValue, Option<CoreIrValue>), CoreIrError>;
                fn finish_opt_second_tuple2(
                    result: Self::OptSecondTuple2Output,
                ) -> Self::OptSecondTuple2Output {
                    result
                }
            }
            impl LinalgOptTuple3 for $ty {
                type OptTuple3Output =
                    Result<(Option<CoreIrValue>, CoreIrValue, Option<CoreIrValue>), CoreIrError>;
                fn finish_opt_tuple3(result: Self::OptTuple3Output) -> Self::OptTuple3Output {
                    result
                }
            }
        )+
    };
}

macro_rules! impl_linalg_tuples_array {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl LinalgTuple2 for $ty {
                type Tuple2Output = (crate::Array, crate::Array);
                fn finish_tuple2(
                    result: Result<(CoreIrValue, CoreIrValue), CoreIrError>,
                ) -> Self::Tuple2Output {
                    crate::array::or_panic(result.and_then(|(a, b)| {
                        Ok((crate::Array::from_core(a)?, crate::Array::from_core(b)?))
                    }))
                }
            }
            impl LinalgOptFirstTuple2 for $ty {
                type OptFirstTuple2Output = (Option<crate::Array>, crate::Array);
                fn finish_opt_first_tuple2(
                    result: Result<(Option<CoreIrValue>, CoreIrValue), CoreIrError>,
                ) -> Self::OptFirstTuple2Output {
                    crate::array::or_panic(result.and_then(|(a, b)| {
                        Ok((
                            a.map(crate::Array::from_core).transpose()?,
                            crate::Array::from_core(b)?,
                        ))
                    }))
                }
            }
            impl LinalgOptSecondTuple2 for $ty {
                type OptSecondTuple2Output = (crate::Array, Option<crate::Array>);
                fn finish_opt_second_tuple2(
                    result: Result<(CoreIrValue, Option<CoreIrValue>), CoreIrError>,
                ) -> Self::OptSecondTuple2Output {
                    crate::array::or_panic(result.and_then(|(a, b)| {
                        Ok((
                            crate::Array::from_core(a)?,
                            b.map(crate::Array::from_core).transpose()?,
                        ))
                    }))
                }
            }
            impl LinalgOptTuple3 for $ty {
                type OptTuple3Output = (Option<crate::Array>, crate::Array, Option<crate::Array>);
                fn finish_opt_tuple3(
                    result: Result<(Option<CoreIrValue>, CoreIrValue, Option<CoreIrValue>), CoreIrError>,
                ) -> Self::OptTuple3Output {
                    crate::array::or_panic(result.and_then(|(u, s, vt)| {
                        Ok((
                            u.map(crate::Array::from_core).transpose()?,
                            crate::Array::from_core(s)?,
                            vt.map(crate::Array::from_core).transpose()?,
                        ))
                    }))
                }
            }
        )+
    };
}

impl_linalg_tuples_core!(CoreIrValue, &CoreIrValue, crate::JaxValue, &crate::JaxValue);
impl_linalg_tuples_array!(crate::Array, &crate::Array);

macro_rules! linalg_unary {
    ($($name:ident),+ $(,)?) => {
        $(
            pub fn $name<A: NumpyOperand + ?Sized>(a: &A) -> A::Output {
                A::finish(a.core_value().and_then(|v| crate::_src::numpy::linalg::$name(&v)))
            }
        )+
    };
}

macro_rules! linalg_binary {
    ($($name:ident => $target:ident),+ $(,)?) => {
        $(
            pub fn $name<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(a: &A, b: &B) -> A::Output {
                A::finish((|| {
                    let av = a.core_value()?;
                    let bv = b.core_value()?;
                    crate::_src::numpy::linalg::$target(&av, &bv)
                })())
            }
        )+
    };
}

linalg_unary!(det, inv, cholesky, eigvalsh, trace, matrix_transpose);
linalg_binary!(
    solve => solve,
    cross => cross,
    outer => outer,
    vecdot => vecdot,
    matmul => matmul_,
);

pub fn norm<A: NumpyOperand + ?Sized>(
    x: &A,
    ord: Option<&str>,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> A::Output {
    A::finish(x.core_value().and_then(|v| crate::_src::numpy::linalg::norm(&v, ord, axis, keepdims)))
}

pub fn matrix_power<A: NumpyOperand + ?Sized>(a: &A, n: i64) -> A::Output {
    A::finish(a.core_value().and_then(|v| crate::_src::numpy::linalg::matrix_power(&v, n)))
}

pub fn diagonal<A: NumpyOperand + ?Sized>(a: &A, offset: isize) -> A::Output {
    A::finish(a.core_value().and_then(|v| crate::_src::numpy::linalg::diagonal(&v, offset)))
}

pub fn slogdet<A: LinalgTuple2 + ?Sized>(a: &A) -> A::Tuple2Output {
    A::finish_tuple2(a.core_value().and_then(|v| crate::_src::numpy::linalg::slogdet(&v)))
}

pub fn qr<A: LinalgOptFirstTuple2 + ?Sized>(a: &A, mode: &str) -> A::OptFirstTuple2Output {
    A::finish_opt_first_tuple2(a.core_value().and_then(|v| crate::_src::numpy::linalg::qr(&v, mode)))
}

pub fn eigh<A: LinalgOptSecondTuple2 + ?Sized>(a: &A) -> A::OptSecondTuple2Output {
    A::finish_opt_second_tuple2(a.core_value().and_then(|v| crate::_src::numpy::linalg::eigh(&v)))
}

pub fn svd<A: LinalgOptTuple3 + ?Sized>(
    a: &A,
    full_matrices: bool,
    compute_uv: bool,
) -> A::OptTuple3Output {
    A::finish_opt_tuple3(
        a.core_value()
            .and_then(|v| crate::_src::numpy::linalg::svd(&v, full_matrices, compute_uv)),
    )
}

pub const NUMPY_LINALG_PUBLIC_EXPORTS: &[&str] = &[
    "cholesky",
    "cond",
    "cross",
    "det",
    "diagonal",
    "eig",
    "eigh",
    "eigvals",
    "eigvalsh",
    "inv",
    "lstsq",
    "matmul",
    "matrix_norm",
    "matrix_power",
    "matrix_rank",
    "matrix_transpose",
    "multi_dot",
    "norm",
    "outer",
    "pinv",
    "qr",
    "slogdet",
    "solve",
    "svd",
    "svdvals",
    "tensordot",
    "tensorinv",
    "tensorsolve",
    "trace",
    "vecdot",
    "vector_norm",
];

pub fn has_linalg_export(name: &str) -> bool {
    NUMPY_LINALG_PUBLIC_EXPORTS.contains(&name)
}

pub fn native_boundary(operation: &'static str) -> CoreIrError {
    CoreIrError::UnsupportedProvider { operation }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn tuple_decompositions_support_array_and_core_value() {
        let spd = crate::numpy::array([[4.0_f32, 2.0], [2.0, 3.0]]);

        let (sign, logabs) = slogdet(&spd);
        assert!((sign.as_f32_vec().unwrap()[0] - 1.0).abs() < 1e-5);
        assert!((logabs.as_f32_vec().unwrap()[0] - 8.0_f32.ln()).abs() < 1e-4);

        let (q, r) = qr(&spd, "reduced");
        assert_eq!(q.unwrap().shape(), &[2, 2]);
        assert_eq!(r.shape(), &[2, 2]);
        let (q_none, r_only) = qr(&spd, "r");
        assert!(q_none.is_none());
        assert_eq!(r_only.shape(), &[2, 2]);

        let (w, v) = eigh(&spd);
        assert_eq!(w.shape(), &[2]);
        assert_eq!(v.unwrap().shape(), &[2, 2]);

        let (u, s, vt) = svd(&spd, false, true);
        assert_eq!(u.unwrap().shape(), &[2, 2]);
        assert_eq!(s.shape(), &[2]);
        assert_eq!(vt.unwrap().shape(), &[2, 2]);

        let (u_none, s_only, vt_none) = svd(&spd, false, false);
        assert!(u_none.is_none());
        assert_eq!(s_only.shape(), &[2]);
        assert!(vt_none.is_none());

        // Backwards-compatibility for &CoreIrValue and higher-ranked fn pointers
        let spd_core: CoreIrValue = Arc::new(
            crate::_src::host_array::HostArray::from_storage(
                vec![2, 2],
                crate::_src::host_array::HostStorage::F32(vec![4.0, 2.0, 2.0, 3.0]),
            )
            .unwrap(),
        );
        let slogdet_fn: fn(&CoreIrValue) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> =
            slogdet;
        assert!(slogdet_fn(&spd_core).is_ok());
        let qr_fn: fn(&CoreIrValue, &str) -> Result<(Option<CoreIrValue>, CoreIrValue), CoreIrError> =
            qr;
        assert!(qr_fn(&spd_core, "reduced").is_ok());
        let eigh_fn: fn(&CoreIrValue) -> Result<(CoreIrValue, Option<CoreIrValue>), CoreIrError> =
            eigh;
        assert!(eigh_fn(&spd_core).is_ok());
        let svd_fn: fn(
            &CoreIrValue,
            bool,
            bool,
        ) -> Result<
            (Option<CoreIrValue>, CoreIrValue, Option<CoreIrValue>),
            CoreIrError,
        > = svd;
        assert!(svd_fn(&spd_core, false, true).is_ok());
    }
}
