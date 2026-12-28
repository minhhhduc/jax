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

/// Operand trait for `jnp::linalg::lstsq` returning `(Array, Array, Array, Array)` or `Result<(CoreIrValue, CoreIrValue, CoreIrValue, CoreIrValue), CoreIrError>`.
#[doc(hidden)]
pub trait LinalgTuple4: NumpyOperand {
    type Tuple4Output;
    fn finish_tuple4(
        result: Result<(CoreIrValue, CoreIrValue, CoreIrValue, CoreIrValue), CoreIrError>,
    ) -> Self::Tuple4Output;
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
            impl LinalgTuple4 for $ty {
                type Tuple4Output =
                    Result<(CoreIrValue, CoreIrValue, CoreIrValue, CoreIrValue), CoreIrError>;
                fn finish_tuple4(result: Self::Tuple4Output) -> Self::Tuple4Output {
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
            impl LinalgTuple4 for $ty {
                type Tuple4Output = (crate::Array, crate::Array, crate::Array, crate::Array);
                fn finish_tuple4(
                    result: Result<(CoreIrValue, CoreIrValue, CoreIrValue, CoreIrValue), CoreIrError>,
                ) -> Self::Tuple4Output {
                    crate::array::or_panic(result.and_then(|(x, res, rank, s)| {
                        Ok((
                            crate::Array::from_core(x)?,
                            crate::Array::from_core(res)?,
                            crate::Array::from_core(rank)?,
                            crate::Array::from_core(s)?,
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

linalg_unary!(det, inv, cholesky, eigvals, eigvalsh, trace, matrix_transpose);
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

pub fn matrix_norm<A: NumpyOperand + ?Sized>(
    x: &A,
    ord: Option<&str>,
    keepdims: bool,
) -> A::Output {
    A::finish(
        x.core_value()
            .and_then(|v| crate::_src::numpy::linalg::matrix_norm(&v, ord, keepdims)),
    )
}

pub fn vector_norm<A: NumpyOperand + ?Sized>(
    x: &A,
    ord: Option<&str>,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> A::Output {
    A::finish(
        x.core_value()
            .and_then(|v| crate::_src::numpy::linalg::vector_norm(&v, ord, axis, keepdims)),
    )
}

pub fn matrix_power<A: NumpyOperand + ?Sized>(a: &A, n: i64) -> A::Output {
    A::finish(a.core_value().and_then(|v| crate::_src::numpy::linalg::matrix_power(&v, n)))
}

pub fn matrix_rank<A: NumpyOperand + ?Sized>(m: &A, rtol: Option<f64>) -> A::Output {
    A::finish(
        m.core_value()
            .and_then(|v| crate::_src::numpy::linalg::matrix_rank(&v, rtol)),
    )
}

pub fn cond<A: NumpyOperand + ?Sized>(x: &A, p: Option<&str>) -> A::Output {
    A::finish(
        x.core_value()
            .and_then(|v| crate::_src::numpy::linalg::cond(&v, p)),
    )
}

pub fn pinv<A: NumpyOperand + ?Sized>(a: &A, rcond: Option<f64>) -> A::Output {
    A::finish(
        a.core_value()
            .and_then(|v| crate::_src::numpy::linalg::pinv(&v, rcond)),
    )
}

pub fn multi_dot<A: NumpyOperand + ?Sized>(arrays: &[&A]) -> A::Output {
    A::finish((|| {
        let vals: Vec<CoreIrValue> = arrays
            .iter()
            .map(|a| a.core_value())
            .collect::<Result<Vec<_>, _>>()?;
        crate::_src::numpy::linalg::multi_dot(&vals)
    })())
}

pub fn tensorinv<A: NumpyOperand + ?Sized>(a: &A, ind: usize) -> A::Output {
    A::finish(
        a.core_value()
            .and_then(|v| crate::_src::numpy::linalg::tensorinv(&v, ind)),
    )
}

pub fn tensorsolve<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(
    a: &A,
    b: &B,
    axes: Option<&[isize]>,
) -> A::Output {
    A::finish((|| {
        let av = a.core_value()?;
        let bv = b.core_value()?;
        crate::_src::numpy::linalg::tensorsolve(&av, &bv, axes)
    })())
}

pub fn diagonal<A: NumpyOperand + ?Sized>(a: &A, offset: isize) -> A::Output {
    A::finish(a.core_value().and_then(|v| crate::_src::numpy::linalg::diagonal(&v, offset)))
}

pub fn eig<A: LinalgTuple2 + ?Sized>(a: &A) -> A::Tuple2Output {
    A::finish_tuple2(a.core_value().and_then(|v| crate::_src::numpy::linalg::eig(&v)))
}

pub fn slogdet<A: LinalgTuple2 + ?Sized>(a: &A) -> A::Tuple2Output {
    A::finish_tuple2(a.core_value().and_then(|v| crate::_src::numpy::linalg::slogdet(&v)))
}

pub fn lstsq<A: LinalgTuple4 + ?Sized, B: NumpyOperand + ?Sized>(
    a: &A,
    b: &B,
    rcond: Option<f64>,
) -> A::Tuple4Output {
    A::finish_tuple4((|| {
        let av = a.core_value()?;
        let bv = b.core_value()?;
        crate::_src::numpy::linalg::lstsq(&av, &bv, rcond)
    })())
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
            crate::_src::ndarray_host::NdArrayValue::from_storage(
                vec![2, 2],
                crate::_src::ndarray_host::NdArrayStorage::F32(vec![4.0, 2.0, 2.0, 3.0]),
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

    #[test]
    fn new_linalg_ops_cover_array_core_and_fn_pointers() {
        // 1. eig & eigvals (real matrix with complex eigenvalues: 90-deg rotation [[0,-1],[1,0]])
        let rot = crate::numpy::array([[0.0_f32, -1.0], [1.0, 0.0]]);
        let (w, v) = eig(&rot);
        assert_eq!(w.shape(), &[2]);
        assert_eq!(v.shape(), &[2, 2]);
        let w_host = w.to_host().unwrap();
        let w_c64 = match w_host.storage() {
            crate::_src::ndarray_host::NdArrayStorage::C64(vals) => vals.clone(),
            other => panic!("expected C64 eigenvalues, got {other:?}"),
        };
        assert!((w_c64[0].re).abs() < 1e-5 && (w_c64[0].im.abs() - 1.0).abs() < 1e-5);
        assert!((w_c64[1].re).abs() < 1e-5 && (w_c64[1].im.abs() - 1.0).abs() < 1e-5);

        let w_only = eigvals(&rot);
        assert_eq!(w_only.shape(), &[2]);

        // 2. pinv (rectangular 3x2 full-column-rank matrix: pinv(A) @ A == I_2)
        let rect = crate::numpy::array([[1.0_f32, 0.0], [0.0, 2.0], [0.0, 0.0]]);
        let p = pinv(&rect, None);
        assert_eq!(p.shape(), &[2, 3]);
        let id2 = matmul(&p, &rect).as_f32_vec().unwrap();
        assert!((id2[0] - 1.0).abs() < 1e-5 && id2[1].abs() < 1e-5);
        assert!(id2[2].abs() < 1e-5 && (id2[3] - 1.0).abs() < 1e-5);

        // 3. lstsq (overdetermined system: min ||[1, 1; 1, 2; 1, 3] x - [1, 2, 2]||^2)
        let a_ls = crate::numpy::array([[1.0_f32, 1.0], [1.0, 2.0], [1.0, 3.0]]);
        let b_ls = crate::numpy::array([1.0_f32, 2.0, 2.0]);
        let (x, residuals, rank, s) = lstsq(&a_ls, &b_ls, None);
        assert_eq!(x.shape(), &[2]);
        let xv = x.as_f32_vec().unwrap();
        assert!((xv[0] - (2.0 / 3.0)).abs() < 1e-4);
        assert!((xv[1] - 0.5).abs() < 1e-4);
        assert_eq!(residuals.shape(), &[1]);
        assert!((residuals.as_f32_vec().unwrap()[0] - (1.0 / 6.0)).abs() < 1e-4);
        assert_eq!(rank.as_i32_vec().unwrap(), vec![2]);
        assert_eq!(s.shape(), &[2]);

        // 4. matrix_norm & vector_norm
        let m = crate::numpy::array([[3.0_f32, -4.0], [0.0, 0.0]]);
        assert!((matrix_norm(&m, None, false).as_f32_vec().unwrap()[0] - 5.0).abs() < 1e-5);
        assert!((matrix_norm(&m, Some("inf"), false).as_f32_vec().unwrap()[0] - 7.0).abs() < 1e-5);
        // vector_norm on 2D with ord="1" sums all |x_ij| = 7.0 (unlike matrix 1-norm = 4.0)
        assert!((vector_norm(&m, Some("1"), None, false).as_f32_vec().unwrap()[0] - 7.0).abs() < 1e-5);
        assert!((matrix_norm(&m, Some("1"), false).as_f32_vec().unwrap()[0] - 4.0).abs() < 1e-5);

        // 5. matrix_rank
        let rank1 = crate::numpy::array([[1.0_f32, 2.0], [2.0, 4.0]]);
        assert_eq!(matrix_rank(&rank1, None).as_i32_vec().unwrap(), vec![1]);
        assert_eq!(matrix_rank(&rot, None).as_i32_vec().unwrap(), vec![2]);

        // 6. cond
        let diag_m = crate::numpy::array([[4.0_f32, 0.0], [0.0, 1.0]]);
        assert!((cond(&diag_m, None).as_f32_vec().unwrap()[0] - 4.0).abs() < 1e-5);
        assert!((cond(&diag_m, Some("1")).as_f32_vec().unwrap()[0] - 4.0).abs() < 1e-5);
        assert!((cond(&diag_m, Some("inf")).as_f32_vec().unwrap()[0] - 4.0).abs() < 1e-5);
        assert!((cond(&diag_m, Some("-2")).as_f32_vec().unwrap()[0] - 0.25).abs() < 1e-5);
        assert!((cond(&diag_m, Some("fro")).as_f32_vec().unwrap()[0] - 4.25).abs() < 1e-4);

        // 7. multi_dot
        let a = crate::numpy::array([[1.0_f32, 2.0], [3.0, 4.0]]);
        let b = crate::numpy::array([[2.0_f32, 0.0], [0.0, 2.0]]);
        let c = crate::numpy::array([1.0_f32, 1.0]);
        let md = multi_dot(&[&a, &b, &c]);
        assert_eq!(md.shape(), &[2]);
        assert!((md.as_f32_vec().unwrap()[0] - 6.0).abs() < 1e-5);
        assert!((md.as_f32_vec().unwrap()[1] - 14.0).abs() < 1e-5);

        // 8. tensorinv & tensorsolve (2x2x2x2 diagonal tensor)
        let id4 = crate::numpy::reshape(
            &crate::numpy::array([
                [2.0_f32, 0.0, 0.0, 0.0],
                [0.0, 4.0, 0.0, 0.0],
                [0.0, 0.0, 5.0, 0.0],
                [0.0, 0.0, 0.0, 10.0],
            ]),
            &[2, 2, 2, 2],
        );
        let tinv = tensorinv(&id4, 2);
        assert_eq!(tinv.shape(), &[2, 2, 2, 2]);
        let tinv_vals = tinv.as_f32_vec().unwrap();
        assert!((tinv_vals[0] - 0.5).abs() < 1e-5);
        assert!((tinv_vals[5] - 0.25).abs() < 1e-5);
        assert!((tinv_vals[10] - 0.2).abs() < 1e-5);
        assert!((tinv_vals[15] - 0.1).abs() < 1e-5);

        let rhs2d = crate::numpy::array([[2.0_f32, 8.0], [15.0, 40.0]]);
        let tsol = tensorsolve(&id4, &rhs2d, None);
        assert_eq!(tsol.shape(), &[2, 2]);
        let ts = tsol.as_f32_vec().unwrap();
        assert!((ts[0] - 1.0).abs() < 1e-4 && (ts[1] - 2.0).abs() < 1e-4);
        assert!((ts[2] - 3.0).abs() < 1e-4 && (ts[3] - 4.0).abs() < 1e-4);

        // Higher-ranked fn-pointer &CoreIrValue backwards compatibility
        let diag_core: CoreIrValue = Arc::new(
            crate::_src::ndarray_host::NdArrayValue::from_storage(
                vec![2, 2],
                crate::_src::ndarray_host::NdArrayStorage::F32(vec![4.0, 0.0, 0.0, 1.0]),
            )
            .unwrap(),
        );
        let eig_fn: fn(&CoreIrValue) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> = eig;
        assert!(eig_fn(&diag_core).is_ok());
        let eigvals_fn: fn(&CoreIrValue) -> Result<CoreIrValue, CoreIrError> = eigvals;
        assert!(eigvals_fn(&diag_core).is_ok());
        let pinv_fn: fn(&CoreIrValue, Option<f64>) -> Result<CoreIrValue, CoreIrError> = pinv;
        assert!(pinv_fn(&diag_core, None).is_ok());
        let lstsq_fn: fn(
            &CoreIrValue,
            &CoreIrValue,
            Option<f64>,
        ) -> Result<(CoreIrValue, CoreIrValue, CoreIrValue, CoreIrValue), CoreIrError> = lstsq;
        let b_core: CoreIrValue = Arc::new(
            crate::_src::ndarray_host::NdArrayValue::from_storage(
                vec![2],
                crate::_src::ndarray_host::NdArrayStorage::F32(vec![4.0, 1.0]),
            )
            .unwrap(),
        );
        assert!(lstsq_fn(&diag_core, &b_core, None).is_ok());
        let mnorm_fn: fn(&CoreIrValue, Option<&str>, bool) -> Result<CoreIrValue, CoreIrError> =
            matrix_norm;
        assert!(mnorm_fn(&diag_core, None, false).is_ok());
        let vnorm_fn: fn(
            &CoreIrValue,
            Option<&str>,
            Option<&[isize]>,
            bool,
        ) -> Result<CoreIrValue, CoreIrError> = vector_norm;
        assert!(vnorm_fn(&diag_core, Some("1"), None, false).is_ok());
        let rank_fn: fn(&CoreIrValue, Option<f64>) -> Result<CoreIrValue, CoreIrError> = matrix_rank;
        assert!(rank_fn(&diag_core, None).is_ok());
        let cond_fn: fn(&CoreIrValue, Option<&str>) -> Result<CoreIrValue, CoreIrError> = cond;
        assert!(cond_fn(&diag_core, None).is_ok());
        let mdot_fn: fn(&[&CoreIrValue]) -> Result<CoreIrValue, CoreIrError> = multi_dot;
        assert!(mdot_fn(&[&diag_core, &diag_core]).is_ok());
        let tinv_fn: fn(&CoreIrValue, usize) -> Result<CoreIrValue, CoreIrError> = tensorinv;
        assert!(tinv_fn(&diag_core, 1).is_ok());
        let tsol_fn: fn(
            &CoreIrValue,
            &CoreIrValue,
            Option<&[isize]>,
        ) -> Result<CoreIrValue, CoreIrError> = tensorsolve;
        assert!(tsol_fn(&diag_core, &b_core, None).is_ok());
    }
}
