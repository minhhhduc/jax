//! Compatibility facade for the internal `jax/_src/numpy/linalg` module.

use crate::_src::core::CoreIrError;

pub use crate::_src::numpy::linalg::*;
use crate::numpy::NumpyOperand;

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
