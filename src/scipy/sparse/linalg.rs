//! Port of `jax/_src/scipy/sparse/linalg.py` (iterative solvers).
//!
//! The source accepts a linear operator as a callable; this crate represents
//! the operator as a dense host matrix (`A @ x`), which covers the matrix case
//! the source documents. Callable operators are a representation seam and are
//! not accepted here.

use std::sync::Arc;

use ndarray::{ArrayView1, ArrayView2};

use crate::_src::dtypes::DType;
use crate::_src::core::{value_error, CoreIrError, CoreIrValue};
use crate::_src::host_array::{HostArray, Num, num_to_f64, nums_to_storage, storage_to_nums};


/// GMRES's source-level solver selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GmresSolveMethod {
    Incremental,
    Batched,
}

impl Default for GmresSolveMethod {
    fn default() -> Self {
        Self::Batched
    }
}

impl GmresSolveMethod {
    pub fn parse(value: &str) -> Result<Self, CoreIrError> {
        match value {
            "incremental" => Ok(Self::Incremental),
            "batched" => Ok(Self::Batched),
            _ => Err(value_error(format!(
                "invalid solve_method {value}, must be either 'incremental' or 'batched'"
            ))),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Incremental => "incremental",
            Self::Batched => "batched",
        }
    }
}

/// Shared keyword defaults for `cg`, `bicgstab`, and `gmres`.
#[derive(Clone, Copy, Debug)]
pub struct IterativeSolveOptions {
    pub tol: f64,
    pub atol: f64,
    pub maxiter: Option<usize>,
    pub restart: usize,
    pub solve_method: GmresSolveMethod,
}

impl Default for IterativeSolveOptions {
    fn default() -> Self {
        Self {
            tol: 1e-5,
            atol: 0.0,
            maxiter: None,
            restart: 20,
            solve_method: GmresSolveMethod::default(),
        }
    }
}

impl IterativeSolveOptions {
    pub fn restart_for(self, size: usize) -> Result<usize, CoreIrError> {
        if self.restart == 0 {
            return Err(value_error("gmres restart must be positive"));
        }
        Ok(self.restart.min(size))
    }
}

fn host(array: &CoreIrValue) -> Result<&HostArray, CoreIrError> {
    (&**array as &dyn std::any::Any)
        .downcast_ref::<HostArray>()
        .ok_or_else(|| value_error("expected a host array"))
}

fn values(array: &HostArray) -> Vec<f64> {
    storage_to_nums(array.storage())
        .into_iter()
        .map(num_to_f64)
        .collect()
}

fn matvec(matrix: &[f64], vector: &[f64], n: usize) -> Vec<f64> {
    ArrayView2::from_shape((n, n), matrix)
        .expect("validated square matrix storage")
        .dot(&ArrayView1::from(vector))
        .to_vec()
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    ArrayView1::from(left).dot(&ArrayView1::from(right))
}

fn norm(vector: &[f64]) -> f64 {
    dot(vector, vector).sqrt()
}

#[doc(hidden)]
pub trait SparseLinalgOperand: crate::numpy::NumpyOperand {
    type SolveOutput;
    fn finish_solve(
        r: Result<(CoreIrValue, Option<CoreIrValue>), CoreIrError>,
    ) -> Self::SolveOutput;
}

macro_rules! impl_core_sparse_linalg_operand {
    ($($ty:ty),*) => {
        $(
            impl SparseLinalgOperand for $ty {
                type SolveOutput = Result<(CoreIrValue, Option<CoreIrValue>), CoreIrError>;
                fn finish_solve(r: Self::SolveOutput) -> Self::SolveOutput {
                    r
                }
            }
        )*
    };
}
impl_core_sparse_linalg_operand!(CoreIrValue, &CoreIrValue, crate::JaxValue, &crate::JaxValue);

macro_rules! impl_array_sparse_linalg_operand {
    ($($ty:ty),*) => {
        $(
            impl SparseLinalgOperand for $ty {
                type SolveOutput = (crate::Array, Option<crate::Array>);
                fn finish_solve(
                    r: Result<(CoreIrValue, Option<CoreIrValue>), CoreIrError>,
                ) -> Self::SolveOutput {
                    crate::array::or_panic(r.and_then(|(x, info)| {
                        Ok((
                            crate::Array::from_core(x)?,
                            info.map(crate::Array::from_core).transpose()?,
                        ))
                    }))
                }
            }
        )*
    };
}
impl_array_sparse_linalg_operand!(crate::Array, &crate::Array);

/// `jax.scipy.sparse.linalg.cg`: conjugate gradient for `A x = b`.
///
/// Returns `(x, info)` with `info = None`, matching the source's placeholder.
pub fn cg<A: SparseLinalgOperand + ?Sized, B: crate::numpy::NumpyOperand + ?Sized>(
    a: &A,
    b: &B,
    tol: f64,
    atol: f64,
    maxiter: Option<usize>,
) -> A::SolveOutput {
    A::finish_solve((|| cg_core(&a.core_value()?, &b.core_value()?, tol, atol, maxiter))())
}

fn cg_core(
    a: &CoreIrValue,
    b: &CoreIrValue,
    tol: f64,
    atol: f64,
    maxiter: Option<usize>,
) -> Result<(CoreIrValue, Option<CoreIrValue>), CoreIrError> {
    // Port of `jax/_src/scipy/sparse/linalg.py::_cg_solve` (identity preconditioner) over a
    // `lax.while_loop`, so it traces and compiles: squared-residual tolerance
    // `atol2 = max(tol^2 * vdot(b, b), atol^2)`, `alpha` zeroed when `pAp <= 0`, and the loop
    // stops on `gamma <= atol2` or `k == maxiter`.
    use crate::_src::lax::lax;
    use crate::_src::numpy::lax_numpy as jnp;
    let matrix_shape = crate::_src::lax::eval::host_shape(a)?;
    let rhs_shape = crate::_src::lax::eval::host_shape(b)?;
    if matrix_shape.len() != 2 || matrix_shape[0] != matrix_shape[1] {
        return Err(value_error("cg requires a square matrix operator"));
    }
    let n = matrix_shape[0];
    let vector_length: usize = rhs_shape.iter().product();
    if vector_length != n {
        return Err(value_error(format!(
            "cg shapes are incompatible: A is {n}x{n}, b has shape {rhs_shape:?}"
        )));
    }
    let dtype = crate::_src::dtypes::to_inexact_dtype(
        crate::_src::numpy::lax_numpy::value_dtype(a)?
            .max(crate::_src::numpy::lax_numpy::value_dtype(b)?),
    );
    let matrix = jnp::astype(a, dtype)?;
    let rhs = jnp::reshape(&jnp::astype(b, dtype)?, &[n as isize])?;
    let iterations = maxiter.unwrap_or(10 * n) as i64;
    let scalar = |value: f64| -> Result<CoreIrValue, CoreIrError> {
        cg_scalar(value, dtype)
    };
    let zero = scalar(0.0)?;
    let tol2 = tol * tol;
    let bs = crate::_src::numpy::reductions::sum(
        &jnp::binary(lax::mul_p(), &rhs, &rhs)?,
        None,
        false,
    )?;
    let atol2 = crate::_src::numpy::ufuncs::maximum(
        &jnp::binary(lax::mul_p(), &bs, &scalar(tol2)?)?,
        &scalar(atol * atol)?,
    )?;
    let x0 = jnp::broadcast_to(&zero, &[n])?;
    let r0 = CoreIrValue::clone(&rhs);
    let p0 = CoreIrValue::clone(&rhs);
    let gamma0 = bs;
    let k0 = cg_scalar(0.0, DType::Int32)?;
    let aval = |shape: &[usize], dt: DType| {
        crate::_src::core::ShapedArray::new(
            shape.iter().map(|&dim| num_bigint::BigInt::from(dim)).collect(),
            dt,
            false,
        )
    };
    let vector = aval(&[n], dtype);
    let scalar_aval = aval(&[], dtype);
    let counter_aval = aval(&[], DType::Int32);
    let matrix_aval = aval(&matrix_shape, dtype);
    // Carry: (x, r, gamma, p, k, A, b, atol2)
    let avals = vec![
        vector.clone(),
        vector.clone(),
        scalar_aval.clone(),
        vector.clone(),
        counter_aval.clone(),
        matrix_aval.clone(),
        vector.clone(),
        scalar_aval.clone(),
    ];
    let (cond_jaxpr, _) = crate::_src::api::trace_to_jaxpr(
        move |args| {
            let bound = cg_scalar(iterations as f64, DType::Int32)?;
            let gamma_positive = jnp::binary(lax::gt_p(), &args[2], &args[7])?;
            let within = jnp::binary(lax::lt_p(), &args[4], &bound)?;
            Ok(vec![crate::_src::numpy::ufuncs::logical_and(
                &gamma_positive,
                &within,
            )?])
        },
        &avals,
    )?;
    let (body_jaxpr, _) = crate::_src::api::trace_to_jaxpr(
        move |args| {
            let (x, r, gamma, p, k) = (&args[0], &args[1], &args[2], &args[3], &args[4]);
            let (matrix, atol2) = (&args[5], &args[7]);
            let ap = lax::dot(matrix, p, None)?;
            let pap = crate::_src::numpy::reductions::sum(
                &jnp::binary(lax::mul_p(), p, &ap)?,
                None,
                false,
            )?;
            let positive = jnp::binary(lax::gt_p(), &pap, &zero)?;
            let alpha = jnp::where_(
                &positive,
                &jnp::binary(lax::div_p(), gamma, &pap)?,
                &zero,
            )?;
            let next_x = jnp::binary(
                lax::add_p(),
                x,
                &jnp::binary(lax::mul_p(), &alpha, p)?,
            )?;
            let next_r = jnp::binary(
                lax::sub_p(),
                r,
                &jnp::binary(lax::mul_p(), &alpha, &ap)?,
            )?;
            let gamma_raw = crate::_src::numpy::reductions::sum(
                &jnp::binary(lax::mul_p(), &next_r, &next_r)?,
                None,
                false,
            )?;
            let next_gamma = jnp::where_(&positive, &gamma_raw, &zero)?;
            let beta = jnp::binary(lax::div_p(), &next_gamma, gamma)?;
            let next_p = jnp::binary(
                lax::add_p(),
                &next_r,
                &jnp::binary(lax::mul_p(), &beta, p)?,
            )?;
            let one = cg_scalar(1.0, DType::Int32)?;
            let next_k = jnp::binary(lax::add_p(), k, &one)?;
            let _ = atol2;
            Ok(vec![
                next_x,
                next_r,
                next_gamma,
                next_p,
                next_k,
                CoreIrValue::clone(matrix),
                CoreIrValue::clone(&args[6]),
                CoreIrValue::clone(&args[7]),
            ])
        },
        &avals,
    )?;
    let outs = lax::while_loop(
        &cond_jaxpr,
        &body_jaxpr,
        0,
        0,
        &[x0, r0, gamma0, p0, k0, matrix, rhs, atol2],
    )?;
    let x = outs
        .into_iter()
        .next()
        .ok_or_else(|| value_error("cg loop lost its solution"))?;
    let solution = jnp::reshape(&x, &rhs_shape.iter().map(|&d| d as isize).collect::<Vec<_>>())?;
    Ok((solution, None))
}

/// Rank-0 constant of `dtype` (float or int32 counters).
fn cg_scalar(value: f64, dtype: DType) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::host_array::HostStorage;
    let storage = match dtype {
        DType::Float64 => HostStorage::F64(vec![value]),
        DType::Int32 => HostStorage::I32(vec![value as i32]),
        DType::Int64 => HostStorage::I64(vec![value as i64]),
        _ => HostStorage::F32(vec![value as f32]),
    };
    let array = HostArray::from_storage(Vec::new(), storage)
        .map_err(|error| value_error(error.to_string()))?;
    Ok(Arc::new(array) as CoreIrValue)
}

/// Contract-shaped `cg` entry point using the source keyword defaults.
pub fn cg_with_options<A: SparseLinalgOperand + ?Sized, B: crate::numpy::NumpyOperand + ?Sized>(
    a: &A,
    b: &B,
    options: IterativeSolveOptions,
) -> A::SolveOutput {
    cg(a, b, options.tol, options.atol, options.maxiter)
}

/// `jax.scipy.sparse.linalg.bicgstab`: biconjugate gradient stabilized.
pub fn bicgstab<A: SparseLinalgOperand + ?Sized, B: crate::numpy::NumpyOperand + ?Sized>(
    a: &A,
    b: &B,
    tol: f64,
    atol: f64,
    maxiter: Option<usize>,
) -> A::SolveOutput {
    A::finish_solve((|| bicgstab_core(&a.core_value()?, &b.core_value()?, tol, atol, maxiter))())
}

fn bicgstab_core(
    a: &CoreIrValue,
    b: &CoreIrValue,
    tol: f64,
    atol: f64,
    maxiter: Option<usize>,
) -> Result<(CoreIrValue, Option<CoreIrValue>), CoreIrError> {
    let matrix_host = host(a)?;
    let rhs_host = host(b)?;
    let matrix_shape = matrix_host.shape().to_vec();
    let rhs_shape = rhs_host.shape().to_vec();
    if matrix_shape.len() != 2 || matrix_shape[0] != matrix_shape[1] {
        return Err(value_error("bicgstab requires a square matrix operator"));
    }
    let n = matrix_shape[0];
    let vector_length: usize = rhs_shape.iter().product();
    if vector_length != n {
        return Err(value_error(format!(
            "bicgstab shapes are incompatible: A is {n}x{n}, b has shape {rhs_shape:?}"
        )));
    }
    let matrix = values(matrix_host);
    let b_values = values(rhs_host);
    let iterations = maxiter.unwrap_or(10 * n);
    let atol2 = (tol * tol * dot(&b_values, &b_values)).max(atol * atol);

    let mut x = vec![0.0; n];
    let mut r = b_values.clone();
    let rhat = r.clone();
    let mut rho = 1.0;
    let mut alpha = 1.0;
    let mut omega = 1.0;
    let mut p = r.clone();
    let mut q = r.clone();
    for _ in 0..iterations {
        let rs = dot(&r, &r);
        if rs <= atol2 {
            break;
        }
        let rho_new = dot(&rhat, &r);
        if rho == 0.0 {
            // Breakdown (`k = -10` in the source): stop iterating.
            break;
        }
        let beta = rho_new / rho * alpha / omega;
        for index in 0..n {
            p[index] = r[index] + beta * (p[index] - omega * q[index]);
        }
        q = matvec(&matrix, &p, n);
        let denominator = dot(&rhat, &q);
        if denominator == 0.0 {
            break;
        }
        alpha = rho_new / denominator;
        let mut s = vec![0.0; n];
        for index in 0..n {
            s[index] = r[index] - alpha * q[index];
        }
        let exit_early = dot(&s, &s) < atol2;
        let t = matvec(&matrix, &s, n);
        let tt = dot(&t, &t);
        omega = if tt == 0.0 { 0.0 } else { dot(&t, &s) / tt };
        for index in 0..n {
            x[index] += alpha * p[index];
            if !exit_early {
                x[index] += omega * s[index];
            }
            r[index] = if exit_early {
                s[index]
            } else {
                s[index] - omega * t[index]
            };
        }
        if omega == 0.0 || alpha == 0.0 {
            break;
        }
        rho = rho_new;
        if exit_early {
            break;
        }
    }
    let result: Vec<Num> = x.iter().map(|&value| Num::F(value)).collect();
    let dtype = if matches!(rhs_host.dtype(), crate::_src::dtypes::DType::Float64) {
        crate::_src::dtypes::DType::Float64
    } else {
        crate::_src::dtypes::DType::Float32
    };
    let x_array = Arc::new(
        HostArray::from_storage(rhs_shape, nums_to_storage(&result, dtype))
            .expect("bicgstab result shape matches the buffer"),
    ) as CoreIrValue;
    Ok((x_array, None))
}

/// Contract-shaped `bicgstab` entry point using the source keyword defaults.
pub fn bicgstab_with_options<
    A: SparseLinalgOperand + ?Sized,
    B: crate::numpy::NumpyOperand + ?Sized,
>(
    a: &A,
    b: &B,
    options: IterativeSolveOptions,
) -> A::SolveOutput {
    bicgstab(a, b, options.tol, options.atol, options.maxiter)
}

fn solve_upper_triangular(r: &[Vec<f64>], rhs: &[f64], k: usize) -> Vec<f64> {
    let mut y = vec![0.0; k];
    for row in (0..k).rev() {
        let mut sum = rhs[row];
        for col in (row + 1)..k {
            sum -= r[row][col] * y[col];
        }
        let diag = r[row][row];
        y[row] = if diag == 0.0 { 0.0 } else { sum / diag };
    }
    y
}

/// `jax.scipy.sparse.linalg.gmres`: restarted generalized minimal residual method.
///
/// Matches the dense host-matrix operator seam used by [`cg`] and [`bicgstab`].
/// Returns `(x, info)` with `info = None`.
pub fn gmres<A: SparseLinalgOperand + ?Sized, B: crate::numpy::NumpyOperand + ?Sized>(
    a: &A,
    b: &B,
    tol: f64,
    atol: f64,
    restart: Option<usize>,
    maxiter: Option<usize>,
) -> A::SolveOutput {
    A::finish_solve((|| gmres_core(&a.core_value()?, &b.core_value()?, tol, atol, restart, maxiter))())
}

fn gmres_core(
    a: &CoreIrValue,
    b: &CoreIrValue,
    tol: f64,
    atol: f64,
    restart: Option<usize>,
    maxiter: Option<usize>,
) -> Result<(CoreIrValue, Option<CoreIrValue>), CoreIrError> {
    let matrix_host = host(a)?;
    let rhs_host = host(b)?;
    let matrix_shape = matrix_host.shape().to_vec();
    let rhs_shape = rhs_host.shape().to_vec();
    if matrix_shape.len() != 2 || matrix_shape[0] != matrix_shape[1] {
        return Err(value_error("gmres requires a square matrix operator"));
    }
    let n = matrix_shape[0];
    let vector_length: usize = rhs_shape.iter().product();
    if vector_length != n {
        return Err(value_error(format!(
            "gmres shapes are incompatible: A is {n}x{n}, b has shape {rhs_shape:?}"
        )));
    }
    let m = restart.unwrap_or(20).min(n.max(1));
    if m == 0 {
        return Err(value_error("gmres restart must be positive"));
    }
    let matrix = values(matrix_host);
    let b_values = values(rhs_host);
    let iterations = maxiter.unwrap_or(10 * n);
    let b_norm = norm(&b_values);
    let stop = (tol * b_norm).max(atol);

    let mut x = vec![0.0; n];
    if n == 0 || b_norm == 0.0 {
        let dtype = if matches!(rhs_host.dtype(), crate::_src::dtypes::DType::Float64) {
            crate::_src::dtypes::DType::Float64
        } else {
            crate::_src::dtypes::DType::Float32
        };
        let result: Vec<Num> = x.iter().map(|&value| Num::F(value)).collect();
        let x_array = Arc::new(
            HostArray::from_storage(rhs_shape, nums_to_storage(&result, dtype))
                .expect("gmres result shape matches the buffer"),
        ) as CoreIrValue;
        return Ok((x_array, None));
    }

    for _ in 0..iterations {
        let ax = matvec(&matrix, &x, n);
        let r: Vec<f64> = b_values.iter().zip(ax.iter()).map(|(bi, axi)| bi - axi).collect();
        let beta = norm(&r);
        if beta <= stop {
            break;
        }

        let mut basis: Vec<Vec<f64>> = Vec::with_capacity(m + 1);
        basis.push(r.iter().map(|ri| ri / beta).collect());
        let mut h = vec![vec![0.0; m]; m + 1];
        let mut cs = vec![0.0; m];
        let mut sn = vec![0.0; m];
        let mut g = vec![0.0; m + 1];
        g[0] = beta;

        let mut steps = 0;
        for j in 0..m {
            let mut w = matvec(&matrix, &basis[j], n);
            for (i, v) in basis.iter().enumerate().take(j + 1) {
                let hij = dot(&w, v);
                h[i][j] = hij;
                for idx in 0..n {
                    w[idx] -= hij * v[idx];
                }
            }
            let h_next = norm(&w);
            h[j + 1][j] = h_next;
            if h_next != 0.0 {
                basis.push(w.iter().map(|wi| wi / h_next).collect());
            } else {
                basis.push(vec![0.0; n]);
            }

            for i in 0..j {
                let temp = cs[i] * h[i][j] + sn[i] * h[i + 1][j];
                h[i + 1][j] = -sn[i] * h[i][j] + cs[i] * h[i + 1][j];
                h[i][j] = temp;
            }
            let denom = h[j][j].hypot(h[j + 1][j]);
            if denom == 0.0 {
                cs[j] = 1.0;
                sn[j] = 0.0;
            } else {
                cs[j] = h[j][j] / denom;
                sn[j] = h[j + 1][j] / denom;
            }
            h[j][j] = cs[j] * h[j][j] + sn[j] * h[j + 1][j];
            h[j + 1][j] = 0.0;

            let g_next = -sn[j] * g[j];
            g[j] = cs[j] * g[j];
            g[j + 1] = g_next;
            steps = j + 1;

            if g[j + 1].abs() <= stop || h_next == 0.0 {
                break;
            }
        }

        let y = solve_upper_triangular(&h, &g, steps);
        for (j, &yj) in y.iter().enumerate() {
            for idx in 0..n {
                x[idx] += yj * basis[j][idx];
            }
        }
        if g[steps].abs() <= stop {
            break;
        }
    }

    let result: Vec<Num> = x.iter().map(|&value| Num::F(value)).collect();
    let dtype = if matches!(rhs_host.dtype(), crate::_src::dtypes::DType::Float64) {
        crate::_src::dtypes::DType::Float64
    } else {
        crate::_src::dtypes::DType::Float32
    };
    let x_array = Arc::new(
        HostArray::from_storage(rhs_shape, nums_to_storage(&result, dtype))
            .expect("gmres result shape matches the buffer"),
    ) as CoreIrValue;
    Ok((x_array, None))
}

/// Contract-shaped `gmres` entry point. The dense host seam uses the existing
/// restarted implementation for both source solve-method descriptors.
pub fn gmres_with_options<
    A: SparseLinalgOperand + ?Sized,
    B: crate::numpy::NumpyOperand + ?Sized,
>(
    a: &A,
    b: &B,
    options: IterativeSolveOptions,
) -> A::SolveOutput {
    A::finish_solve((|| {
        let a_core = a.core_value()?;
        let b_core = b.core_value()?;
        let n = host(&b_core)?.shape().iter().product();
        let restart = options.restart_for(n)?;
        let _ = options.solve_method;
        gmres_core(
            &a_core,
            &b_core,
            options.tol,
            options.atol,
            Some(restart),
            options.maxiter,
        )
    })())
}

/// Jacobi iterative solver for diagonally dominant dense row-major `[n, n]` system `A x = b`.
pub fn jacobi_solve(
    a: &[f64],
    b: &[f64],
    tol: f64,
    max_iter: usize,
) -> Result<(Vec<f64>, bool), CoreIrError> {
    let n = b.len();
    if a.len() != n * n {
        return Err(value_error("matrix A length must equal n * n"));
    }
    let mut x = vec![0.0; n];
    let mut x_next = vec![0.0; n];
    for _ in 0..max_iter {
        let mut max_diff = 0.0_f64;
        for i in 0..n {
            let diag = a[i * n + i];
            if diag == 0.0 {
                return Err(value_error("zero diagonal entry in jacobi_solve"));
            }
            let mut sum = b[i];
            for j in 0..n {
                if j != i {
                    sum -= a[i * n + j] * x[j];
                }
            }
            let val = sum / diag;
            max_diff = max_diff.max((val - x[i]).abs());
            x_next[i] = val;
        }
        std::mem::swap(&mut x, &mut x_next);
        if max_diff <= tol {
            return Ok((x, true));
        }
    }
    Ok((x, false))
}

/// Gauss-Seidel iterative solver for dense row-major `[n, n]` system `A x = b`.
pub fn gauss_seidel_solve(
    a: &[f64],
    b: &[f64],
    tol: f64,
    max_iter: usize,
) -> Result<(Vec<f64>, bool), CoreIrError> {
    let n = b.len();
    if a.len() != n * n {
        return Err(value_error("matrix A length must equal n * n"));
    }
    let mut x = vec![0.0; n];
    for _ in 0..max_iter {
        let mut max_diff = 0.0_f64;
        for i in 0..n {
            let diag = a[i * n + i];
            if diag == 0.0 {
                return Err(value_error("zero diagonal entry in gauss_seidel_solve"));
            }
            let mut sum = b[i];
            for j in 0..n {
                if j != i {
                    sum -= a[i * n + j] * x[j];
                }
            }
            let val = sum / diag;
            max_diff = max_diff.max((val - x[i]).abs());
            x[i] = val;
        }
        if max_diff <= tol {
            return Ok((x, true));
        }
    }
    Ok((x, false))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numpy as jnp;

    #[test]
    fn sparse_linalg_array_api_and_core_compat() {
        let a_spd = jnp::array([[4.0f32, 1.0], [1.0, 3.0]]);
        let b_spd = jnp::array([1.0f32, 2.0]);
        let (x_cg, info_cg): (crate::Array, Option<crate::Array>) =
            cg(&a_spd, &b_spd, 1e-6, 0.0, None);
        assert!(info_cg.is_none());
        assert_eq!(x_cg.shape(), vec![2]);

        let opts = IterativeSolveOptions::default();
        let (x_cg_opt, info_cg_opt) = cg_with_options(&a_spd, &b_spd, opts);
        assert!(info_cg_opt.is_none());
        assert_eq!(x_cg_opt.shape(), vec![2]);

        let a_ns = jnp::array([[3.0f32, 2.0], [0.0, 1.0]]);
        let b_ns = jnp::array([7.0f32, 2.0]);
        let (x_bi, info_bi) = bicgstab(&a_ns, &b_ns, 1e-6, 0.0, None);
        assert!(info_bi.is_none());
        assert_eq!(x_bi.shape(), vec![2]);

        let (x_bi_opt, info_bi_opt) = bicgstab_with_options(&a_ns, &b_ns, opts);
        assert!(info_bi_opt.is_none());
        assert_eq!(x_bi_opt.shape(), vec![2]);

        let (x_gm, info_gm) = gmres(&a_ns, &b_ns, 1e-6, 0.0, Some(2), None);
        assert!(info_gm.is_none());
        assert_eq!(x_gm.shape(), vec![2]);

        let (x_gm_opt, info_gm_opt) = gmres_with_options(&a_ns, &b_ns, opts);
        assert!(info_gm_opt.is_none());
        assert_eq!(x_gm_opt.shape(), vec![2]);

        // Higher-ranked fn-pointer backwards compatibility for &CoreIrValue.
        let _f_cg: for<'a, 'b> fn(
            &'a CoreIrValue,
            &'b CoreIrValue,
            f64,
            f64,
            Option<usize>,
        ) -> Result<(CoreIrValue, Option<CoreIrValue>), CoreIrError> = cg;
        let _f_bi: for<'a, 'b> fn(
            &'a CoreIrValue,
            &'b CoreIrValue,
            IterativeSolveOptions,
        ) -> Result<(CoreIrValue, Option<CoreIrValue>), CoreIrError> = bicgstab_with_options;
        let _f_gm: for<'a, 'b> fn(
            &'a CoreIrValue,
            &'b CoreIrValue,
            f64,
            f64,
            Option<usize>,
            Option<usize>,
        ) -> Result<(CoreIrValue, Option<CoreIrValue>), CoreIrError> = gmres;
    }
}
