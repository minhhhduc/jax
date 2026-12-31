//! Port of `jax/_src/scipy/sparse/linalg.py` (iterative solvers).
//!
//! The source accepts a linear operator as a callable; this crate represents
//! the operator as a dense host matrix (`A @ x`), which covers the matrix case
//! the source documents. Callable operators are a representation seam and are
//! not accepted here.

use std::sync::Arc;

use crate::_src::dtypes::DType;
use crate::_src::core::{value_error, CoreIrError, CoreIrValue};
use crate::_src::lax::other::scalar_of_dtype as cg_scalar;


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

/// Source `partial_eval.separate_consts`: expose a staged loop jaxpr's constant
/// binders as its leading `invars`, returning the jaxpr for `while_p`'s operand
/// contract (constants first, then the carry).
fn separate_loop_consts(
    jaxpr: &crate::_src::core::Jaxpr,
) -> Result<crate::_src::core::Jaxpr, CoreIrError> {
    crate::_src::interpreters::partial_eval::convert_constvars_jaxpr(jaxpr).map_err(|error| {
        CoreIrError::Source(crate::_src::core::SourceError::new(
            crate::_src::core::SourceErrorClass::AssertionError,
            error.to_string(),
        ))
    })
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
    let matrix_shape = crate::_src::numpy::lax_numpy::shape(a)?;
    let rhs_shape = crate::_src::numpy::lax_numpy::shape(b)?;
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
    let (cond_jaxpr, cond_consts) = crate::_src::api::trace_to_jaxpr(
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
    let (body_jaxpr, body_consts) = crate::_src::api::trace_to_jaxpr(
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
    // Source `_cg_solve` calls `lax.while_loop` directly, so `_initial_style_while`
    // runs `pe.separate_consts` on both staged jaxprs and binds the detached
    // constants as `while_p`'s leading operands. The values the closures close
    // over therefore stay loop-carried operands instead of region literals.
    let cond_jaxpr = separate_loop_consts(&cond_jaxpr)?;
    let body_jaxpr = separate_loop_consts(&body_jaxpr)?;
    let (cond_nconsts, body_nconsts) = (cond_consts.len(), body_consts.len());
    let mut loop_operands = Vec::with_capacity(cond_nconsts + body_nconsts + 8);
    loop_operands.extend(cond_consts);
    loop_operands.extend(body_consts);
    loop_operands.extend([x0, r0, gamma0, p0, k0, matrix, rhs, atol2]);
    let outs = lax::while_loop(
        &cond_jaxpr,
        &body_jaxpr,
        cond_nconsts,
        body_nconsts,
        &loop_operands,
    )?;
    let x = outs
        .into_iter()
        .next()
        .ok_or_else(|| value_error("cg loop lost its solution"))?;
    let solution = jnp::reshape(&x, &rhs_shape.iter().map(|&d| d as isize).collect::<Vec<_>>())?;
    Ok((solution, None))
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
    // Port of `jax/_src/scipy/sparse/linalg.py::_bicgstab_solve` (identity preconditioner) over
    // a `lax.while_loop`; breakdowns are signalled with the source's k = -10 / -11 sentinels.
    use crate::_src::lax::lax;
    use crate::_src::numpy::lax_numpy as jnp;
    let matrix_shape = crate::_src::numpy::lax_numpy::shape(a)?;
    let rhs_shape = crate::_src::numpy::lax_numpy::shape(b)?;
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
    let dtype = crate::_src::dtypes::to_inexact_dtype(
        crate::_src::numpy::lax_numpy::value_dtype(a)?
            .max(crate::_src::numpy::lax_numpy::value_dtype(b)?),
    );
    let matrix = jnp::astype(a, dtype)?;
    let rhs = jnp::reshape(&jnp::astype(b, dtype)?, &[n as isize])?;
    let iterations = maxiter.unwrap_or(10 * n) as i64;
    let scalar = |value: f64| -> Result<CoreIrValue, CoreIrError> { cg_scalar(value, dtype) };
    let zero = scalar(0.0)?;
    let one = scalar(1.0)?;
    let bs = crate::_src::numpy::reductions::sum(
        &jnp::binary(lax::mul_p(), &rhs, &rhs)?,
        None,
        false,
    )?;
    let atol2 = crate::_src::numpy::ufuncs::maximum(
        &jnp::binary(lax::mul_p(), &bs, &scalar(tol * tol)?)?,
        &scalar(atol * atol)?,
    )?;
    let x0 = jnp::broadcast_to(&zero, &[n])?;
    let r0 = CoreIrValue::clone(&rhs);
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
    // Carry: (x, r, rhat, alpha, omega, rho, p, q, k, A, b, atol2)
    let avals = vec![
        vector.clone(),
        vector.clone(),
        vector.clone(),
        scalar_aval.clone(),
        scalar_aval.clone(),
        scalar_aval.clone(),
        vector.clone(),
        vector.clone(),
        counter_aval.clone(),
        matrix_aval.clone(),
        vector.clone(),
        scalar_aval.clone(),
    ];
    let (cond_jaxpr, _) = crate::_src::api::trace_to_jaxpr(
        move |args| {
            let rs = crate::_src::numpy::reductions::sum(
                &jnp::binary(lax::mul_p(), &args[1], &args[1])?,
                None,
                false,
            )?;
            let not_converged = jnp::binary(lax::gt_p(), &rs, &args[11])?;
            let bound = cg_scalar(iterations as f64, DType::Int32)?;
            let within = jnp::binary(lax::lt_p(), &args[8], &bound)?;
            let alive = jnp::binary(lax::ge_p(), &args[8], &zero)?;
            Ok(vec![crate::_src::numpy::ufuncs::logical_and(
                &crate::_src::numpy::ufuncs::logical_and(&not_converged, &within)?,
                &alive,
            )?])
        },
        &avals,
    )?;
    let (body_jaxpr, _) = crate::_src::api::trace_to_jaxpr(
        move |args| {
            let (x, r, rhat, alpha, omega, rho, p, q, k, matrix, atol2) = (
                &args[0], &args[1], &args[2], &args[3], &args[4], &args[5], &args[6], &args[7],
                &args[8], &args[9], &args[11],
            );
            let vdot = |u: &CoreIrValue, v: &CoreIrValue| -> Result<CoreIrValue, CoreIrError> {
                crate::_src::numpy::reductions::sum(
                    &jnp::binary(lax::mul_p(), u, v)?,
                    None,
                    false,
                )
            };
            let rho_new = vdot(rhat, r)?;
            // beta = rho_ / rho * alpha / omega
            let beta = jnp::binary(
                lax::div_p(),
                &jnp::binary(
                    lax::mul_p(),
                    &jnp::binary(lax::div_p(), &rho_new, rho)?,
                    alpha,
                )?,
                omega,
            )?;
            // p_ = r + beta * (p - omega * q)
            let p_minus = jnp::binary(
                lax::sub_p(),
                p,
                &jnp::binary(lax::mul_p(), omega, q)?,
            )?;
            let next_p = jnp::binary(
                lax::add_p(),
                r,
                &jnp::binary(lax::mul_p(), &beta, &p_minus)?,
            )?;
            let next_q = lax::dot(matrix, &next_p, None)?;
            let alpha_new = jnp::binary(
                lax::div_p(),
                &rho_new,
                &vdot(rhat, &next_q)?,
            )?;
            let s = jnp::binary(
                lax::sub_p(),
                r,
                &jnp::binary(lax::mul_p(), &alpha_new, &next_q)?,
            )?;
            let exit_early = jnp::binary(
                lax::lt_p(),
                &vdot(&s, &s)?,
                atol2,
            )?;
            let t = lax::dot(matrix, &s, None)?;
            let omega_new = jnp::binary(
                lax::div_p(),
                &vdot(&t, &s)?,
                &vdot(&t, &t)?,
            )?;
            let x_alpha = jnp::binary(
                lax::add_p(),
                x,
                &jnp::binary(lax::mul_p(), &alpha_new, &next_p)?,
            )?;
            let x_full = jnp::binary(
                lax::add_p(),
                &x_alpha,
                &jnp::binary(lax::mul_p(), &omega_new, &s)?,
            )?;
            let next_x = jnp::where_(&exit_early, &x_alpha, &x_full)?;
            let r_full = jnp::binary(
                lax::sub_p(),
                &s,
                &jnp::binary(lax::mul_p(), &omega_new, &t)?,
            )?;
            let next_r = jnp::where_(&exit_early, &s, &r_full)?;
            let omega_zero = jnp::binary(
                lax::eq_p(),
                &omega_new,
                &cg_scalar(0.0, dtype)?,
            )?;
            let alpha_zero = jnp::binary(
                lax::eq_p(),
                &alpha_new,
                &cg_scalar(0.0, dtype)?,
            )?;
            let stalled = crate::_src::numpy::ufuncs::logical_or(&omega_zero, &alpha_zero)?;
            let next_k = jnp::where_(
                &stalled,
                &cg_scalar(-11.0, DType::Int32)?,
                &jnp::binary(lax::add_p(), k, &cg_scalar(1.0, DType::Int32)?)?,
            )?;
            let rho_zero = jnp::binary(
                lax::eq_p(),
                &rho_new,
                &cg_scalar(0.0, dtype)?,
            )?;
            let next_k = jnp::where_(
                &rho_zero,
                &cg_scalar(-10.0, DType::Int32)?,
                &next_k,
            )?;
            Ok(vec![
                next_x,
                next_r,
                CoreIrValue::clone(rhat),
                alpha_new,
                omega_new,
                rho_new,
                next_p,
                next_q,
                next_k,
                CoreIrValue::clone(&args[9]),
                CoreIrValue::clone(&args[10]),
                CoreIrValue::clone(&args[11]),
            ])
        },
        &avals,
    )?;
    let outs = lax::while_loop(
        &cond_jaxpr,
        &body_jaxpr,
        0,
        0,
        &[
            x0,
            r0.clone(),
            r0.clone(),
            one.clone(),
            one.clone(),
            one,
            r0.clone(),
            r0,
            k0,
            matrix,
            rhs,
            atol2,
        ],
    )?;
    let x = outs
        .into_iter()
        .next()
        .ok_or_else(|| value_error("bicgstab loop lost its solution"))?;
    let solution = jnp::reshape(&x, &rhs_shape.iter().map(|&d| d as isize).collect::<Vec<_>>())?;
    Ok((solution, None))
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

/// `jax.scipy.sparse.linalg.gmres`: restarted generalized minimal residual method.
///
/// Port of `jax/_src/scipy/sparse/linalg.py::_gmres_solve` / `_gmres_batched` over
/// `lax::while_loop`, `lax::dynamic_slice`, `lax::dynamic_update_slice`, and
/// `lax::linalg::solve_matrix`. Returns `(x, info)` with `info = None`.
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

fn gmres_dynamic_slice(
    operand: &CoreIrValue,
    starts: &[&CoreIrValue],
    slice_sizes: &[usize],
) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::lax::lax;
    let mut args = Vec::with_capacity(1 + starts.len());
    args.push(Arc::clone(operand));
    for &s in starts {
        args.push(Arc::clone(s));
    }
    let params = lax::host_params(vec![("slice_sizes", lax::usizes(slice_sizes))]);
    crate::_src::numpy::lax_numpy::apply(lax::dynamic_slice_p(), &args, params)
}

fn gmres_dynamic_update_slice(
    operand: &CoreIrValue,
    update: &CoreIrValue,
    starts: &[&CoreIrValue],
) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::lax::lax;
    let mut args = Vec::with_capacity(2 + starts.len());
    args.push(Arc::clone(operand));
    args.push(Arc::clone(update));
    for &s in starts {
        args.push(Arc::clone(s));
    }
    crate::_src::numpy::lax_numpy::apply(lax::dynamic_update_slice_p(), &args, lax::host_params(vec![]))
}

fn gmres_safe_normalize(
    v: &CoreIrValue,
    thresh: &CoreIrValue,
    n: usize,
    dtype: DType,
) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    use crate::_src::lax::lax;
    use crate::_src::numpy::lax_numpy as jnp;
    let sq = crate::_src::numpy::reductions::sum(&jnp::binary(lax::mul_p(), v, v)?, None, false)?;
    let v_norm = lax::sqrt(&sq)?;
    let use_norm = lax::gt(&v_norm, thresh)?;
    let zero = cg_scalar(0.0, dtype)?;
    let one = cg_scalar(1.0, dtype)?;
    let safe_norm = lax::select(&use_norm, &v_norm, &one)?;
    let safe_norm_b = lax::broadcast_in_dim(&safe_norm, &[n], &[])?;
    let use_norm_b = lax::broadcast_in_dim(&use_norm, &[n], &[])?;
    let zero_v = lax::broadcast_in_dim(&zero, &[n], &[])?;
    let unit = lax::select(&use_norm_b, &lax::div(v, &safe_norm_b)?, &zero_v)?;
    let out_norm = lax::select(&use_norm, &v_norm, &zero)?;
    Ok((unit, out_norm))
}

fn gmres_core(
    a: &CoreIrValue,
    b: &CoreIrValue,
    tol: f64,
    atol: f64,
    restart: Option<usize>,
    maxiter: Option<usize>,
) -> Result<(CoreIrValue, Option<CoreIrValue>), CoreIrError> {
    use crate::_src::lax::lax;
    use crate::_src::numpy::lax_numpy as jnp;
    let matrix_shape = crate::_src::numpy::lax_numpy::shape(a)?;
    let rhs_shape = crate::_src::numpy::lax_numpy::shape(b)?;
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
    let dtype = crate::_src::dtypes::to_inexact_dtype(
        jnp::value_dtype(a)?.max(jnp::value_dtype(b)?),
    );
    if n == 0 {
        return Ok((crate::_src::numpy::array_creation::zeros(&rhs_shape, dtype)?, None));
    }

    let matrix = jnp::astype(a, dtype)?;
    let rhs = jnp::reshape(&jnp::astype(b, dtype)?, &[n as isize])?;
    let iterations = maxiter.unwrap_or(10 * n) as i64;
    let eps_val = if dtype == DType::Float64 {
        f64::EPSILON
    } else {
        f32::EPSILON as f64
    };
    let eps_s = cg_scalar(eps_val, dtype)?;
    let zero_s = cg_scalar(0.0, dtype)?;
    let x0 = lax::broadcast_in_dim(&zero_s, &[n], &[])?;
    let (unit_r0, r_norm0) = gmres_safe_normalize(&rhs, &eps_s, n, dtype)?;
    let stop = crate::_src::numpy::ufuncs::maximum(
        &lax::mul(&cg_scalar(tol, dtype)?, &r_norm0)?,
        &cg_scalar(atol, dtype)?,
    )?;
    let k0 = cg_scalar(0.0, DType::Int32)?;

    let aval = |shape: &[usize], dt: DType| {
        crate::_src::core::ShapedArray::new(
            shape.iter().map(|&dim| num_bigint::BigInt::from(dim)).collect(),
            dt,
            false,
        )
    };
    // Inner Arnoldi carry: (V[n, m+1], H[m, m+1], breakdown(bool[]), j(i32[]), A[n, n]).
    let arnoldi_avals = vec![
        aval(&[n, m + 1], dtype),
        aval(&[m, m + 1], dtype),
        aval(&[], DType::Bool),
        aval(&[], DType::Int32),
        aval(&[n, n], dtype),
    ];
    let (arnoldi_cond, _) = crate::_src::api::trace_to_jaxpr(
        move |args| {
            let j_lt = lax::lt(&args[3], &cg_scalar(m as f64, DType::Int32)?)?;
            let alive = lax::not(&args[2])?;
            Ok(vec![lax::bitwise_and(&j_lt, &alive)?])
        },
        &arnoldi_avals,
    )?;
    let (arnoldi_body, _) = crate::_src::api::trace_to_jaxpr(
        move |args| {
            let (v_mat, h_mat, _bd, j, a_mat) = (&args[0], &args[1], &args[2], &args[3], &args[4]);
            let i0 = cg_scalar(0.0, DType::Int32)?;
            let i1 = cg_scalar(1.0, DType::Int32)?;
            let eps = cg_scalar(eps_val, dtype)?;
            let zero = cg_scalar(0.0, dtype)?;
            let inv_sqrt2 = cg_scalar(std::f64::consts::FRAC_1_SQRT_2, dtype)?;

            let v_col = gmres_dynamic_slice(v_mat, &[&i0, j], &[n, 1])?;
            let v_j = jnp::reshape(&v_col, &[n as isize])?;
            let w0 = lax::dot(a_mat, &v_j, None)?;
            let (_, w_norm0) = gmres_safe_normalize(&w0, &eps, n, dtype)?;

            // Two-pass Classical Gram-Schmidt (`_iterative_classical_gram_schmidt`, max_iterations=2).
            let vt = jnp::transpose(v_mat, Some(&[1, 0]))?;
            let h1 = lax::dot(&vt, &w0, None)?;
            let w1 = lax::sub(&w0, &lax::dot(v_mat, &h1, None)?)?;
            let (_, r_norm1) = gmres_safe_normalize(&h1, &eps, m + 1, dtype)?;
            let need_reorth = lax::lt(&r_norm1, &lax::mul(&w_norm0, &inv_sqrt2)?)?;
            let h_corr = lax::dot(&vt, &w1, None)?;
            let w2 = lax::sub(&w1, &lax::dot(v_mat, &h_corr, None)?)?;
            let h2 = lax::add(&h1, &h_corr)?;
            let w = lax::select(&lax::broadcast_in_dim(&need_reorth, &[n], &[])?, &w2, &w1)?;
            let h_vec = lax::select(&lax::broadcast_in_dim(&need_reorth, &[m + 1], &[])?, &h2, &h1)?;

            let tol_v = lax::mul(&eps, &w_norm0)?;
            let (unit_w, w_norm1) = gmres_safe_normalize(&w, &tol_v, n, dtype)?;
            let j_plus_1 = lax::add(j, &i1)?;
            let next_v = gmres_dynamic_update_slice(
                v_mat,
                &jnp::reshape(&unit_w, &[n as isize, 1])?,
                &[&i0, &j_plus_1],
            )?;
            let h_row_vec = gmres_dynamic_update_slice(
                &h_vec,
                &jnp::reshape(&w_norm1, &[1])?,
                &[&j_plus_1],
            )?;
            let next_h = gmres_dynamic_update_slice(
                h_mat,
                &jnp::reshape(&h_row_vec, &[1, (m + 1) as isize])?,
                &[j, &i0],
            )?;
            let breakdown = lax::eq(&w_norm1, &zero)?;
            Ok(vec![next_v, next_h, breakdown, j_plus_1, Arc::clone(a_mat)])
        },
        &arnoldi_avals,
    )?;

    // Outer restart carry: (x[n], k(i32[]), unit_r[n], r_norm([]), A[n,n], b[n], stop([])).
    let outer_avals = vec![
        aval(&[n], dtype),
        aval(&[], DType::Int32),
        aval(&[n], dtype),
        aval(&[], dtype),
        aval(&[n, n], dtype),
        aval(&[n], dtype),
        aval(&[], dtype),
    ];
    let (outer_cond, _) = crate::_src::api::trace_to_jaxpr(
        move |args| {
            let within = lax::lt(&args[1], &cg_scalar(iterations as f64, DType::Int32)?)?;
            let above = lax::gt(&args[3], &args[6])?;
            Ok(vec![lax::bitwise_and(&within, &above)?])
        },
        &outer_avals,
    )?;
    let (outer_body, _) = crate::_src::api::trace_to_jaxpr(
        move |args| {
            let (x, k, unit_r, r_norm, a_mat, b_vec, stop_v) = (
                &args[0], &args[1], &args[2], &args[3], &args[4], &args[5], &args[6],
            );
            let zero = cg_scalar(0.0, dtype)?;
            let one = cg_scalar(1.0, dtype)?;
            let i0 = cg_scalar(0.0, DType::Int32)?;
            let i1 = cg_scalar(1.0, DType::Int32)?;
            let eps = cg_scalar(eps_val, dtype)?;

            let v_init = lax::pad(
                &jnp::reshape(unit_r, &[n as isize, 1])?,
                &zero,
                &[(0, 0, 0), (0, m as isize, 0)],
            )?;
            let h_rows = lax::iota(DType::Int32, &[m, m + 1], 0)?;
            let h_cols = lax::iota(DType::Int32, &[m, m + 1], 1)?;
            let h_init = lax::select(
                &lax::eq(&h_rows, &h_cols)?,
                &lax::broadcast_in_dim(&one, &[m, m + 1], &[])?,
                &lax::broadcast_in_dim(&zero, &[m, m + 1], &[])?,
            )?;
            let bd_init = crate::_src::numpy::lax_numpy::asarray(false)?;
            let arnoldi_outs = lax::while_loop(
                &arnoldi_cond,
                &arnoldi_body,
                0,
                0,
                &[v_init, h_init, bd_init, Arc::clone(&i0), Arc::clone(a_mat)],
            )?;
            let v_final = &arnoldi_outs[0];
            let h_final = &arnoldi_outs[1];

            // Least-squares solve `H^T y ≈ beta_vec` via normal equations (`_lstsq`).
            let beta_zeros = lax::broadcast_in_dim(&zero, &[m + 1], &[])?;
            let beta_vec = gmres_dynamic_update_slice(
                &beta_zeros,
                &jnp::reshape(r_norm, &[1])?,
                &[&i0],
            )?;
            let h_t = jnp::transpose(h_final, Some(&[1, 0]))?;
            let a2 = lax::dot(h_final, &h_t, None)?;
            let b2 = lax::dot(h_final, &beta_vec, None)?;
            let y_col = crate::_src::lax::linalg::solve_matrix(
                &a2,
                &jnp::reshape(&b2, &[m as isize, 1])?,
                false,
            )?;
            let y = jnp::reshape(&y_col, &[m as isize])?;
            let v_m = lax::slice(v_final, &[0, 0], &[n, m], None)?;
            let dx = lax::dot(&v_m, &y, None)?;
            let next_x = lax::add(x, &dx)?;
            let next_r = lax::sub(b_vec, &lax::dot(a_mat, &next_x, None)?)?;
            let (next_unit_r, next_r_norm) = gmres_safe_normalize(&next_r, &eps, n, dtype)?;
            let next_k = lax::add(k, &i1)?;
            Ok(vec![
                next_x,
                next_k,
                next_unit_r,
                next_r_norm,
                Arc::clone(a_mat),
                Arc::clone(b_vec),
                Arc::clone(stop_v),
            ])
        },
        &outer_avals,
    )?;

    let outs = lax::while_loop(
        &outer_cond,
        &outer_body,
        0,
        0,
        &[x0, k0, unit_r0, r_norm0, matrix, rhs, stop],
    )?;
    let x = outs
        .into_iter()
        .next()
        .ok_or_else(|| value_error("gmres loop lost its solution"))?;
    let solution = jnp::reshape(
        &x,
        &rhs_shape.iter().map(|&d| d as isize).collect::<Vec<_>>(),
    )?;
    Ok((solution, None))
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
        let n = crate::_src::numpy::lax_numpy::shape(&b_core)?
            .iter()
            .product();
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

