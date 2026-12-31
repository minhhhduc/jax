//! Front-end contract for `jax/_src/tpu/linalg/qdwh.py`.

use crate::_src::api::{JaxCallable, jit, trace_to_jaxpr};
use crate::_src::core::{CoreIrError, CoreIrValue, ShapedArray, value_error};
use crate::_src::dtypes::DType;
use crate::_src::lax::{lax, linalg, other::scalar_of_dtype};
use crate::_src::numpy::{lax_numpy as jnp, linalg::norm, tensor_contractions::matmul, ufuncs};

/// Static arguments accepted by TPU `qdwh`.
#[derive(Clone, Debug, Default)]
pub struct QdwhOptions {
    pub is_hermitian: bool,
    pub max_iterations: Option<usize>,
    pub eps: Option<f64>,
    pub dynamic_shape: Option<(usize, usize)>,
}


fn update(
    u: &CoreIrValue,
    a: f64,
    b: f64,
    c: f64,
) -> Result<CoreIrValue, CoreIrError> {
    let shape = jnp::shape(u)?;
    let (m, n) = (shape[0], shape[1]);
    let dtype = jnp::value_dtype(u)?;
    let scalar = |v| scalar_of_dtype(v, dtype);
    let eye = jnp::eye(n, dtype)?;
    let e = b / c;
    let term = if c > 100.0 {
        let top = lax::mul(&scalar(c.sqrt())?, u)?;
        let (q, _) = linalg::qr(&lax::concatenate(&[top, eye], 0)?, false)?;
        let q1 = lax::slice(&q, &[0, 0], &[m, n], None)?;
        let q2 = lax::slice(&q, &[m, 0], &[m + n, n], None)?;
        let product = matmul(&q1, &linalg::conj_last_two(&q2)?)?;
        lax::mul(&scalar((a - e) / c.sqrt())?, &product)?
    } else {
        let gram = matmul(&linalg::conj_last_two(u)?, u)?;
        let x = lax::add(&lax::mul(&scalar(c)?, &gram)?, &eye)?;
        let y = linalg::cholesky(&x, false)?;
        let ut = jnp::matrix_transpose(u)?;
        let z = linalg::triangular_solve_full(&y, &ut, true, true, false, true, false)?;
        let z = linalg::triangular_solve_full(&y, &ufuncs::conj(&z)?, true, true, true, true, false)?;
        lax::mul(&scalar(a - e)?, &linalg::conj_last_two(&z)?)?
    };
    lax::add(&lax::mul(&scalar(e)?, u)?, &term)
}

fn decompose(x: &CoreIrValue, limit: i32, eps: f64) -> Result<Vec<CoreIrValue>, CoreIrError> {
    let dtype = jnp::value_dtype(x)?;
    let scalar = |v| scalar_of_dtype(v, dtype);
    let one_norm = norm(x, Some("1"), None, false)?;
    let inf_norm = norm(x, Some("inf"), None, false)?;
    let real = jnp::value_dtype(&one_norm)?;
    let one = scalar_of_dtype(1.0, real)?;
    let rsqrt = |v| lax::div(&one, &lax::sqrt(v)?);
    let inv = lax::mul(&rsqrt(&one_norm)?, &rsqrt(&inf_norm)?)?;
    let zero = lax::eq(&one_norm, &scalar_of_dtype(0.0, real)?)?;
    let inv = lax::select(&zero, &one, &inv)?;
    let mut u = lax::mul(x, &lax::convert_element_type(&inv, dtype)?)?;
    let tol = 5.0 * eps;
    let unconverged = |next: &CoreIrValue, prev: &CoreIrValue| {
        let delta = norm(&lax::sub(next, prev)?, None, None, false)?;
        lax::gt(&delta, &scalar_of_dtype(tol.cbrt(), real)?)
    };
    // Coefficients depend only on the static tolerance and iteration limit.
    let mut l = eps;
    let mut k = 0;
    let mut pending = jnp::asarray(true)?;
    while l + tol < 1.0 && k < limit {
        let l2 = l * l;
        let dd = (4.0 * (1.0 / l2 - 1.0) / l2).powf(1.0 / 3.0);
        let sqd = (1.0 + dd).sqrt();
        let a = sqd + (2.0 - dd + 2.0 * (2.0 - l2) / (l2 * sqd)).sqrt();
        let b = (a - 1.0).powi(2) / 4.0;
        let c = a + b - 1.0;
        l *= (a + b * l2) / (1.0 + c * l2);
        let next = update(&u, a, b, c)?;
        if c <= 100.0 {
            pending = unconverged(&next, &u)?;
        }
        u = next;
        k += 1;
    }
    let avals = [
        ShapedArray::new(vec![], DType::Int32, false),
        ShapedArray::new(jnp::shape(x)?.into_iter().map(Into::into).collect(), dtype, false),
        ShapedArray::new(vec![], DType::Bool, false),
    ];
    let (cond, cc) = trace_to_jaxpr(|args| {
        let within = lax::lt(&args[0], &jnp::asarray(limit)?)?;
        Ok(vec![lax::bitwise_and(&args[2], &within)?])
    }, &avals)?;
    let (body, bc) = trace_to_jaxpr(|args| {
        let next = update(&args[1], 3.0, 1.0, 3.0)?;
        let pending = unconverged(&next, &args[1])?;
        Ok(vec![lax::add(&args[0], &jnp::asarray(1_i32)?)?, next, pending])
    }, &avals)?;
    let cond = cond.with_consts(cc).map_err(|e| value_error(format!("{e:?}")))?;
    let body = body.with_consts(bc).map_err(|e| value_error(format!("{e:?}")))?;
    let state = lax::while_loop(&cond, &body, 0, 0, &[jnp::asarray(k)?, u, pending])?;
    let u = &state[1];
    let gram = matmul(&linalg::conj_last_two(u)?, u)?;
    let correction = matmul(&lax::mul(&scalar(0.5)?, u)?, &gram)?;
    let u = lax::sub(&lax::mul(&scalar(1.5)?, u)?, &correction)?;
    let h = linalg::symmetrize(&matmul(&linalg::conj_last_two(&u)?, x)?)?;
    Ok(vec![u, h, state[0].clone(), state[2].clone()])
}

/// `jax._src.tpu.linalg.qdwh.qdwh`.
pub fn qdwh(
    x: &CoreIrValue,
    options: QdwhOptions,
) -> Result<(CoreIrValue, CoreIrValue, usize, bool), CoreIrError> {
    let shape = jnp::shape(x)?;
    let &[rows, cols] = shape.as_slice() else {
        return Err(value_error("qdwh expects a 2-dimensional input"));
    };
    if rows < cols {
        return Err(value_error("The input matrix of shape M x N must have M >= N."));
    }
    let (m, n) = options.dynamic_shape.unwrap_or((rows, cols));
    if m > rows || n > cols {
        return Err(value_error("dynamic_shape must not exceed the padded input shape"));
    }
    let dtype = jnp::value_dtype(x)?;
    let eps = options.eps.unwrap_or(match dtype {
        DType::Float64 | DType::Complex128 => f64::EPSILON,
        _ => f32::EPSILON as f64,
    });
    let limit = i32::try_from(options.max_iterations.unwrap_or(10))
        .map_err(|_| value_error("max_iterations exceeds int32"))?;
    let result = jit(|args: &[CoreIrValue]| {
        let operand = lax::slice(&args[0], &[0, 0], &[m, n], None)?;
        let mut out = decompose(&operand, limit, eps)?;
        if options.dynamic_shape.is_some() {
            let zero = scalar_of_dtype(0.0, dtype)?;
            let extra = (0, (cols - n) as isize, 0);
            out[0] = lax::pad(&out[0], &zero, &[(0, (rows - m) as isize, 0), extra])?;
            out[1] = lax::pad(&out[1], &zero, &[extra, extra])?;
        }
        Ok(out)
    }).call_values(std::slice::from_ref(x))?;
    let k = crate::Array::from_core(result[2].clone())?.to_host::<i32>()?;
    let pending = crate::Array::from_core(result[3].clone())?.to_host::<bool>()?;
    Ok((result[0].clone(), result[1].clone(), k[ndarray::IxDyn(&[])] as usize, !pending[ndarray::IxDyn(&[])]))
}
