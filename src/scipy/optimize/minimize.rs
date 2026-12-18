//! Port of `jax/_src/scipy/optimize/minimize.py` (BFGS minimization).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

/// Options controlling [`minimize_bfgs`].
#[derive(Clone, Copy, Debug)]
pub struct BfgsOptions {
    pub gtol: f64,
    pub maxiter: usize,
    pub fd_eps: f64,
}

impl Default for BfgsOptions {
    fn default() -> Self {
        Self {
            gtol: 1e-5,
            maxiter: 200,
            fd_eps: 1e-6,
        }
    }
}

/// Result returned by [`minimize_bfgs`] (mirrors `OptimizeResults`).
#[derive(Clone, Debug)]
pub struct OptimizeResults {
    pub x: Vec<f64>,
    pub success: bool,
    pub status: i32,
    pub fun: f64,
    pub jac: Vec<f64>,
    pub nfev: usize,
    pub nit: usize,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn norm_inf(v: &[f64]) -> f64 {
    v.iter().fold(0.0f64, |acc, &x| acc.max(x.abs()))
}

fn finite_diff_grad(
    f: &impl Fn(&[f64]) -> f64,
    x: &[f64],
    eps: f64,
    nfev: &mut usize,
) -> Vec<f64> {
    let n = x.len();
    let mut grad = vec![0.0; n];
    let mut xp = x.to_vec();
    let mut xm = x.to_vec();
    for i in 0..n {
        let h = eps * x[i].abs().max(1.0);
        xp[i] = x[i] + h;
        xm[i] = x[i] - h;
        grad[i] = (f(&xp) - f(&xm)) / (2.0 * h);
        *nfev += 2;
        xp[i] = x[i];
        xm[i] = x[i];
    }
    grad
}

/// Minimize a scalar objective using BFGS with backtracking Armijo line search.
pub fn minimize_bfgs(
    f: impl Fn(&[f64]) -> f64,
    x0: &[f64],
    options: BfgsOptions,
) -> Result<OptimizeResults, CoreIrError> {
    let n = x0.len();
    if n == 0 {
        return Err(value_error("x0 must be non-empty"));
    }
    let mut x = x0.to_vec();
    let mut nfev = 1usize;
    let mut fx = f(&x);
    let mut g = finite_diff_grad(&f, &x, options.fd_eps, &mut nfev);
    let mut h_inv = vec![0.0; n * n];
    for i in 0..n {
        h_inv[i * n + i] = 1.0;
    }

    let mut nit = 0usize;
    let mut success = norm_inf(&g) <= options.gtol;

    while nit < options.maxiter && !success {
        // Direction p = -H_inv * g
        let mut p = vec![0.0; n];
        for i in 0..n {
            let mut sum = 0.0;
            for j in 0..n {
                sum += h_inv[i * n + j] * g[j];
            }
            p[i] = -sum;
        }
        let g_dot_p = dot(&g, &p);
        if g_dot_p >= 0.0 {
            // Reset inverse Hessian to identity if direction is not descent.
            h_inv.fill(0.0);
            for i in 0..n {
                h_inv[i * n + i] = 1.0;
                p[i] = -g[i];
            }
        }

        // Backtracking Armijo line search.
        let c1 = 1e-4;
        let slope = dot(&g, &p);
        let mut alpha = 1.0;
        let mut x_next = vec![0.0; n];
        let mut f_next = fx;
        let mut accepted = false;
        for _ in 0..40 {
            for i in 0..n {
                x_next[i] = x[i] + alpha * p[i];
            }
            f_next = f(&x_next);
            nfev += 1;
            if f_next <= fx + c1 * alpha * slope {
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            break;
        }

        let g_next = finite_diff_grad(&f, &x_next, options.fd_eps, &mut nfev);
        let s: Vec<f64> = x_next.iter().zip(x.iter()).map(|(a, b)| a - b).collect();
        let y: Vec<f64> = g_next.iter().zip(g.iter()).map(|(a, b)| a - b).collect();
        let ys = dot(&y, &s);

        if ys > 1e-12 {
            let rho = 1.0 / ys;
            // H_{k+1} = (I - rho s y^T) H_k (I - rho y s^T) + rho s s^T
            let mut hy = vec![0.0; n];
            for i in 0..n {
                for j in 0..n {
                    hy[i] += h_inv[i * n + j] * y[j];
                }
            }
            let yhy = dot(&y, &hy);
            let coef = rho + rho * rho * yhy;
            for i in 0..n {
                for j in 0..n {
                    h_inv[i * n + j] += coef * s[i] * s[j] - rho * (hy[i] * s[j] + s[i] * hy[j]);
                }
            }
        }

        x = x_next;
        fx = f_next;
        g = g_next;
        nit += 1;
        success = norm_inf(&g) <= options.gtol;
    }

    Ok(OptimizeResults {
        x,
        success,
        status: if success { 0 } else { 1 },
        fun: fx,
        jac: g,
        nfev,
        nit,
    })
}
