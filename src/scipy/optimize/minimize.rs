//! Port of `jax/_src/scipy/optimize/minimize.py`.

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

/// Options controlling the BFGS implementation.
#[derive(Clone, Copy, Debug)]
pub struct BfgsOptions {
    pub gtol: f64,
    /// Zero selects JAX's `x0.size() * 200` default.
    pub maxiter: usize,
    pub fd_eps: f64,
    pub line_search_maxiter: usize,
}

impl Default for BfgsOptions {
    fn default() -> Self {
        Self {
            gtol: 1e-5,
            maxiter: 0,
            fd_eps: 1e-6,
            line_search_maxiter: 10,
        }
    }
}

/// Options for JAX's experimental `L-BFGS` method.
#[derive(Clone, Copy, Debug)]
pub struct LbfgsOptions {
    pub maxiter: Option<usize>,
    pub maxcor: usize,
    pub ftol: f64,
    pub gtol: f64,
    pub maxfun: Option<usize>,
    pub maxgrad: Option<usize>,
    pub maxls: usize,
    pub fd_eps: f64,
}

impl Default for LbfgsOptions {
    fn default() -> Self {
        Self {
            maxiter: None,
            maxcor: 10,
            ftol: 2.220446049250313e-9,
            gtol: 1e-5,
            maxfun: None,
            maxgrad: None,
            maxls: 20,
            fd_eps: 1e-6,
        }
    }
}

/// The method-specific options accepted by [`minimize`].
#[derive(Clone, Copy, Debug, Default)]
pub struct MinimizeOptions {
    pub bfgs: BfgsOptions,
    pub lbfgs: LbfgsOptions,
}

/// Result returned by [`minimize_bfgs`] (mirrors `OptimizeResults`).
#[derive(Clone, Debug)]
pub struct OptimizeResults {
    pub x: Vec<f64>,
    pub success: bool,
    pub status: i32,
    pub fun: f64,
    pub jac: Vec<f64>,
    pub hess_inv: Option<Vec<f64>>,
    pub nfev: usize,
    pub njev: usize,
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

/// Dispatch the source `minimize` contract while keeping objective arguments
/// in the Rust closure, which is the Rust equivalent of Python's `args` tuple.
pub fn minimize(
    f: impl Fn(&[f64]) -> f64,
    x0: &[f64],
    method: &str,
    tol: Option<f64>,
    options: Option<MinimizeOptions>,
) -> Result<OptimizeResults, CoreIrError> {
    // JAX accepts this parameter for SciPy compatibility but does not use it
    // in the current implementation.
    let _ = tol;
    let options = options.unwrap_or_default();
    match method.to_ascii_lowercase().as_str() {
        "bfgs" => minimize_bfgs(f, x0, options.bfgs),
        "l-bfgs-experimental-do-not-rely-on-this" => {
            minimize_lbfgs(f, x0, options.lbfgs)
        }
        _ => Err(value_error(format!("Method {method} not recognized"))),
    }
}

fn validate_lbfgs_options(options: LbfgsOptions) -> Result<(), CoreIrError> {
    if options.maxcor == 0 {
        return Err(value_error("maxcor must be positive"));
    }
    if options.maxls == 0 {
        return Err(value_error("maxls must be positive"));
    }
    Ok(())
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
    let maxiter = if options.maxiter == 0 {
        n.saturating_mul(200)
    } else {
        options.maxiter
    };
    if options.line_search_maxiter == 0 {
        return Err(value_error("line_search_maxiter must be positive"));
    }
    let mut x = x0.to_vec();
    let mut nfev = 1usize;
    let mut fx = f(&x);
    let mut g = finite_diff_grad(&f, &x, options.fd_eps, &mut nfev);
    let mut njev = 1usize;
    let mut h_inv = vec![0.0; n * n];
    for i in 0..n {
        h_inv[i * n + i] = 1.0;
    }

    let mut nit = 0usize;
    let mut success = norm_inf(&g) <= options.gtol;

    while nit < maxiter && !success {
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
        let mut best_x = x.clone();
        let mut best_f = fx;
        let mut accepted = false;
        // JAX's Wolfe search may spend up to three zoom iterations per outer
        // line-search iteration; match that internal budget for Armijo's
        // finite-difference approximation.
        let search_budget = options.line_search_maxiter.saturating_mul(3);
        for _ in 0..search_budget {
            for i in 0..n {
                x_next[i] = x[i] + alpha * p[i];
            }
            f_next = f(&x_next);
            nfev += 1;
            if f_next.is_finite() && f_next < best_f {
                best_f = f_next;
                best_x.clone_from(&x_next);
            }
            if f_next <= fx + c1 * alpha * slope {
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        // The source uses a zoom search; keep a decreasing trial when its
        // finite-difference Armijo approximation exhausts the short budget.
        if !accepted && best_f < fx {
            x_next = best_x;
            f_next = best_f;
            accepted = true;
        }
        if !accepted {
            break;
        }

        let g_next = finite_diff_grad(&f, &x_next, options.fd_eps, &mut nfev);
        njev += 1;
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
        hess_inv: Some(h_inv),
        nfev,
        njev,
        nit,
    })
}

/// Minimize a scalar objective with the source L-BFGS history contract.
///
/// The callback is the Rust equivalent of JAX's differentiable `fun`; the
/// existing finite-difference adapter supplies the scalar frontend used by
/// this CPU contract until the native autodiff boundary is connected.
pub fn minimize_lbfgs(
    f: impl Fn(&[f64]) -> f64,
    x0: &[f64],
    options: LbfgsOptions,
) -> Result<OptimizeResults, CoreIrError> {
    validate_lbfgs_options(options)?;
    if x0.is_empty() {
        return Err(value_error("x0 must be non-empty"));
    }

    let n = x0.len();
    let maxiter = options.maxiter.unwrap_or_else(|| {
        if options.maxfun.is_none() && options.maxgrad.is_none() {
            n.saturating_mul(200)
        } else {
            usize::MAX
        }
    });
    let maxfun = options.maxfun.unwrap_or(usize::MAX);
    let maxgrad = options.maxgrad.unwrap_or(usize::MAX);
    let mut x = x0.to_vec();
    let mut nfev = 1usize;
    let mut njev = 1usize;
    let mut fx = f(&x);
    let mut g = finite_diff_grad(&f, &x, options.fd_eps, &mut nfev);
    let mut histories_s: Vec<Vec<f64>> = Vec::with_capacity(options.maxcor);
    let mut histories_y: Vec<Vec<f64>> = Vec::with_capacity(options.maxcor);
    let mut histories_rho: Vec<f64> = Vec::with_capacity(options.maxcor);
    let mut gamma = 1.0;
    let mut nit = 0usize;
    let mut status = 0;
    let mut failed = false;
    let mut converged = norm_inf(&g) < options.gtol;

    while !converged && !failed && nit < maxiter && nfev < maxfun && njev < maxgrad {
        let mut direction: Vec<f64> = g.iter().map(|value| -*value).collect();
        let mut alpha = vec![0.0; histories_s.len()];
        for index in (0..histories_s.len()).rev() {
            alpha[index] = histories_rho[index] * dot(&histories_s[index], &direction);
            for (value, y) in direction.iter_mut().zip(&histories_y[index]) {
                *value -= alpha[index] * y;
            }
        }
        for value in &mut direction {
            *value *= gamma;
        }
        for index in 0..histories_s.len() {
            let beta = histories_rho[index] * dot(&histories_y[index], &direction);
            for ((value, s), _) in direction
                .iter_mut()
                .zip(&histories_s[index])
                .zip(std::iter::repeat(()))
            {
                *value += (alpha[index] - beta) * s;
            }
        }

        let line_search = crate::scipy::optimize::line_search::line_search_armijo(
            &f,
            |point| {
                let mut ignored_nfev = 0;
                finite_diff_grad(&f, point, options.fd_eps, &mut ignored_nfev)
            },
            &x,
            &direction,
            fx,
            &g,
            1e-4,
            options.maxls,
        );
        nfev = nfev.saturating_add(line_search.nfev);
        if line_search.failed {
            status = 5;
            failed = true;
            break;
        }
        nfev = nfev.saturating_add(2 * n);
        njev += 1;
        let step: Vec<f64> = direction.iter().map(|value| line_search.a_k * value).collect();
        let x_next: Vec<f64> = x.iter().zip(&step).map(|(a, b)| a + b).collect();
        let g_next = line_search.g_k;
        let y: Vec<f64> = g_next.iter().zip(&g).map(|(a, b)| a - b).collect();
        let ys = dot(&y, &step);
        let yy = dot(&y, &y);
        if ys != 0.0 && ys.is_finite() {
            if histories_s.len() == options.maxcor {
                histories_s.remove(0);
                histories_y.remove(0);
                histories_rho.remove(0);
            }
            histories_s.push(step);
            histories_y.push(y);
            histories_rho.push(1.0 / ys);
            if yy > 0.0 && yy.is_finite() {
                gamma = ys / yy;
            }
        }

        let previous_fx = fx;
        x = x_next;
        fx = line_search.f_k;
        g = g_next;
        nit += 1;
        converged = norm_inf(&g) < options.gtol;
        status = if converged {
            0
        } else if previous_fx - fx < options.ftol {
            4
        } else if nfev >= maxfun {
            2
        } else if njev >= maxgrad {
            3
        } else if nit >= maxiter {
            1
        } else {
            0
        };
        failed = status > 0 && !converged;
    }

    if !converged && !failed && status == 0 {
        status = if nit >= maxiter { 1 } else if nfev >= maxfun { 2 } else { 3 };
    }
    Ok(OptimizeResults {
        x,
        success: converged,
        status,
        fun: fx,
        jac: g,
        hess_inv: None,
        nfev,
        njev,
        nit,
    })
}
