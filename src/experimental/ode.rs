//! Port of `jax/experimental/ode.py` (ODE solver tolerances).

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OdeOptions {
    pub rtol: f64,
    pub atol: f64,
    pub mxstep: usize,
    pub hmax: f64,
}

impl Default for OdeOptions {
    fn default() -> Self {
        Self {
            rtol: 1.4e-8,
            atol: 1.4e-8,
            mxstep: usize::MAX,
            hmax: f64::INFINITY,
        }
    }
}

impl OdeOptions {
    pub fn validate(&self) -> Result<(), &'static str> {
        if !self.rtol.is_finite() || self.rtol <= 0.0 {
            return Err("rtol must be a positive finite number");
        }
        if !self.atol.is_finite() || self.atol <= 0.0 {
            return Err("atol must be a positive finite number");
        }
        if self.mxstep == 0 || self.hmax <= 0.0 || self.hmax.is_nan() {
            return Err("mxstep and hmax must be positive");
        }
        Ok(())
    }
}

pub fn validate_time_grid(t_grid: &[f64]) -> Result<(), &'static str> {
    if t_grid.windows(2).any(|pair| pair[1] <= pair[0]) {
        return Err("t must be an array of strictly increasing times");
    }
    Ok(())
}

/// Integrates `dy/dt = f(y, t)` on `t_grid` using classic 4th-order Runge-Kutta.
pub fn odeint_rk4<F>(f: F, y0: &[f64], t_grid: &[f64]) -> Vec<Vec<f64>>
where
    F: Fn(&[f64], f64) -> Vec<f64>,
{
    if t_grid.is_empty() {
        return Vec::new();
    }
    let dim = y0.len();
    let mut results = Vec::with_capacity(t_grid.len());
    let mut y = y0.to_vec();
    results.push(y.clone());
    let mut tmp = vec![0.0; dim];

    for pair in t_grid.windows(2) {
        let t = pair[0];
        let h = pair[1] - t;
        let k1 = f(&y, t);
        for i in 0..dim {
            tmp[i] = y[i] + 0.5 * h * k1[i];
        }
        let k2 = f(&tmp, t + 0.5 * h);
        for i in 0..dim {
            tmp[i] = y[i] + 0.5 * h * k2[i];
        }
        let k3 = f(&tmp, t + 0.5 * h);
        for i in 0..dim {
            tmp[i] = y[i] + h * k3[i];
        }
        let k4 = f(&tmp, t + h);
        for i in 0..dim {
            y[i] += (h / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        }
        results.push(y.clone());
    }
    results
}

/// Integrates `dy/dt = f(y, t)` on `t_grid` using the 2nd-order midpoint (RK2) method.
pub fn odeint_rk2<F>(f: F, y0: &[f64], t_grid: &[f64]) -> Vec<Vec<f64>>
where
    F: Fn(&[f64], f64) -> Vec<f64>,
{
    if t_grid.is_empty() {
        return Vec::new();
    }
    let dim = y0.len();
    let mut results = Vec::with_capacity(t_grid.len());
    let mut y = y0.to_vec();
    results.push(y.clone());
    let mut mid = vec![0.0; dim];

    for pair in t_grid.windows(2) {
        let t = pair[0];
        let h = pair[1] - t;
        let k1 = f(&y, t);
        for i in 0..dim {
            mid[i] = y[i] + 0.5 * h * k1[i];
        }
        let k2 = f(&mid, t + 0.5 * h);
        for i in 0..dim {
            y[i] += h * k2[i];
        }
        results.push(y.clone());
    }
    results
}

/// Integrates `dy/dt = f(y, t)` on `t_grid` with `substeps` RK4 steps per interval.
pub fn odeint_rk4_substeps<F>(f: F, y0: &[f64], t_grid: &[f64], substeps: usize) -> Vec<Vec<f64>>
where
    F: Fn(&[f64], f64) -> Vec<f64>,
{
    if t_grid.is_empty() {
        return Vec::new();
    }
    let steps = substeps.max(1);
    let dim = y0.len();
    let mut results = Vec::with_capacity(t_grid.len());
    let mut y = y0.to_vec();
    results.push(y.clone());
    let mut tmp = vec![0.0; dim];

    for pair in t_grid.windows(2) {
        let t0 = pair[0];
        let h = (pair[1] - t0) / steps as f64;
        for s in 0..steps {
            let t = t0 + s as f64 * h;
            let k1 = f(&y, t);
            for i in 0..dim {
                tmp[i] = y[i] + 0.5 * h * k1[i];
            }
            let k2 = f(&tmp, t + 0.5 * h);
            for i in 0..dim {
                tmp[i] = y[i] + 0.5 * h * k2[i];
            }
            let k3 = f(&tmp, t + 0.5 * h);
            for i in 0..dim {
                tmp[i] = y[i] + h * k3[i];
            }
            let k4 = f(&tmp, t + h);
            for i in 0..dim {
                y[i] += (h / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
            }
        }
        results.push(y.clone());
    }
    results
}
