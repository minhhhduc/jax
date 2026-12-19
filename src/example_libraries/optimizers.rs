//! Port of `jax/example_libraries/optimizers.py` (`sgd`, `momentum`, `rmsprop`, `adam`).

/// Simple gradient descent optimizer state.
#[derive(Clone, Debug)]
pub struct SgdState {
    pub params: Vec<f64>,
}

/// Apply one SGD step: `params -= step_size * grads`.
pub fn sgd_update(state: &mut SgdState, grads: &[f64], step_size: f64) {
    for (p, &g) in state.params.iter_mut().zip(grads.iter()) {
        *p -= step_size * g;
    }
}

/// Adam optimizer state mirroring `jax.example_libraries.optimizers.adam`.
#[derive(Clone, Debug)]
pub struct AdamState {
    pub params: Vec<f64>,
    pub m: Vec<f64>,
    pub v: Vec<f64>,
    pub step: usize,
}

impl AdamState {
    /// Initialize zeroed first and second moment buffers for `params`.
    pub fn init(params: Vec<f64>) -> Self {
        let n = params.len();
        Self {
            params,
            m: vec![0.0; n],
            v: vec![0.0; n],
            step: 0,
        }
    }

    /// Apply one bias-corrected Adam update step.
    pub fn update(&mut self, grads: &[f64], step_size: f64, b1: f64, b2: f64, eps: f64) {
        self.step += 1;
        let t = self.step as i32;
        let bc1 = 1.0 - b1.powi(t);
        let bc2 = 1.0 - b2.powi(t);
        for i in 0..self.params.len() {
            let g = grads[i];
            self.m[i] = (1.0 - b1) * g + b1 * self.m[i];
            self.v[i] = (1.0 - b2) * g * g + b2 * self.v[i];
            let mhat = self.m[i] / bc1;
            let vhat = self.v[i] / bc2;
            self.params[i] -= step_size * mhat / (vhat.sqrt() + eps);
        }
    }
}

/// RMSProp optimizer state.
#[derive(Clone, Debug)]
pub struct RmsPropState {
    pub params: Vec<f64>,
    pub avg_sq_grad: Vec<f64>,
}

impl RmsPropState {
    /// Initialize zeroed squared-gradient accumulator for `params`.
    pub fn init(params: Vec<f64>) -> Self {
        let n = params.len();
        Self {
            params,
            avg_sq_grad: vec![0.0; n],
        }
    }

    /// Apply one RMSProp update step.
    pub fn update(&mut self, grads: &[f64], step_size: f64, gamma: f64, eps: f64) {
        for i in 0..self.params.len() {
            let g = grads[i];
            self.avg_sq_grad[i] = gamma * self.avg_sq_grad[i] + (1.0 - gamma) * g * g;
            self.params[i] -= step_size * g / (self.avg_sq_grad[i].sqrt() + eps);
        }
    }
}

/// Compute the Euclidean (L2) norm of a gradient vector.
pub fn l2_norm(grads: &[f64]) -> f64 {
    grads.iter().map(|&g| g * g).sum::<f64>().sqrt()
}

/// Clip gradients by global L2 norm (`optimizers.clip_grads`).
pub fn clip_grads(grads: &[f64], max_norm: f64) -> Vec<f64> {
    let norm = l2_norm(grads);
    if norm <= max_norm || norm == 0.0 {
        grads.to_vec()
    } else {
        let scale = max_norm / norm;
        grads.iter().map(|&g| g * scale).collect()
    }
}

/// Momentum SGD optimizer state (`optimizers.momentum`).
#[derive(Clone, Debug)]
pub struct MomentumState {
    pub params: Vec<f64>,
    pub velocity: Vec<f64>,
}

impl MomentumState {
    pub fn init(params: Vec<f64>) -> Self {
        let n = params.len();
        Self {
            params,
            velocity: vec![0.0; n],
        }
    }

    pub fn update(&mut self, grads: &[f64], step_size: f64, mass: f64) {
        for i in 0..self.params.len() {
            self.velocity[i] = mass * self.velocity[i] - (1.0 - mass) * grads[i];
            self.params[i] += step_size * self.velocity[i];
        }
    }
}

/// Adagrad optimizer state (`optimizers.adagrad`).
#[derive(Clone, Debug)]
pub struct AdagradState {
    pub params: Vec<f64>,
    pub g_sq: Vec<f64>,
}

impl AdagradState {
    pub fn init(params: Vec<f64>) -> Self {
        let n = params.len();
        Self {
            params,
            g_sq: vec![0.0; n],
        }
    }

    pub fn update(&mut self, grads: &[f64], step_size: f64, momentum: f64) {
        for i in 0..self.params.len() {
            let g = grads[i];
            self.g_sq[i] += g * g;
            self.params[i] -= step_size * g / (self.g_sq[i].sqrt() + momentum);
        }
    }
}

/// Exponential learning-rate decay schedule (`optimizers.exponential_decay`).
pub fn exponential_decay(step_size: f64, decay_steps: f64, decay_rate: f64, step: f64) -> f64 {
    step_size * decay_rate.powf(step / decay_steps)
}

/// Cosine decay learning-rate schedule clamped at `decay_steps`.
pub fn cosine_decay(step_size: f64, decay_steps: f64, alpha: f64, step: f64) -> f64 {
    let clamped = step.clamp(0.0, decay_steps);
    let cos_val = 0.5 * (1.0 + (std::f64::consts::PI * clamped / decay_steps).cos());
    let decayed = (1.0 - alpha) * cos_val + alpha;
    step_size * decayed
}

/// Piecewise-constant learning-rate schedule.
pub fn piecewise_constant(boundaries: &[usize], values: &[f64], step: usize) -> f64 {
    let mut idx = 0;
    for &b in boundaries {
        if step >= b {
            idx += 1;
        }
    }
    values[idx.min(values.len().saturating_sub(1))]
}
