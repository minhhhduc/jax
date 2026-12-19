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
