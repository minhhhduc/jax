//! Port of `jax/experimental/ode.py` (ODE solver tolerances).

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OdeOptions {
    pub rtol: f64,
    pub atol: f64,
    pub mxstep: usize,
}

impl Default for OdeOptions {
    fn default() -> Self {
        Self {
            rtol: 1.4e-8,
            atol: 1.4e-8,
            mxstep: usize::MAX,
        }
    }
}
