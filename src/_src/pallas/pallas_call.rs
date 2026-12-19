//! Port of `jax/_src/pallas/pallas_call.py`.

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PallasCallOptions {
    pub grid: Vec<usize>,
    pub interpret: bool,
    pub debug: bool,
}
