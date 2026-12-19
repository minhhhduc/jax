//! Port of `jax/_src/pallas/pallas_call.py`.

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PallasCallOptions {
    pub grid: Vec<usize>,
    pub interpret: bool,
    pub debug: bool,
}

impl PallasCallOptions {
    pub fn with_grid(mut self, grid: Vec<usize>) -> Self {
        self.grid = grid;
        self
    }

    pub fn total_programs(&self) -> usize {
        if self.grid.is_empty() {
            1
        } else {
            self.grid.iter().product()
        }
    }
}
