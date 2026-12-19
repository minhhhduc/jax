//! Port of `jax/_src/test_multiprocess.py` (multi-process test harness config).

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MultiprocessTestConfig {
    pub num_processes: usize,
    pub process_id: usize,
}

impl MultiprocessTestConfig {
    pub fn single_process() -> Self {
        Self {
            num_processes: 1,
            process_id: 0,
        }
    }
}
