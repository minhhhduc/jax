//! Source translation of `jax/_src/pallas/mosaic_gpu/pallas_call.py`
//! (grid partitioning by dimension semantics).

/// Partitions `grid` into `(sequential_grid, parallel_grid)` according to
/// `dimension_semantics` (defaults to all `"parallel"` when `None`).
pub fn partition_grid_by_semantics(
    grid: &[usize],
    dimension_semantics: Option<&[&str]>,
) -> (Vec<usize>, Vec<usize>) {
    let mut sequential = Vec::new();
    let mut parallel = Vec::new();
    for (i, &dim) in grid.iter().enumerate() {
        let sem = dimension_semantics
            .and_then(|s| s.get(i).copied())
            .unwrap_or("parallel");
        if sem == "parallel" {
            parallel.push(dim);
        } else {
            sequential.push(dim);
        }
    }
    (sequential, parallel)
}
