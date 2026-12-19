//! Port of `jax/tools/pgo_nsys_converter.py` (PGO kernel duration summary helpers).

#[derive(Debug, Clone, PartialEq)]
pub struct KernelProfileEntry {
    pub name: String,
    pub duration_ns: u64,
}

/// Aggregates total duration per kernel name, sorted descending by total time.
pub fn aggregate_kernel_durations(entries: &[KernelProfileEntry]) -> Vec<(String, u64)> {
    let mut totals = std::collections::BTreeMap::<String, u64>::new();
    for e in entries {
        *totals.entry(e.name.clone()).or_insert(0) += e.duration_ns;
    }
    let mut out: Vec<(String, u64)> = totals.into_iter().collect();
    out.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    out
}
