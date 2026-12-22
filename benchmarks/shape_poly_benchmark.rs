use super::registry::BenchmarkSpec;
pub const BENCHMARKS: &[BenchmarkSpec] = &[
    BenchmarkSpec::new("parse", 1, "ns"), BenchmarkSpec::new("builder_arith", 1, "ns"), BenchmarkSpec::new("builder_linear_arith", 1, "ns"),
    BenchmarkSpec::new("builder_min_max", 1, "ns"), BenchmarkSpec::new("load_constraints", 1, "ns"), BenchmarkSpec::new("inequalities_slice", 1, "ns"),
];
