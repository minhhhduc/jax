use super::registry::BenchmarkSpec;
pub const BENCHMARKS: &[BenchmarkSpec] = &[BenchmarkSpec::new("jax_unary", 1, "ns"), BenchmarkSpec::new("jax_binary_op", 1, "ns")];
