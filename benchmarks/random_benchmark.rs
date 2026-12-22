use super::registry::BenchmarkSpec;
pub const BENCHMARKS: &[BenchmarkSpec] = &[
    BenchmarkSpec::new("trivial_dispatch_raw_key", 1, "ns"), BenchmarkSpec::new("trivial_dispatch_typed_key", 1, "ns"),
    BenchmarkSpec::new("nontrivial_dispatch_raw_key", 1, "ns"), BenchmarkSpec::new("nontrivial_dispatch_typed_key", 1, "ns"),
    BenchmarkSpec::new("nontrivial_dispatch_raw_key_split", 1, "ns"), BenchmarkSpec::new("nontrivial_dispatch_typed_key_split", 1, "ns"),
    BenchmarkSpec::new("custom_container_raw_key", 1, "ns"), BenchmarkSpec::new("custom_container_typed_key", 1, "ns"),
];
