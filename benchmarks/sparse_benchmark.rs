use super::registry::BenchmarkSpec;
pub const BENCHMARKS: &[BenchmarkSpec] = &[
    BenchmarkSpec::new("sparse_bcoo_fromdense", 1, "ns"), BenchmarkSpec::new("sparse_bcoo_fromdense_jit", 1, "ns"), BenchmarkSpec::new("sparse_bcoo_fromdense_compile", 1, "ns"),
    BenchmarkSpec::new("sparse_bcoo_todense", 1, "ns"), BenchmarkSpec::new("sparse_bcoo_todense_jit", 1, "ns"), BenchmarkSpec::new("sparse_bcoo_todense_compile", 1, "ns"),
    BenchmarkSpec::new("sparse_bcoo_matvec", 1, "ns"), BenchmarkSpec::new("sparse_bcoo_matvec_jit", 1, "ns"), BenchmarkSpec::new("sparse_bcoo_matvec_compile", 1, "ns"),
    BenchmarkSpec::new("sparse_bscr_fromdense", 1, "ns"), BenchmarkSpec::new("sparse_bscr_fromdense_jit", 1, "ns"), BenchmarkSpec::new("sparse_bscr_fromdense_compile", 1, "ns"),
    BenchmarkSpec::new("sparse_bscr_todense", 1, "ns"), BenchmarkSpec::new("sparse_bscr_todense_jit", 1, "ns"), BenchmarkSpec::new("sparse_bscr_todense_compile", 1, "ns"),
    BenchmarkSpec::new("sparse_bcsr_matvec", 1, "ns"), BenchmarkSpec::new("sparse_bcsr_matvec_jit", 1, "ns"), BenchmarkSpec::new("sparse_bcsr_matvec_compile", 1, "ns"),
];
