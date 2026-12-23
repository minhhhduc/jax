use super::registry::BenchmarkSpec;
pub const BENCHMARKS: &[BenchmarkSpec] = &[
    BenchmarkSpec::new("svd_benchmark", 1, "ns"), BenchmarkSpec::new("qr_benchmark", 1, "ns"), BenchmarkSpec::new("lu_benchmark", 1, "ns"),
    BenchmarkSpec::new("cholesky_benchmark", 1, "ns"), BenchmarkSpec::new("solve_triangular_benchmark", 1, "ns"), BenchmarkSpec::new("tridiagonal_solve_benchmark", 1, "ns"),
    BenchmarkSpec::new("eigh_benchmark", 1, "ns"), BenchmarkSpec::new("schur_benchmark", 1, "ns"), BenchmarkSpec::new("hessenberg_benchmark", 1, "ns"),
];
