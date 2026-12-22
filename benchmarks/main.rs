//! Rust benchmark registry for the JAX benchmark frontend.

pub mod registry;
#[path = "api_benchmark.rs"] pub mod api_benchmark;
#[path = "cache_benchmark.rs"] pub mod cache_benchmark;
#[path = "linalg_benchmark.rs"] pub mod linalg_benchmark;
#[path = "math_benchmark.rs"] pub mod math_benchmark;
#[path = "random_benchmark.rs"] pub mod random_benchmark;
#[path = "shape_poly_benchmark.rs"] pub mod shape_poly_benchmark;
#[path = "sparse_benchmark.rs"] pub mod sparse_benchmark;
#[path = "tracing_benchmark.rs"] pub mod tracing_benchmark;

pub fn all_benchmarks() -> Vec<registry::BenchmarkSpec> {
    [api_benchmark::BENCHMARKS, cache_benchmark::BENCHMARKS, linalg_benchmark::BENCHMARKS, math_benchmark::BENCHMARKS, random_benchmark::BENCHMARKS, shape_poly_benchmark::BENCHMARKS, sparse_benchmark::BENCHMARKS, tracing_benchmark::BENCHMARKS]
        .into_iter().flat_map(|specs| specs.iter().copied()).collect()
}

pub fn main() -> Result<(), &'static str> {
    let specs = all_benchmarks();
    registry::validate(&specs)?;
    for spec in specs { println!("{} devices={} unit={}", spec.name, spec.required_devices, spec.unit); }
    Ok(())
}
