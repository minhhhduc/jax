//! Tests for `jax/tools`, `jax/interpreters/xla`, `jax/lax/linalg`, `jax/nn/initializers`.

use jax::_src::random::core::uniform_f64;
use jax::_src::random::prng::PrngKey;
use jax::tools::evaluate_sampler_bias::uniform_bias_stats;
use jax::tools::pgo_nsys_converter::{aggregate_kernel_durations, KernelProfileEntry};

#[test]
fn tools_sampler_bias_and_pgo_converter() {
    let samples = uniform_f64(PrngKey::from_seed(1), 4096, 0.0, 1.0);
    let stats = uniform_bias_stats(&samples);
    assert!(stats.mean_error < 0.02);
    assert!(stats.var_error < 0.02);

    let entries = vec![
        KernelProfileEntry { name: "gemm".to_owned(), duration_ns: 100 },
        KernelProfileEntry { name: "softmax".to_owned(), duration_ns: 40 },
        KernelProfileEntry { name: "gemm".to_owned(), duration_ns: 50 },
    ];
    let agg = aggregate_kernel_durations(&entries);
    assert_eq!(agg[0], ("gemm".to_owned(), 100));
    assert_eq!(agg[1], ("softmax".to_owned(), 40));

    let _ = jax::interpreters::xla::default_backend_plugin_path;
}
