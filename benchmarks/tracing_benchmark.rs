use super::registry::BenchmarkSpec;
pub const BENCHMARKS: &[BenchmarkSpec] = &[
    BenchmarkSpec::new("test_pallas_mqa_splash_attention_trace", 1, "ms"), BenchmarkSpec::new("test_pallas_mqa_splash_attention_trace_no_cache_clear", 1, "ms"),
    BenchmarkSpec::new("test_pallas_mqa_splash_attention_lower", 1, "ms"), BenchmarkSpec::new("test_pallas_mqa_splash_attention_lower_no_cache_clear", 1, "ms"),
    BenchmarkSpec::new("test_jnp_dot_trace", 1, "ms"), BenchmarkSpec::new("test_jnp_dot_trace_no_cache_clear", 1, "ms"),
    BenchmarkSpec::new("test_jnp_concat_trace", 1, "ms"), BenchmarkSpec::new("test_jnp_concat_trace_no_cache_clear", 1, "ms"),
    BenchmarkSpec::new("test_num_multiply_eqns_trace", 1, "ms"), BenchmarkSpec::new("test_num_multiply_eqns_trace_no_cache_clear", 1, "ms"),
    BenchmarkSpec::new("test_custom_root_trace", 1, "ms"), BenchmarkSpec::new("test_custom_root_grad_trace", 1, "ms"), BenchmarkSpec::new("test_custom_root_grad_eager", 1, "ms"),
];
