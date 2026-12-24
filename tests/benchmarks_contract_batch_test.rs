#[path = "../benchmarks/main.rs"]
#[allow(dead_code)]
mod benchmarks;

#[test]
fn benchmark_directory_preserves_registry_and_device_contracts() {
    let specs = benchmarks::all_benchmarks();
    benchmarks::registry::validate(&specs).unwrap();
    assert!(specs.len() > 80);
    assert!(specs.iter().any(|spec| spec.name == "pmap_simple_8_devices" && spec.required_devices == 8));
    assert!(specs.iter().any(|spec| spec.name == "test_jnp_dot_trace" && spec.unit == "ms"));
    assert!(specs.iter().any(|spec| spec.name == "sparse_bcoo_matvec_compile"));
}
