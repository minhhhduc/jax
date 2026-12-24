#[path = "../benchmarks/mosaic/matmul_bench.rs"]
mod matmul;
#[path = "../benchmarks/pallas/mgpu_planar_snake_bench.rs"]
#[allow(dead_code)]
mod planar_snake;

#[test]
fn gpu_benchmark_frontends_preserve_validation_and_measurement_contracts() {
    assert_eq!(matmul::BF16_I8_CASES.len(), 4);
    assert!(matmul::BF16_I8_CASES.iter().all(|case| matmul::validate_bf16_i8(*case).is_ok()));
    assert!(matmul::F32_CASES.iter().all(|case| matmul::validate_f32(*case).is_ok()));
    assert_eq!(matmul::UNIT, "ms");
    assert!(matmul::MANUAL_TIME && matmul::ITERATIONS == 1);
    assert_eq!(planar_snake::CASES.len(), 8);
    assert!(planar_snake::CASES.iter().all(|case| planar_snake::validate(*case).is_ok()));
    assert_eq!(planar_snake::LATENCY_UNIT, "us");
}
