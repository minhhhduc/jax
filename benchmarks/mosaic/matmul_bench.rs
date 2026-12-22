//! Frontend contract for `jax/benchmarks/mosaic/matmul_bench.py`.

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MatmulCase { pub m: usize, pub n: usize, pub k: usize, pub stages: usize, pub tile_m: usize, pub tile_n: Option<usize> }

pub const BF16_I8_CASES: &[MatmulCase] = &[
    MatmulCase { m: 55 * 128, n: 95 * 128, k: 48 * 128, stages: 4, tile_m: 128, tile_n: None },
    MatmulCase { m: 55 * 128, n: 45 * 128, k: 48 * 128, stages: 4, tile_m: 128, tile_n: None },
    MatmulCase { m: 64, n: 95 * 128, k: 48 * 128, stages: 4, tile_m: 64, tile_n: None },
    MatmulCase { m: 64, n: 45 * 128, k: 48 * 128, stages: 4, tile_m: 64, tile_n: None },
];

pub const F32_CASES: &[MatmulCase] = &[
    MatmulCase { m: 1024, n: 1024, k: 1024, stages: 4, tile_m: 128, tile_n: Some(256) },
    MatmulCase { m: 1024, n: 1024, k: 1024, stages: 4, tile_m: 128, tile_n: Some(128) },
    MatmulCase { m: 1024, n: 1024, k: 1024, stages: 4, tile_m: 64, tile_n: Some(128) },
];

pub fn validate_bf16_i8(case: MatmulCase) -> Result<(), String> {
    if case.stages * 128 > case.k { return Err(format!("Too many stages ({}, {})", case.stages, case.k)); }
    Ok(())
}

pub fn validate_f32(case: MatmulCase) -> Result<(), String> {
    if case.stages * 32 > case.k { return Err(format!("Too many stages ({}, {})", case.stages, case.k)); }
    Ok(())
}

pub const UNIT: &str = "ms";
pub const MANUAL_TIME: bool = true;
pub const ITERATIONS: usize = 1;
