//! Frontend contract for `jax/benchmarks/pallas/mgpu_planar_snake_bench.py`.

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PlanarSnakeCase { pub grid_m: usize, pub grid_n: usize, pub tile_width: usize }

pub const CASES: &[PlanarSnakeCase] = &[
    PlanarSnakeCase { grid_m: 1024, grid_n: 1024, tile_width: 4 }, PlanarSnakeCase { grid_m: 1024, grid_n: 1025, tile_width: 4 },
    PlanarSnakeCase { grid_m: 1025, grid_n: 1024, tile_width: 4 }, PlanarSnakeCase { grid_m: 1025, grid_n: 1025, tile_width: 4 },
    PlanarSnakeCase { grid_m: 1024, grid_n: 1024, tile_width: 5 }, PlanarSnakeCase { grid_m: 1024, grid_n: 1025, tile_width: 5 },
    PlanarSnakeCase { grid_m: 1025, grid_n: 1024, tile_width: 5 }, PlanarSnakeCase { grid_m: 1025, grid_n: 1025, tile_width: 5 },
];

pub fn validate(case: PlanarSnakeCase) -> Result<(), &'static str> {
    (case.grid_m > 0 && case.grid_n > 0 && matches!(case.tile_width, 4 | 5)).then_some(()).ok_or("invalid planar snake benchmark case")
}

pub const OUTPUT_DTYPE: &str = "i32";
pub const ITERATIONS: usize = 20;
pub const LATENCY_UNIT: &str = "us";
