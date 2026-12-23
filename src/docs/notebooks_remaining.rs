//! Contract facade for the remaining embedded notebook subtrees.

pub use crate::_src::lax::parallel::{validate_ppermute_pairs, AxisName, AxisSizes};
pub use crate::_src::shard_map_notebook::{
    ppermute_contract, CollectiveContract, NotebookCollective,
};
pub use crate::docs::{jep, pallas};
pub use crate::experimental::ode::{odeint_rk4, validate_time_grid, OdeOptions};

pub const NOTEBOOKS: &[&str] = &[
    "cloud_tpu_colabs_Lorentz_ODE_Solver.ipynb",
    "cloud_tpu_colabs_Wave_Equation.ipynb",
    "docs_jep/docs_jep_9407-type-promotion.ipynb",
    "docs_pallas/docs_pallas_gpu_pipelining.ipynb",
    "docs_pallas/docs_pallas_pipelining.ipynb",
    "docs_pallas/docs_pallas_tpu_core_map.ipynb",
    "docs_pallas/docs_pallas_tpu_distributed.ipynb",
    "docs_pallas/docs_pallas_tpu_fuser.ipynb",
    "docs_pallas/docs_pallas_tpu_hardware.ipynb",
    "docs_pallas/docs_pallas_tpu_matmul.ipynb",
    "docs_pallas/docs_pallas_tpu_pipelining.ipynb",
    "docs_pallas/docs_pallas_tpu_sparse.ipynb",
    "tests_notebooks/colab_cpu.ipynb",
    "tests_notebooks/colab_gpu.ipynb",
];

pub const PALLAS_NOTEBOOKS: &[&str] = &[
    "docs_pallas/docs_pallas_gpu_pipelining.ipynb",
    "docs_pallas/docs_pallas_pipelining.ipynb",
    "docs_pallas/docs_pallas_tpu_core_map.ipynb",
    "docs_pallas/docs_pallas_tpu_distributed.ipynb",
    "docs_pallas/docs_pallas_tpu_fuser.ipynb",
    "docs_pallas/docs_pallas_tpu_hardware.ipynb",
    "docs_pallas/docs_pallas_tpu_matmul.ipynb",
    "docs_pallas/docs_pallas_tpu_pipelining.ipynb",
    "docs_pallas/docs_pallas_tpu_sparse.ipynb",
];

pub const TEST_NOTEBOOK_PLATFORMS: &[(&str, &str)] = &[("colab_cpu.ipynb", "cpu"), ("colab_gpu.ipynb", "gpu")];
pub const LORENTZ_STATE_SHAPE: [usize; 1] = [3];
pub const LORENTZ_STEP_COUNT: usize = 40_000;
pub const LORENTZ_STEP_SIZE: f64 = 0.004;
pub const WAVE_GRID_SHAPE: [usize; 2] = [8 * 1024, 1024];
pub const PALLAS_NATIVE_BOUNDARIES: &[&str] = &[
    "pallas_call",
    "mosaic_gpu.kernel",
    "mosaic_gpu.emit_pipeline",
    "tpu.get_tpu_info",
    "tpu.make_async_remote_copy",
    "tpu.PrefetchScalarGridSpec",
    "tpu.VMEM",
    "tpu.CompilerParams",
    "tpu_sc.sparsecore_kernel",
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NotebookContract {
    pub lorentz_ode: bool,
    pub wave_halo_exchange: bool,
    pub jep_type_promotion: bool,
    pub pallas_descriptors: bool,
    pub platform_fixtures: bool,
}

pub const fn notebook_contract() -> NotebookContract {
    NotebookContract {
        lorentz_ode: true,
        wave_halo_exchange: true,
        jep_type_promotion: true,
        pallas_descriptors: true,
        platform_fixtures: true,
    }
}

/// Validate the source notebook's ring permutation before the native collective boundary.
pub fn wave_ppermute_contract(
    axis_name: &str,
    device_count: usize,
) -> Result<CollectiveContract, crate::_src::core::CoreIrError> {
    let permutation: Vec<_> = (0..device_count.saturating_sub(1))
        .map(|source| (source, (source + 1) % device_count))
        .collect();
    ppermute_contract(axis_name, device_count, &permutation)
}
