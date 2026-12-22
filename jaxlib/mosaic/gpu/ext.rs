//! Frontend contract for `jaxlib.mosaic.gpu._mosaic_gpu_ext`.
//!
//! CUDA/CUPTI/PTXAS work stays behind the native provider boundary.  The
//! Python-free build reports the same existing GPU-unavailable error instead
//! of inventing a host implementation.

use crate::gpu_common_utils::{GpuLibNotLinkedError, gpu_lib_not_linked_error};

pub type MosaicGpuResult<T> = Result<T, GpuLibNotLinkedError>;

pub fn _sync_all_devices() -> MosaicGpuResult<()> {
    Err(gpu_lib_not_linked_error())
}

pub const fn _cupti_v2_available() -> bool {
    false
}

pub fn _cupti_init() -> MosaicGpuResult<()> {
    Err(GpuLibNotLinkedError)
}

pub fn _cupti_get_timings(_finalize: bool) -> MosaicGpuResult<Vec<(String, f64)>> {
    Err(GpuLibNotLinkedError)
}

pub fn _get_ptxas_isa_version() -> MosaicGpuResult<i32> {
    Err(GpuLibNotLinkedError)
}
