//! Contract for `jaxlib.cuda._versions`.

use crate::gpu_common_utils::GpuLibNotLinkedError;

pub type CudaVersionResult<T> = Result<T, GpuLibNotLinkedError>;

fn unavailable<T>() -> CudaVersionResult<T> {
    Err(GpuLibNotLinkedError)
}

pub fn cuda_runtime_build_version() -> CudaVersionResult<i32> { unavailable() }
pub fn cudnn_build_version() -> CudaVersionResult<i32> { unavailable() }
pub fn cublas_build_version() -> CudaVersionResult<i32> { unavailable() }
pub fn cupti_build_version() -> CudaVersionResult<i32> { unavailable() }
pub fn cufft_build_version() -> CudaVersionResult<i32> { unavailable() }
pub fn cusolver_build_version() -> CudaVersionResult<i32> { unavailable() }
pub fn cusparse_build_version() -> CudaVersionResult<i32> { unavailable() }
pub fn cuda_runtime_get_version() -> CudaVersionResult<i32> { unavailable() }
pub fn cuda_driver_get_version() -> CudaVersionResult<i32> { unavailable() }
pub fn cudnn_get_version() -> CudaVersionResult<i32> { unavailable() }
pub fn cupti_get_version() -> CudaVersionResult<i32> { unavailable() }
pub fn cufft_get_version() -> CudaVersionResult<i32> { unavailable() }
pub fn cusolver_get_version() -> CudaVersionResult<i32> { unavailable() }
pub fn cublas_get_version() -> CudaVersionResult<i32> { unavailable() }
pub fn cusparse_get_version() -> CudaVersionResult<i32> { unavailable() }

pub fn cuda_compute_capability(device: i32) -> CudaVersionResult<i32> {
    if device < 0 {
        return Err(GpuLibNotLinkedError);
    }
    unavailable()
}

pub fn cuda_supports_multicast(device: i32) -> CudaVersionResult<bool> {
    if device < 0 {
        return Err(GpuLibNotLinkedError);
    }
    unavailable()
}

pub fn cuda_device_count() -> CudaVersionResult<i32> { unavailable() }
