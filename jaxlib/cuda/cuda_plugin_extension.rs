//! Contract for `jaxlib.cuda.cuda_plugin_extension`.

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FfiTypeRegistration {
    pub name: &'static str,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FfiHandlerRegistration {
    pub name: &'static str,
    pub instantiate: bool,
    pub execute: bool,
}

pub const FFI_TYPES: &[FfiTypeRegistration] = &[FfiTypeRegistration {
    name: "GpuTransposePlanCache",
}];

pub const FFI_HANDLERS: &[FfiHandlerRegistration] = &[
    FfiHandlerRegistration {
        name: "xla_ffi_python_gpu_callback",
        instantiate: true,
        execute: true,
    },
    FfiHandlerRegistration {
        name: "xla_ffi_partitioned_python_gpu_callback",
        instantiate: true,
        execute: true,
    },
    FfiHandlerRegistration {
        name: "xla_buffer_python_gpu_callback",
        instantiate: false,
        execute: true,
    },
    FfiHandlerRegistration {
        name: "xla_buffer_python_gpu_callback_cmd_buffer",
        instantiate: false,
        execute: true,
    },
    FfiHandlerRegistration {
        name: "dce_sink",
        instantiate: false,
        execute: true,
    },
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CudaPluginExtensionError {
    CudaUnavailable,
    EmptyName,
}

pub const fn ffi_types() -> &'static [FfiTypeRegistration] {
    FFI_TYPES
}

pub const fn ffi_handlers() -> &'static [FfiHandlerRegistration] {
    FFI_HANDLERS
}

pub fn register_custom_call_target(
    _c_api: usize,
    fn_name: &[u8],
    _fn: usize,
    _xla_platform_name: &str,
    _api_version: u32,
    _traits: u32,
) -> Result<(), CudaPluginExtensionError> {
    if fn_name.is_empty() {
        return Err(CudaPluginExtensionError::EmptyName);
    }
    Err(CudaPluginExtensionError::CudaUnavailable)
}

pub fn register_custom_type(
    _c_api: usize,
    type_name: &str,
    _type_id: usize,
) -> Result<(), CudaPluginExtensionError> {
    if type_name.is_empty() {
        return Err(CudaPluginExtensionError::EmptyName);
    }
    Err(CudaPluginExtensionError::CudaUnavailable)
}

pub fn get_device_ordinal(data_value: usize) -> Result<i32, CudaPluginExtensionError> {
    if data_value == 0 {
        return Ok(0);
    }
    Err(CudaPluginExtensionError::CudaUnavailable)
}
