//! Contract and descriptors for `jaxlib.cuda._triton`.

use crate::gpu_common_utils::GpuLibNotLinkedError;

use super::{registration, Registration};

pub const REGISTRATIONS: &[Registration] = &[registration("triton_kernel_call_ffi")];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TritonKernel {
    pub kernel_name: String,
    pub num_warps: u32,
    pub num_ctas: u32,
    pub shared_mem_bytes: u32,
    pub ptx: String,
    pub ttir: String,
    pub compute_capability: i32,
    pub global_scratch_size: Option<u32>,
    pub global_scratch_align: Option<u32>,
}

impl TritonKernel {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        kernel_name: impl Into<String>,
        num_warps: u32,
        num_ctas: u32,
        shared_mem_bytes: u32,
        ptx: impl Into<String>,
        ttir: impl Into<String>,
        compute_capability: i32,
        global_scratch_size: Option<u32>,
        global_scratch_align: Option<u32>,
    ) -> Self {
        Self {
            kernel_name: kernel_name.into(),
            num_warps,
            num_ctas,
            shared_mem_bytes,
            ptx: ptx.into(),
            ttir: ttir.into(),
            compute_capability,
            global_scratch_size,
            global_scratch_align,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum TritonParameter {
    Array {
        bytes_to_zero: usize,
        ptr_divisibility: usize,
    },
    ScalarBool(bool, String),
    ScalarInt(i64, String),
    ScalarFloat(f64, String),
    TmaDescriptor {
        elem_type: u32,
        swizzle: u32,
        shape: Vec<u64>,
        strides: Vec<u64>,
        block_shape: Vec<u32>,
        oob_fill: u32,
    },
}

pub fn create_array_parameter(bytes_to_zero: usize, ptr_divisibility: usize) -> TritonParameter {
    TritonParameter::Array {
        bytes_to_zero,
        ptr_divisibility,
    }
}

pub fn create_tma_descriptor_parameter(
    elem_type: u32,
    swizzle: u32,
    shape: impl Into<Vec<u64>>,
    strides: impl Into<Vec<u64>>,
    block_shape: impl Into<Vec<u32>>,
    oob_fill: u32,
) -> TritonParameter {
    TritonParameter::TmaDescriptor {
        elem_type,
        swizzle,
        shape: shape.into(),
        strides: strides.into(),
        block_shape: block_shape.into(),
        oob_fill,
    }
}

pub trait TritonScalar: Sized {
    fn into_parameter(self, dtype: &str) -> TritonParameter;
}

impl TritonScalar for bool {
    fn into_parameter(self, dtype: &str) -> TritonParameter {
        TritonParameter::ScalarBool(self, dtype.to_owned())
    }
}

impl TritonScalar for i64 {
    fn into_parameter(self, dtype: &str) -> TritonParameter {
        TritonParameter::ScalarInt(self, dtype.to_owned())
    }
}

impl TritonScalar for f64 {
    fn into_parameter(self, dtype: &str) -> TritonParameter {
        TritonParameter::ScalarFloat(self, dtype.to_owned())
    }
}

pub fn create_scalar_parameter<T: TritonScalar>(value: T, dtype: &str) -> TritonParameter {
    value.into_parameter(dtype)
}

#[derive(Clone, Debug, PartialEq)]
pub struct TritonKernelCall {
    pub kernel: TritonKernel,
    pub grid: [u32; 3],
    pub parameters: Vec<TritonParameter>,
}

impl TritonKernelCall {
    pub fn new(
        kernel: TritonKernel,
        grid: [u32; 3],
        parameters: impl Into<Vec<TritonParameter>>,
    ) -> Self {
        Self {
            kernel,
            grid,
            parameters: parameters.into(),
        }
    }

    pub fn to_proto(&self, _name: &str, metadata: &[u8]) -> Result<Vec<u8>, GpuLibNotLinkedError> {
        if metadata.is_empty() {
            return Ok(Vec::new());
        }
        Err(GpuLibNotLinkedError)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct TritonAutotunedKernelCall {
    pub name: String,
    pub configs: Vec<(TritonKernelCall, String)>,
    pub input_output_aliases: Vec<(usize, usize, usize)>,
}

impl TritonAutotunedKernelCall {
    pub fn new(
        name: impl Into<String>,
        configs: impl Into<Vec<(TritonKernelCall, String)>>,
        input_output_aliases: impl Into<Vec<(usize, usize, usize)>>,
    ) -> Self {
        Self {
            name: name.into(),
            configs: configs.into(),
            input_output_aliases: input_output_aliases.into(),
        }
    }

    pub fn to_proto(&self, _name: &str, metadata: &[u8]) -> Result<Vec<u8>, GpuLibNotLinkedError> {
        if metadata.is_empty() {
            return Ok(Vec::new());
        }
        Err(GpuLibNotLinkedError)
    }
}

pub fn get_custom_call() -> &'static str {
    "triton_kernel_call"
}

pub fn get_compute_capability(_device: i32) -> Result<i32, GpuLibNotLinkedError> {
    Err(GpuLibNotLinkedError)
}

pub fn get_arch_details(_device: i32) -> Result<String, GpuLibNotLinkedError> {
    Err(GpuLibNotLinkedError)
}

pub fn get_serialized_metadata(metadata: &[u8]) -> Vec<u8> {
    metadata.to_vec()
}

pub const fn registrations() -> &'static [Registration] {
    REGISTRATIONS
}
