//! Source translation of `jax/experimental/pallas/ops/gpu/all_gather_mgpu.py`
//! (bounds checking, `vec_size` inference, and tile decomposition).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;

pub const KERNEL_NAME: &str = "all_gather_mgpu";

fn value_error(msg: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, msg))
}

fn checked_product(values: &[usize], name: &str) -> Result<usize, CoreIrError> {
    values.iter().try_fold(1usize, |product, &value| {
        product
            .checked_mul(value)
            .ok_or_else(|| value_error(format!("{name} is too large")))
    })
}

fn not_implemented(msg: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::NotImplementedError, msg))
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

fn is_integer_dtype(dtype: DType) -> bool {
    matches!(
        dtype,
        DType::Int4
            | DType::Int8
            | DType::Int16
            | DType::Int32
            | DType::Int64
            | DType::Uint4
            | DType::Uint8
            | DType::Uint16
            | DType::Uint32
            | DType::Uint64
    )
}

fn float_bits(dtype: DType) -> Option<usize> {
    match dtype {
        DType::Float16 | DType::Bfloat16 => Some(16),
        DType::Float32 => Some(32),
        DType::Float64 => Some(64),
        DType::Float8E4M3Fn | DType::Float8E5M2 => Some(8),
        _ => None,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AllGatherPlan {
    pub gather_dimension: usize,
    pub output_shape: Vec<usize>,
    pub vec_size: usize,
    pub tile_size: usize,
    pub major_tile: usize,
    pub gather_tile: usize,
    pub minor_tile: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AllGatherOptions {
    pub num_blocks: usize,
    pub tile_size: Option<usize>,
    pub vec_size: Option<usize>,
}

impl AllGatherOptions {
    pub fn validate(&self) -> Result<(), CoreIrError> {
        if self.num_blocks == 0 {
            return Err(value_error("num_blocks must be greater than zero"));
        }
        if self.tile_size == Some(0) {
            return Err(value_error("tile_size must be greater than zero"));
        }
        if self.vec_size == Some(0) {
            return Err(value_error("vec_size must be greater than zero"));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AllGatherLaunchPlan {
    pub num_blocks: usize,
    pub plan: AllGatherPlan,
}

pub fn plan_all_gather_launch(
    input_shape: &[usize],
    dtype: DType,
    num_devices: usize,
    gather_dimension: isize,
    options: AllGatherOptions,
) -> Result<AllGatherLaunchPlan, CoreIrError> {
    options.validate()?;
    Ok(AllGatherLaunchPlan {
        num_blocks: options.num_blocks,
        plan: plan_all_gather(
            input_shape,
            dtype,
            num_devices,
            gather_dimension,
            options.tile_size,
            options.vec_size,
        )?,
    })
}

/// Validates and plans an `all_gather` Mosaic GPU kernel launch.
pub fn plan_all_gather(
    input_shape: &[usize],
    dtype: DType,
    num_devices: usize,
    gather_dimension: isize,
    tile_size: Option<usize>,
    vec_size: Option<usize>,
) -> Result<AllGatherPlan, CoreIrError> {
    let ndim = input_shape.len();
    let ndim_i = ndim as isize;
    if num_devices == 0 {
        return Err(value_error("num_devices must be greater than zero"));
    }
    if gather_dimension < -ndim_i || gather_dimension >= ndim_i {
        return Err(value_error(format!(
            "gather_dimension {gather_dimension} out of bounds for array of rank {ndim}"
        )));
    }
    let gather_dimension = if gather_dimension < 0 {
        (gather_dimension + ndim_i) as usize
    } else {
        gather_dimension as usize
    };

    let input_gather_dim = input_shape[gather_dimension];
    let major_dims = checked_product(&input_shape[..gather_dimension], "major dimension size")?;
    let minor_dims = checked_product(
        &input_shape[gather_dimension + 1..],
        "minor dimension size",
    )?;
    let output_gather_dim = input_gather_dim
        .checked_mul(num_devices)
        .ok_or_else(|| value_error("output gather dimension is too large"))?;
    let mut output_shape = input_shape.to_vec();
    output_shape[gather_dimension] = output_gather_dim;

    let output_size = checked_product(&output_shape, "output size")?;
    if !output_size.is_multiple_of(128) {
        return Err(value_error("Output size must be divisible by 128"));
    }

    let vec_size = if is_integer_dtype(dtype) {
        match vec_size {
            None | Some(1) => 1,
            Some(_) => return Err(value_error("Integer types only support vec_size=1")),
        }
    } else if let Some(vs) = vec_size {
        vs
    } else {
        let dtype_bits = float_bits(dtype)
            .ok_or_else(|| value_error(format!("Unsupported dtype for all_gather: {dtype:?}")))?;
        let mut max_vec_size = (128 / dtype_bits).min(output_size / 128);
        if let Some(ts) = tile_size {
            max_vec_size = max_vec_size.min(ts / 128);
        }
        let mut vs = (32 / dtype_bits).max(1);
        while vs * 2 <= max_vec_size {
            vs *= 2;
        }
        vs
    };

    if vec_size == 0 || !output_size.is_multiple_of(vec_size) {
        return Err(value_error(format!(
            "The total number of elements in the output ({output_size}) must be divisible by the vec_size ({vec_size})"
        )));
    }

    let min_transfer_elems = vec_size
        .checked_mul(128)
        .ok_or_else(|| value_error("minimum transfer size is too large"))?;
    let input_size = checked_product(input_shape, "input size")?;
    let tile_size = tile_size.unwrap_or_else(|| {
        let unroll_factor = (input_size / min_transfer_elems).min(8);
        unroll_factor * min_transfer_elems
    });
    if tile_size < min_transfer_elems {
        return Err(value_error(format!(
            "tile_size={tile_size} is smaller than minimum required {min_transfer_elems} for vec_size={vec_size}"
        )));
    }

    let minor_tile = gcd(tile_size, minor_dims);
    let remaining_tile = tile_size / minor_tile;
    let gather_tile = gcd(remaining_tile, input_gather_dim);
    let major_tile = remaining_tile / gather_tile;

    if major_tile == 0 || !major_dims.is_multiple_of(major_tile) {
        return Err(not_implemented(format!(
            "Major dimension size ({major_dims}) must be divisible by the inferred major tile size ({major_tile}). Consider adjusting tile_size."
        )));
    }

    Ok(AllGatherPlan {
        gather_dimension,
        output_shape,
        vec_size,
        tile_size,
        major_tile,
        gather_tile,
        minor_tile,
    })
}
