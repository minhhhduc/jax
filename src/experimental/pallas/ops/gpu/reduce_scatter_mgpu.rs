//! Source translation of `jax/experimental/pallas/ops/gpu/reduce_scatter_mgpu.py`
//! (bounds checking, `vec_size` inference, and scatter shape planning).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;

pub const KERNEL_NAME: &str = "reduce_scatter_mgpu";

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
pub struct ReduceScatterPlan {
    pub major_dims: usize,
    pub scatter_dim: usize,
    pub minor_dims: usize,
    pub output_scatter_dim: usize,
    pub output_shape: Vec<usize>,
    pub vec_size: usize,
    pub tile_size: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reduction {
    Add,
    Min,
    Max,
    And,
    Or,
    Xor,
}

pub fn parse_reduction(name: &str) -> Result<Reduction, CoreIrError> {
    match name {
        "add" => Ok(Reduction::Add),
        "min" => Ok(Reduction::Min),
        "max" => Ok(Reduction::Max),
        "and" => Ok(Reduction::And),
        "or" => Ok(Reduction::Or),
        "xor" => Ok(Reduction::Xor),
        _ => Err(value_error(format!(
            "unsupported reduction {name:?}; expected add, min, max, and, or, xor"
        ))),
    }
}

pub fn plan_reduce_scatter_with_reduction(
    input_shape: &[usize],
    dtype: DType,
    num_devices: usize,
    scatter_dimension: Option<isize>,
    reduction: &str,
    tile_size: Option<usize>,
    vec_size: Option<usize>,
) -> Result<ReduceScatterPlan, CoreIrError> {
    parse_reduction(reduction)?;
    plan_reduce_scatter(
        input_shape,
        dtype,
        num_devices,
        scatter_dimension,
        tile_size,
        vec_size,
    )
}

/// Validates and plans a `reduce_scatter` (or all-reduce when `scatter_dimension` is `None`).
pub fn plan_reduce_scatter(
    input_shape: &[usize],
    dtype: DType,
    num_devices: usize,
    scatter_dimension: Option<isize>,
    tile_size: Option<usize>,
    vec_size: Option<usize>,
) -> Result<ReduceScatterPlan, CoreIrError> {
    let ndim = input_shape.len();
    if num_devices == 0 {
        return Err(value_error("num_devices must be greater than zero"));
    }
    let (major_dims, scatter_dim, minor_dims, output_scatter_dim, output_shape) =
        match scatter_dimension {
            None => {
                let total = checked_product(input_shape, "input size")?;
                (1, total, 1, total, input_shape.to_vec())
            }
            Some(sd) => {
                let ndim_i = ndim as isize;
                if sd < -ndim_i || sd >= ndim_i {
                    return Err(value_error(format!(
                        "scatter_dimension {sd} out of bounds for array of dimension {ndim}"
                    )));
                }
                let idx = if sd < 0 { (sd + ndim_i) as usize } else { sd as usize };
                let sdim = input_shape[idx];
                if num_devices == 0 || !sdim.is_multiple_of(num_devices) {
                    return Err(value_error(format!(
                        "Scattered dimension {idx} of input ({sdim}) must be divisible by number of devices ({num_devices})"
                    )));
                }
                let major = checked_product(&input_shape[..idx], "major dimension size")?;
                let minor = checked_product(
                    &input_shape[idx + 1..],
                    "minor dimension size",
                )?;
                let out_sdim = sdim / num_devices;
                let mut out_shape = input_shape.to_vec();
                out_shape[idx] = out_sdim;
                (major, sdim, minor, out_sdim, out_shape)
            }
        };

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
            .ok_or_else(|| value_error(format!("Unsupported dtype for reduce_scatter: {dtype:?}")))?;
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
    let tile_size = tile_size.unwrap_or_else(|| {
        let unroll_factor = (output_size / min_transfer_elems).min(8);
        unroll_factor * min_transfer_elems
    });
    if tile_size < min_transfer_elems {
        return Err(value_error(format!(
            "tile_size={tile_size} is smaller than minimum required {min_transfer_elems} for vec_size={vec_size}"
        )));
    }

    Ok(ReduceScatterPlan {
        major_dims,
        scatter_dim,
        minor_dims,
        output_scatter_dim,
        output_shape,
        vec_size,
        tile_size,
    })
}
