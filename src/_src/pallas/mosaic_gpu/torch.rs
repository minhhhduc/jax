//! Source translation of `jax/_src/pallas/mosaic_gpu/torch.py`
//! (dtype mapping and module validation helpers).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

/// Drops any `"torch."` prefix from a torch dtype string.
pub fn strip_torch_dtype_prefix(dtype: &str) -> &str {
    dtype.rsplit('.').next().unwrap_or(dtype)
}

/// Maps an MLIR element type string to its PyTorch dtype name matching `_mlir_to_torch_dtype`.
pub fn mlir_to_torch_dtype_name(mlir_dtype: &str) -> Result<String, CoreIrError> {
    let unsupported = || {
        CoreIrError::Source(SourceError::new(
            SourceErrorClass::NotImplementedError,
            format!("Unsupported MLIR type: {mlir_dtype}"),
        ))
    };
    let width_after = |prefix: &str| {
        let bits = &mlir_dtype[prefix.len()..];
        (!bits.is_empty() && bits.chars().all(|c| c.is_ascii_digit())).then_some(bits)
    };
    match mlir_dtype {
        "f32" => Ok("float32".to_owned()),
        "f16" => Ok("float16".to_owned()),
        "bf16" => Ok("bfloat16".to_owned()),
        // MLIR prints signless integers as `iN`, signed as `siN`, unsigned as `uiN`.
        _ if mlir_dtype.starts_with("si") => {
            width_after("si").map(|bits| format!("int{bits}")).ok_or_else(unsupported)
        }
        _ if mlir_dtype.starts_with("ui") => {
            width_after("ui").map(|bits| format!("uint{bits}")).ok_or_else(unsupported)
        }
        _ if mlir_dtype.starts_with('u') => {
            width_after("u").map(|bits| format!("uint{bits}")).ok_or_else(unsupported)
        }
        _ if mlir_dtype.starts_with('i') => {
            width_after("i").map(|bits| format!("int{bits}")).ok_or_else(unsupported)
        }
        _ => Err(unsupported()),
    }
}

/// Validates that a kernel module contains exactly one `main` function.
pub fn validate_single_main_func(main_func_count: usize) -> Result<(), CoreIrError> {
    if main_func_count != 1 {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "Expected a single function in the kernel module",
        )));
    }
    Ok(())
}

/// One operation relevant to the PyTorch kernel extraction, reduced to the
/// facts `_find_mgpu_call` inspects.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TorchOp {
    /// An `AllocateBuffer` custom call.
    AllocateBuffer,
    /// The `mosaic_gpu_v2` kernel call with its result count.
    MosaicGpuCall {
        /// Number of kernel results.
        num_results: usize,
    },
    /// A function return; each operand is either a kernel result index or an
    /// unrelated value.
    Return {
        /// One entry per returned operand.
        operands: Vec<ReturnOperand>,
    },
    /// A StableHLO constant.
    Constant {
        /// The operation label used in diagnostics.
        label: String,
        /// Whether the result type is shaped.
        shaped: bool,
        /// Whether the constant is a splat.
        splat: bool,
        /// Whether the element type is signless `i32`.
        i32: bool,
    },
    /// A `broadcast_in_dim` with a possibly empty dimension list.
    BroadcastInDim {
        /// Whether any broadcast dimensions are present.
        has_dimensions: bool,
    },
    /// Any other operation (its MLIR name).
    Other(String),
}

/// A returned operand in [`TorchOp::Return`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReturnOperand {
    /// The `index`th kernel result.
    KernelResult(usize),
    /// A value that is not a kernel result.
    Other,
}

/// The validated extraction plan for a Mosaic GPU torch kernel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TorchModulePlan {
    /// Number of kernel results.
    pub num_results: usize,
    /// Indices of the kernel results returned by the module.
    pub output_indices: Vec<usize>,
}

/// One StableHLO output-to-input alias descriptor from a Mosaic GPU call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TorchOutputAlias {
    /// Tuple path to the aliased output.
    pub output_tuple_indices: Vec<usize>,
    /// Tuple path to the aliased input; nested tuples are unsupported.
    pub operand_tuple_indices: Vec<usize>,
    /// Flat operand index.
    pub operand_index: usize,
}

/// Converts source output aliases into the flat output reuse table.
pub fn output_input_aliases(
    num_results: usize,
    aliases: &[TorchOutputAlias],
) -> Result<Vec<Option<usize>>, CoreIrError> {
    let mut output_input_aliases = vec![None; num_results];
    for alias in aliases {
        if !alias.operand_tuple_indices.is_empty() {
            return Err(not_implemented("Tupled operand indices not supported"));
        }
        if alias.output_tuple_indices.len() > 1 {
            return Err(not_implemented(
                "Expected one element in output_tuple_indices",
            ));
        }
        let output_index = alias.output_tuple_indices.first().copied().unwrap_or(0);
        if output_index >= num_results {
            return Err(value_error(format!(
                "Output alias index {output_index} is out of range for {num_results} results"
            )));
        }
        output_input_aliases[output_index] = Some(alias.operand_index);
    }
    Ok(output_input_aliases)
}

/// Source `_find_mgpu_call` validation and output-index derivation.
pub fn find_mgpu_call(ops: &[TorchOp]) -> Result<TorchModulePlan, CoreIrError> {
    let mut kernel_results: Option<usize> = None;
    let mut output_indices: Option<Vec<usize>> = None;
    for op in ops {
        match op {
            TorchOp::AllocateBuffer => {}
            TorchOp::MosaicGpuCall { num_results } => {
                if kernel_results.is_some() {
                    return Err(value_error("Multiple Mosaic GPU kernels found in the module"));
                }
                kernel_results = Some(*num_results);
            }
            TorchOp::Return { operands } => {
                let Some(num_results) = kernel_results else {
                    return Err(value_error("No Mosaic GPU call found in the module"));
                };
                if output_indices.is_some() {
                    return Err(value_error("Multiple return ops found in the module"));
                }
                let mut indices = Vec::with_capacity(operands.len());
                for operand in operands {
                    match operand {
                        ReturnOperand::KernelResult(index) => {
                            if *index >= num_results {
                                return Err(value_error(
                                    "The function can only return kernel results",
                                ));
                            }
                            indices.push(*index);
                        }
                        ReturnOperand::Other => {
                            return Err(value_error(
                                "The function can only return kernel results",
                            ));
                        }
                    }
                }
                output_indices = Some(indices);
            }
            TorchOp::Constant {
                label,
                shaped,
                splat,
                i32,
            } => {
                if *shaped {
                    return Err(value_error(format!(
                        "Only scalar constants are supported, got {label}"
                    )));
                }
                if !*splat {
                    return Err(value_error(format!(
                        "Only splat constants are supported, got {label}"
                    )));
                }
                if !*i32 {
                    return Err(not_implemented(format!(
                        "Only i32 constants are supported, got {label}"
                    )));
                }
            }
            TorchOp::BroadcastInDim { has_dimensions } => {
                if *has_dimensions {
                    return Err(value_error("Only scalar broadcasts are supported"));
                }
            }
            TorchOp::Other(name) => {
                return Err(value_error(format!(
                    "Unsupported operation found in the kernel module: {name}"
                )));
            }
        }
    }
    let Some(num_results) = kernel_results else {
        return Err(value_error("No Mosaic GPU call found in the module"));
    };
    let Some(output_indices) = output_indices else {
        return Err(value_error("No return op found in the module"));
    };
    Ok(TorchModulePlan {
        num_results,
        output_indices,
    })
}

/// Source `_compile_fn`: importing PyTorch is unavailable in this port.
pub fn compile_fn_boundary() -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::RuntimeError,
        "Can't compile for PyTorch: import torch failed",
    ))
}

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn not_implemented(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::NotImplementedError,
        message,
    ))
}
