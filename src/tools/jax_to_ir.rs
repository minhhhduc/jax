//! Port of `jax/tools/jax_to_ir.py` (StableHLO IR export helper).

use crate::_src::core::{CoreIrError, Jaxpr};
use crate::_src::interpreters::mlir::lower_jaxpr_to_stablehlo;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IrFormat {
    Hlo,
    Tf,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShapeSpec {
    pub dtype: String,
    pub shape: Vec<usize>,
}

pub const JAX_TO_IR_PUBLIC_EXPORTS: &[&str] = &[
    "jax_to_ir",
    "tf_wrap_with_input_names",
    "jax_to_hlo",
    "jax_to_tf",
    "main",
    "parse_shape_str",
    "set_up_flags",
];

pub fn has_jax_to_ir_export(name: &str) -> bool {
    JAX_TO_IR_PUBLIC_EXPORTS.contains(&name)
}

fn value_error(message: impl Into<String>) -> CoreIrError {
    use crate::_src::core::{SourceError, SourceErrorClass};
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

pub fn parse_ir_format(value: &str) -> Result<IrFormat, CoreIrError> {
    match value {
        "HLO" => Ok(IrFormat::Hlo),
        "TF" => Ok(IrFormat::Tf),
        _ => Err(value_error(format!(
            "unsupported IR format {value:?}; expected 'HLO' or 'TF'"
        ))),
    }
}

pub fn parse_shape_str(value: &str) -> Result<ShapeSpec, CoreIrError> {
    let Some((dtype, dimensions)) = value.split_once('[') else {
        return Err(invalid_shape(value));
    };
    if !dimensions.ends_with(']') || !supported_dtype(dtype) {
        return Err(invalid_shape(value));
    }
    let dimensions = &dimensions[..dimensions.len() - 1];
    let shape = if dimensions.trim().is_empty() {
        Vec::new()
    } else {
        dimensions
            .split(',')
            .map(|dimension| {
                dimension
                    .trim()
                    .parse::<usize>()
                    .map_err(|_| invalid_shape(value))
            })
            .collect::<Result<Vec<_>, _>>()?
    };
    Ok(ShapeSpec {
        dtype: dtype.to_owned(),
        shape,
    })
}

fn supported_dtype(dtype: &str) -> bool {
    matches!(
        dtype,
        "pred"
            | "u1"
            | "u2"
            | "u4"
            | "u8"
            | "u16"
            | "u32"
            | "u64"
            | "s1"
            | "s2"
            | "s4"
            | "s8"
            | "s16"
            | "s32"
            | "s64"
            | "bf16"
            | "f16"
            | "f32"
            | "f64"
            | "c64"
            | "c128"
    )
}

fn invalid_shape(value: &str) -> CoreIrError {
    value_error(format!(
        "Invalid shape {value}. Valid example: \"f32[1,2,3]\". Note that dtype must be one of [\"pred\", \"u1\", \"u2\", \"u4\", \"u8\", \"u16\", \"u32\", \"u64\", \"s1\", \"s2\", \"s4\", \"s8\", \"s16\", \"s32\", \"s64\", \"bf16\", \"f16\", \"f32\", \"f64\", \"c64\", \"c128\"]"
    ))
}

pub fn validate_input_constants(
    input_names: &[&str],
    constant_names: &[&str],
) -> Result<(), CoreIrError> {
    let mut overlapping: Vec<_> = input_names
        .iter()
        .copied()
        .filter(|name| constant_names.contains(name))
        .collect();
    overlapping.sort_unstable();
    overlapping.dedup();
    if overlapping.is_empty() {
        Ok(())
    } else {
        Err(value_error(format!(
            "Arguments appear in both \x60input_shapes\x60 and \x60constants\x60: {}",
            overlapping.join(", ")
        )))
    }
}

pub fn validate_output_destinations(
    ir_dest: Option<&str>,
    human_dest: Option<&str>,
) -> Result<(), CoreIrError> {
    if ir_dest.is_none() && human_dest.is_none() {
        Err(value_error(
            "At least one of --ir_dest and --ir_human_dest is required.",
        ))
    } else {
        Ok(())
    }
}

/// Lower a [`Jaxpr`] to textual StableHLO IR for tool export (source `jax_to_ir`).
pub fn jax_to_stablehlo(module_name: &str, jaxpr: &Jaxpr) -> Result<String, CoreIrError> {
    lower_jaxpr_to_stablehlo(module_name, jaxpr)
}
