//! Source translation of `jax/_src/pallas/mosaic_gpu/pipeline.py`
//! (`BlockDimSpec`, `get_block_size`, `get_block_shape`, `is_fully_in_bounds`).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

fn value_error(msg: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, msg))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockDimSpec {
    Int(usize),
    Blocked(usize),
    Element(usize),
    Squeezed,
    None,
}

pub fn get_block_size(bd: BlockDimSpec) -> Result<usize, CoreIrError> {
    match bd {
        BlockDimSpec::Int(n) | BlockDimSpec::Blocked(n) | BlockDimSpec::Element(n) => Ok(n),
        other => Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::NotImplementedError,
            format!("Unsupported block size type: {other:?}"),
        ))),
    }
}

pub fn get_block_shape(block_shape: Option<&[BlockDimSpec]>, ref_shape: &[usize]) -> Result<Vec<usize>, CoreIrError> {
    let Some(spec) = block_shape else {
        return Ok(ref_shape.to_vec());
    };
    let mut out = Vec::new();
    for &bd in spec {
        if matches!(bd, BlockDimSpec::None | BlockDimSpec::Squeezed) {
            continue;
        }
        out.push(get_block_size(bd)?);
    }
    Ok(out)
}

/// Returns whether all windowed accesses into an operand stay provably in bounds.
pub fn is_fully_in_bounds(
    block_shape: Option<&[BlockDimSpec]>,
    operand_shape: &[usize],
) -> Result<bool, CoreIrError> {
    let Some(spec) = block_shape else {
        return Ok(true);
    };
    if spec.len() != operand_shape.len() {
        return Err(value_error(format!(
            "block_shape len ({}) must match operand_shape len ({})",
            spec.len(),
            operand_shape.len()
        )));
    }
    for (&bd, &dim) in spec.iter().zip(operand_shape.iter()) {
        match bd {
            BlockDimSpec::Int(n) | BlockDimSpec::Blocked(n) => {
                if n == 0 || !dim.is_multiple_of(n) {
                    return Ok(false);
                }
            }
            BlockDimSpec::Element(_) => return Ok(false),
            BlockDimSpec::None | BlockDimSpec::Squeezed => continue,
        }
    }
    Ok(true)
}
