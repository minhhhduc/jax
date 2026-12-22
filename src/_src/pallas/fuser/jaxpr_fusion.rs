//! Source translation of `jax/_src/pallas/fuser/jaxpr_fusion.py`
//! (`FuseOptions` and ref-argument rejection).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FuseOptions {
    pub resolve_fusion_dtypes: bool,
    pub debug: bool,
    pub strict_mode: bool,
}

impl Default for FuseOptions {
    fn default() -> Self {
        Self {
            resolve_fusion_dtypes: true,
            debug: false,
            strict_mode: true,
        }
    }
}

/// Validate the single-fusible invariant enforced by `fuse_jaxpr`.
pub fn validate_fusible_count(count: usize) -> Result<(), CoreIrError> {
    match count {
        0 => Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "No fusible found",
        ))),
        1 => Ok(()),
        count => Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!("Only a single fusible is allowed in a fused function, but found {count}"),
        ))),
    }
}

/// Check that separate output-fusion groups claim disjoint final outputs.
pub fn validate_output_fusion_disjointness(masks: &[Vec<bool>]) -> Result<(), CoreIrError> {
    let width = masks.first().map_or(0, Vec::len);
    if masks.iter().any(|mask| mask.len() != width) {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "Output fusion masks must have the same length",
        )));
    }
    let mut claimed = vec![false; width];
    for mask in masks {
        for (index, used) in mask.iter().copied().enumerate() {
            if used && claimed[index] {
                return Err(CoreIrError::Source(SourceError::new(
                    SourceErrorClass::ValueError,
                    "Outputs must be disjoint in order to use separate output fusions",
                )));
            }
            claimed[index] |= used;
        }
    }
    Ok(())
}

/// Preserve the source restriction for Ref-writing fusions.
pub fn validate_output_fusion_groups(
    group_count: usize,
    writes_refs: bool,
) -> Result<(), CoreIrError> {
    if group_count > 1 && writes_refs {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "Multiple output fusions are not currently supported for fusions that write to Refs.",
        )));
    }
    Ok(())
}

/// Rejects passing a `Ref` directly as an argument to a fused function.
pub fn reject_ref_arg(func_src_info: &str, ref_repr: &str) -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::NotImplementedError,
        format!(
            "Fused function {func_src_info} was passed an argument of type {ref_repr}.  Fused functions cannot take Refs as arguments -- they must close over such Refs, instead."
        ),
    ))
}

/// Source `_construct_output_permutation`: the reordering that deduplicates and
/// topologically sorts the used output positions across candidate fusions.
pub fn construct_output_permutation(used: &[Vec<bool>]) -> Result<Vec<usize>, CoreIrError> {
    let mut order: Vec<usize> = Vec::new();
    for row in used {
        order.extend(
            row.iter()
                .enumerate()
                .filter(|(_, used)| **used)
                .map(|(index, _)| index),
        );
    }
    (0..order.len())
        .map(|index| {
            order
                .iter()
                .position(|candidate| *candidate == index)
                .ok_or_else(|| {
                    CoreIrError::Source(SourceError::new(
                        SourceErrorClass::ValueError,
                        format!("{index} is not in list"),
                    ))
                })
        })
        .collect()
}

/// The public `fuse` wrapper needs the tracing provider; the validation above
/// remains independent of native lowering.
pub fn fuse_boundary() -> CoreIrError {
    CoreIrError::UnsupportedProvider {
        operation: "pallas.fuser.fuse (jaxpr tracing)",
    }
}

pub fn construct_input_fusion_boundary() -> CoreIrError {
    CoreIrError::UnsupportedProvider {
        operation: "pallas.fuser.construct_input_fusion (jaxpr tracing)",
    }
}

pub fn fuse_jaxpr_boundary() -> CoreIrError {
    fuse_boundary()
}

pub fn construct_input_fusion() -> CoreIrError {
    construct_input_fusion_boundary()
}

pub fn fuse_jaxpr() -> CoreIrError {
    fuse_jaxpr_boundary()
}
