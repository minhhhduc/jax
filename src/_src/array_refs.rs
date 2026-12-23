//! Frontend contracts from `jax/docs/array_refs.py`.
//!
//! Concrete indexed buffers and transformation dispatch remain native/provider
//! work; index validation and Ref lifecycle rules stay in Rust.

use num_bigint::BigInt;

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::state::indexing::{DimIndexerInput, NDIndexer};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

/// Source `jax.new_ref(init_val)` with eager defaults.
pub fn array_ref<T>(init_val: T) -> Result<crate::_src::r#ref::Ref<T>, CoreIrError> {
    crate::_src::r#ref::new_ref(init_val, None, None, false)
}

/// Normalize and validate a NumPy-style Ref index at the abstract boundary.
pub fn normalize_indexer(
    indices: Option<&[DimIndexerInput]>,
    shape: &[BigInt],
) -> Result<NDIndexer, CoreIrError> {
    match indices {
        None | Some([]) => NDIndexer::make_trivial_indexer(shape).map_err(CoreIrError::Source),
        Some(indices) => {
            NDIndexer::from_indices_shape(indices, shape).map_err(CoreIrError::Source)
        }
    }
}

/// Ref restrictions enforced while tracing impure calls.
#[derive(Clone, Debug, Default)]
pub struct RefCallContract {
    pub duplicate_args: Option<(usize, usize)>,
    pub closed_over_arg: Option<usize>,
    pub returns_ref: bool,
    pub freezes_outside_creation_scope: bool,
    pub closes_ref_under_vmap: bool,
    pub remats_impure_function: bool,
    pub writes_differentiable_value: bool,
}

pub fn validate_ref_call(contract: &RefCallContract) -> Result<(), CoreIrError> {
    if contract.returns_ref {
        return Err(value_error(
            "Refs cannot be returned from jit-decorated functions or higher-order primitive bodies.",
        ));
    }
    if let Some((first, second)) = contract.duplicate_args {
        return Err(value_error(format!(
            "only one reference to a mutable array may be passed as an argument to a function; \
             it appeared at both flat index {first} and flat index {second}"
        )));
    }
    if let Some(index) = contract.closed_over_arg {
        return Err(value_error(format!(
            "a mutable array reference was both closed over and passed as an argument at flat index {index}"
        )));
    }
    if contract.freezes_outside_creation_scope {
        return Err(value_error(
            "`freeze` can only be called in the scope where the Ref was created.",
        ));
    }
    if contract.closes_ref_under_vmap {
        return Err(value_error(
            "Can't `vmap` or `shard_map` a function that closes over refs.",
        ));
    }
    if contract.remats_impure_function {
        return Err(value_error(
            "Can't apply `remat`/`checkpoint` to an impure function that uses a Ref.",
        ));
    }
    if contract.writes_differentiable_value {
        return Err(value_error(
            "Only non-differentiable values may be written into plumbing Refs.",
        ));
    }
    Ok(())
}

/// The three `VJP.with_refs` choices documented by the source module.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GradientBinding {
    Ref,
    Value,
    DontWant,
}

/// Validate the source rule that Ref gradients need an accumulation Ref.
pub fn validate_gradient_binding(
    input_is_ref: bool,
    binding: Option<GradientBinding>,
    explicit_refs: bool,
) -> Result<GradientBinding, CoreIrError> {
    match (input_is_ref, binding) {
        (true, Some(GradientBinding::Ref)) => Ok(GradientBinding::Ref),
        (true, Some(GradientBinding::DontWant)) => Ok(GradientBinding::DontWant),
        (true, Some(GradientBinding::Value)) if explicit_refs => Err(value_error(
            "the gradient for a Ref-typed argument can't be returned as a value; pass a Ref to `with_refs` or `jax.ad.DontWant()`.",
        )),
        (true, _) => Err(value_error(
            "a Ref-typed argument's gradient must be accumulated into a ref, but no gradient ref was provided; bind one using the VJP function's `with_refs` method.",
        )),
        (false, Some(binding)) => Ok(binding),
        (false, None) => Ok(GradientBinding::Value),
    }
}
