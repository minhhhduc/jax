//! Source translation of `jax/_src/pallas/fuser/fuser_utils.py`
//! (`jaxpr_all_prims` and equation/primitive traversal helpers).

use std::collections::BTreeSet;

use crate::_src::core::{self, Jaxpr, SourceError, SourceErrorClass};

pub const MODULE_NAME: &str = "fuser_utils";

/// The source `make_jaxpr` entry point requires the tracing layer. Keep that
/// boundary explicit instead of silently evaluating a fusion eagerly.
pub fn make_jaxpr_boundary() -> crate::_src::core::CoreIrError {
    crate::_src::core::CoreIrError::UnsupportedProvider {
        operation: "pallas.fuser.fuser_utils.make_jaxpr (jaxpr tracing)",
    }
}

pub fn make_jaxpr() -> crate::_src::core::CoreIrError {
    make_jaxpr_boundary()
}

/// Validate the closed-over values accepted by `get_fusion_values`.
pub fn validate_fusion_values(
    contains_refs: bool,
    stateful_primitives: &[&str],
    discharge_refs: bool,
) -> Result<(), SourceError> {
    if contains_refs && !discharge_refs {
        return Err(SourceError::new(
            SourceErrorClass::ValueError,
            "Ref values are only supported in get_fusion_values when discharge_refs is True.",
        ));
    }
    if !discharge_refs && !stateful_primitives.is_empty() {
        return Err(SourceError::new(
            SourceErrorClass::ValueError,
            format!(
                "Stateful primitives {stateful_primitives:?} are not supported in get_fusion_values when discharge_refs is False."
            ),
        ));
    }
    Ok(())
}

/// Source `jaxpr_all_prims`: collects every primitive name used in `jaxpr`
/// and recursively inside its subjaxprs.
pub fn jaxpr_all_prims(jaxpr: &Jaxpr) -> Result<BTreeSet<String>, SourceError> {
    let mut prims = BTreeSet::new();
    let eqns = jaxpr.eqns();
    let guard = eqns.read().unwrap_or_else(|e| e.into_inner());
    for eqn in guard.iter() {
        prims.insert(eqn.primitive().name()?);
    }
    drop(guard);
    for sub in core::subjaxprs(jaxpr) {
        prims.extend(jaxpr_all_prims(&sub?)?);
    }
    Ok(prims)
}

/// Counts total equations across `jaxpr` and all nested subjaxprs.
pub fn jaxpr_total_eqns(jaxpr: &Jaxpr) -> Result<usize, SourceError> {
    let local = jaxpr.eqns().read().unwrap_or_else(|e| e.into_inner()).len();
    let mut nested = 0_usize;
    for sub in core::subjaxprs(jaxpr) {
        nested += jaxpr_total_eqns(&sub?)?;
    }
    Ok(local + nested)
}

// ---------------------------------------------------------------------------
// Jaxpr structural comparison
// ---------------------------------------------------------------------------

use std::sync::Arc;

use crate::_src::core::{AbstractValueRef, Atom, CoreIrValue, JaxprParams, Var};
use crate::_src::hashable_array::Element;
use crate::_src::pallas::core::{BlockSpec, IndexMapFunc};
use crate::_src::tree_util::{RustTreeList, RustTreeTuple};

/// Where a variable's value comes from inside a jaxpr.
#[derive(Clone)]
enum Origin {
    Invar(usize),
    Const(CoreIrValue),
    Eqn { eqn: usize, index: usize },
}

struct SideCtx {
    eqns: Vec<crate::_src::core::JaxprEqn>,
    origins: Vec<(Var, Origin)>,
    effectful: Vec<usize>,
}

impl SideCtx {
    fn new(jaxpr: &Jaxpr) -> Self {
        let eqns = jaxpr.eqns().read().expect("jaxpr eqns lock").clone();
        let mut origins: Vec<(Var, Origin)> = Vec::new();
        for (index, var) in jaxpr
            .invars()
            .read()
            .expect("jaxpr invars lock")
            .iter()
            .enumerate()
        {
            origins.push((var.clone(), Origin::Invar(index)));
        }
        let constvars = jaxpr
            .constvars()
            .read()
            .expect("jaxpr constvars lock")
            .clone();
        let consts = jaxpr.consts().read().expect("jaxpr consts lock").clone();
        for (var, value) in constvars.iter().zip(consts.iter()) {
            origins.push((var.clone(), Origin::Const(value.clone())));
        }
        for (eqn_index, eqn) in eqns.iter().enumerate() {
            for (index, var) in eqn
                .outvars()
                .read()
                .expect("eqn outvars lock")
                .iter()
                .enumerate()
            {
                origins.push((
                    var.clone(),
                    Origin::Eqn {
                        eqn: eqn_index,
                        index,
                    },
                ));
            }
        }
        let effectful = eqns
            .iter()
            .enumerate()
            .filter_map(|(index, eqn)| (!eqn.effects().is_empty()).then_some(index))
            .collect();
        Self {
            eqns,
            origins,
            effectful,
        }
    }

    fn origin_of(&self, var: &Var) -> Option<&Origin> {
        self.origins
            .iter()
            .find(|(candidate, _)| candidate == var)
            .map(|(_, origin)| origin)
    }
}

fn aval_eq(left: &AbstractValueRef, right: &AbstractValueRef) -> bool {
    match (left.comparison(), right.comparison()) {
        (Some(left), Some(right)) => {
            left.shape == right.shape
                && left.dtype == right.dtype
                && left.weak_type == right.weak_type
                && left.memory_space == right.memory_space
                && option_eq(&left.sharding, &right.sharding)
                && option_eq(&left.manual_axis_type, &right.manual_axis_type)
                && option_eq(&left.layout, &right.layout)
        }
        _ => left.ptr_eq(right),
    }
}

fn option_eq(left: &Option<CoreIrValue>, right: &Option<CoreIrValue>) -> bool {
    match (left, right) {
        (None, None) => true,
        (Some(left), Some(right)) => Arc::ptr_eq(left, right),
        _ => false,
    }
}

fn avals_eq(left: &[AbstractValueRef], right: &[AbstractValueRef]) -> bool {
    left.len() == right.len() && left.iter().zip(right.iter()).all(|(a, b)| aval_eq(a, b))
}

const MAX_COMPARE_DEPTH: usize = 64;

/// Source `compare_jaxprs`: symbolic equivalence up to renaming and DCE.
///
/// Conservative: may return `false` for equivalent jaxprs, never `true` for
/// different ones.
pub fn compare_jaxprs(left: &Jaxpr, right: &Jaxpr) -> bool {
    compare_jaxprs_at(left, right, 0)
}

/// Source `_same_value`'s `np.ndarray` branch: dtype, shape and C-order
/// `tobytes()` equality. Element bytes reuse the [`Element`] encoding used by
/// `HashableArray`, so signed zeros differ while equal NaN bit patterns match.
fn same_external_array(left: &dyn std::any::Any, right: &dyn std::any::Any) -> Option<bool> {
    fn same<T: Element>(left: &dyn std::any::Any, right: &dyn std::any::Any) -> Option<bool> {
        let left = left.downcast_ref::<ndarray::ArrayD<T>>()?;
        let right = right.downcast_ref::<ndarray::ArrayD<T>>()?;
        if left.shape() != right.shape() {
            return Some(false);
        }
        let bytes = |array: &ndarray::ArrayD<T>| {
            let mut out = Vec::with_capacity(array.len() * std::mem::size_of::<T>());
            for &element in array.iter() {
                element.write_le_bytes(&mut out);
            }
            out
        };
        Some(bytes(left) == bytes(right))
    }

    use num_complex::{Complex32, Complex64};
    macro_rules! compare_elements {
        ($($ty:ty),* $(,)?) => {
            $(
                if let Some(equal) = same::<$ty>(left, right) {
                    return Some(equal);
                }
            )*
        };
    }
    compare_elements!(
        bool,
        i8,
        i16,
        i32,
        i64,
        u8,
        u16,
        u32,
        u64,
        f32,
        f64,
        Complex32,
        Complex64
    );
    None
}

fn same_value(left: &CoreIrValue, right: &CoreIrValue, depth: usize) -> bool {
    // Source `_same_value` compares host values structurally and everything
    // else (e.g. a closed-over `jax.Array`, which is unhashable) by identity.
    // Device arrays and tracers therefore stay identity-compared; no buffer is
    // transferred to compare contents.
    if Arc::ptr_eq(left, right) {
        return true;
    }
    let left_any = &**left as &dyn std::any::Any;
    let right_any = &**right as &dyn std::any::Any;
    if let Some(equal) = same_external_array(left_any, right_any) {
        return equal;
    }
    if let (Some(a), Some(b)) = (
        left_any.downcast_ref::<crate::_src::literals::TypedInt>(),
        right_any.downcast_ref::<crate::_src::literals::TypedInt>(),
    ) {
        return a.value() == b.value();
    }
    if let (Some(a), Some(b)) = (
        left_any.downcast_ref::<crate::_src::literals::TypedFloat>(),
        right_any.downcast_ref::<crate::_src::literals::TypedFloat>(),
    ) {
        return a.value() == b.value();
    }
    if let (Some(a), Some(b)) = (
        left_any.downcast_ref::<crate::_src::literals::TypedComplex>(),
        right_any.downcast_ref::<crate::_src::literals::TypedComplex>(),
    ) {
        return a.value() == b.value();
    }
    if let (Some(a), Some(b)) = (
        left_any.downcast_ref::<num_bigint::BigInt>(),
        right_any.downcast_ref::<num_bigint::BigInt>(),
    ) {
        return a == b;
    }
    if let (Some(a), Some(b)) = (
        left_any.downcast_ref::<String>(),
        right_any.downcast_ref::<String>(),
    ) {
        return a == b;
    }
    if let (Some(a), Some(b)) = (
        left_any.downcast_ref::<bool>(),
        right_any.downcast_ref::<bool>(),
    ) {
        return a == b;
    }
    if let (Some(a), Some(b)) = (
        left_any.downcast_ref::<usize>(),
        right_any.downcast_ref::<usize>(),
    ) {
        return a == b;
    }
    if let (Some(a), Some(b)) = (
        left_any.downcast_ref::<i64>(),
        right_any.downcast_ref::<i64>(),
    ) {
        return a == b;
    }
    if let (Some(a), Some(b)) = (
        left_any.downcast_ref::<crate::_src::dtypes::DType>(),
        right_any.downcast_ref::<crate::_src::dtypes::DType>(),
    ) {
        return a == b;
    }
    if let (Some(a), Some(b)) = (
        left_any.downcast_ref::<Jaxpr>(),
        right_any.downcast_ref::<Jaxpr>(),
    ) {
        return compare_jaxprs_at(a, b, depth + 1);
    }
    if let (Some(a), Some(b)) = (
        left_any.downcast_ref::<RustTreeTuple>(),
        right_any.downcast_ref::<RustTreeTuple>(),
    ) {
        return a.0.len() == b.0.len()
            && a.0
                .iter()
                .zip(b.0.iter())
                .all(|(a, b)| same_value(a, b, depth));
    }
    if let (Some(a), Some(b)) = (
        left_any.downcast_ref::<RustTreeList>(),
        right_any.downcast_ref::<RustTreeList>(),
    ) {
        return a.0.len() == b.0.len()
            && a.0
                .iter()
                .zip(b.0.iter())
                .all(|(a, b)| same_value(a, b, depth));
    }
    false
}

fn same_params(left: &JaxprParams, right: &JaxprParams, depth: usize) -> bool {
    let left = left.read().expect("params lock").clone();
    let right = right.read().expect("params lock").clone();
    if left.len() != right.len() {
        return false;
    }
    for (key, value) in left.iter() {
        let Some(other) = right.get(key) else {
            return false;
        };
        if !same_value(value, other, depth) {
            return false;
        }
    }
    true
}

fn same_atom(left: &Atom, right: &Atom, ctx1: &SideCtx, ctx2: &SideCtx, depth: usize) -> bool {
    if !aval_eq(&left.aval(), &right.aval()) {
        return false;
    }
    match (left, right) {
        (Atom::Literal(left), Atom::Literal(right)) => same_value(&left.val(), &right.val(), depth),
        (Atom::Var(left), Atom::Var(right)) => {
            match (ctx1.origin_of(left), ctx2.origin_of(right)) {
                (Some(Origin::Invar(a)), Some(Origin::Invar(b))) => a == b,
                (Some(Origin::Const(a)), Some(Origin::Const(b))) => same_value(a, b, depth),
                (
                    Some(Origin::Eqn { eqn: e1, index: i1 }),
                    Some(Origin::Eqn { eqn: e2, index: i2 }),
                ) => i1 == i2 && same_eqn(*e1, *e2, ctx1, ctx2, depth),
                _ => false,
            }
        }
        _ => false,
    }
}

fn same_eqn(index1: usize, index2: usize, ctx1: &SideCtx, ctx2: &SideCtx, depth: usize) -> bool {
    let eqn1 = &ctx1.eqns[index1];
    let eqn2 = &ctx2.eqns[index2];
    let effects1 = eqn1.effects();
    let effects2 = eqn2.effects();
    if !effects1.is_empty() || !effects2.is_empty() {
        // Effectful equations must correspond in program order.
        let position1 = ctx1.effectful.iter().position(|&index| index == index1);
        let position2 = ctx2.effectful.iter().position(|&index| index == index2);
        if position1.is_none() || position1 != position2 {
            return false;
        }
    }
    if !eqn1.primitive().same_identity(&eqn2.primitive()) {
        return false;
    }
    let invars1 = eqn1.invars().read().expect("eqn invars lock").clone();
    let invars2 = eqn2.invars().read().expect("eqn invars lock").clone();
    if invars1.len() != invars2.len() {
        return false;
    }
    if !same_params(&eqn1.params(), &eqn2.params(), depth) {
        return false;
    }
    invars1
        .iter()
        .zip(invars2.iter())
        .all(|(a, b)| same_atom(a, b, ctx1, ctx2, depth))
}

fn compare_jaxprs_at(jaxpr1: &Jaxpr, jaxpr2: &Jaxpr, depth: usize) -> bool {
    if depth > MAX_COMPARE_DEPTH {
        return false;
    }
    if !avals_eq(&jaxpr1.in_avals(), &jaxpr2.in_avals())
        || !avals_eq(&jaxpr1.out_avals(), &jaxpr2.out_avals())
    {
        return false;
    }
    let ctx1 = SideCtx::new(jaxpr1);
    let ctx2 = SideCtx::new(jaxpr2);
    if ctx1.effectful.len() != ctx2.effectful.len() {
        return false;
    }
    let outvars1 = jaxpr1.outvars().read().expect("jaxpr outvars lock").clone();
    let outvars2 = jaxpr2.outvars().read().expect("jaxpr outvars lock").clone();
    if outvars1.len() != outvars2.len() {
        return false;
    }
    if !outvars1
        .iter()
        .zip(outvars2.iter())
        .all(|(a, b)| same_atom(a, b, &ctx1, &ctx2, depth))
    {
        return false;
    }
    // Effectful equations without outvars are unreachable from the outputs.
    ctx1.effectful
        .iter()
        .zip(ctx2.effectful.iter())
        .all(|(&e1, &e2)| same_eqn(e1, e2, &ctx1, &ctx2, depth))
}

// ---------------------------------------------------------------------------
// State-discharge helpers
// ---------------------------------------------------------------------------

/// Source `get_write_indices`: positions of written/accumulated consts/invars.
pub fn get_write_indices(jaxpr: &Jaxpr) -> BTreeSet<usize> {
    use crate::_src::state::types::{AccumEffect, WriteEffect};

    let mut all_vars: Vec<Var> = Vec::new();
    all_vars.extend(
        jaxpr
            .constvars()
            .read()
            .expect("jaxpr constvars lock")
            .iter()
            .cloned(),
    );
    all_vars.extend(
        jaxpr
            .invars()
            .read()
            .expect("jaxpr invars lock")
            .iter()
            .cloned(),
    );
    let mut indices = BTreeSet::new();
    let eqns = jaxpr.eqns().read().expect("jaxpr eqns lock").clone();
    for eqn in eqns.iter() {
        for effect in eqn.effects().iter() {
            let writes =
                effect.is_instance_of::<WriteEffect>() || effect.is_instance_of::<AccumEffect>();
            if !writes {
                continue;
            }
            let Some(input) = effect
                .as_effect()
                .jaxpr_input_atom_effect()
                .map(|effect| *effect.input())
            else {
                continue;
            };
            // The translated ref effects store the constvar/invar position.
            if input < all_vars.len() {
                indices.insert(input);
            }
        }
    }
    indices
}

// ---------------------------------------------------------------------------
// Block-spec helpers
// ---------------------------------------------------------------------------

/// Source `filter_no_block_specs`: `no_block_spec` entries become `None`.
pub fn filter_no_block_specs(
    values: &[CoreIrValue],
    block_specs: &[Option<BlockSpec>],
) -> (Vec<Option<CoreIrValue>>, Vec<Option<BlockSpec>>) {
    let filtered_values = values
        .iter()
        .zip(block_specs.iter())
        .map(|(value, spec)| match spec {
            Some(_) => Some(value.clone()),
            None => None,
        })
        .collect();
    let filtered_specs = block_specs.iter().map(|spec| spec.clone()).collect();
    (filtered_values, filtered_specs)
}

/// Checked variant used at the frontend boundary where Python's tree-map
/// would reject mismatched structures instead of truncating with `zip`.
pub fn filter_no_block_specs_checked(
    values: &[CoreIrValue],
    block_specs: &[Option<BlockSpec>],
) -> Result<(Vec<Option<CoreIrValue>>, Vec<Option<BlockSpec>>), SourceError> {
    if values.len() != block_specs.len() {
        return Err(SourceError::new(
            SourceErrorClass::ValueError,
            format!(
                "values and block_specs must have the same number of leaves, got {} and {}",
                values.len(),
                block_specs.len()
            ),
        ));
    }
    Ok(filter_no_block_specs(values, block_specs))
}

/// Partition closed-over values in the source order while retaining the
/// scalar-prefetch mask for the caller's descriptor.
pub fn partition_fusion_values(
    values: &[CoreIrValue],
    scalar_prefetch: &[bool],
) -> Result<(Vec<CoreIrValue>, Vec<CoreIrValue>), SourceError> {
    if values.len() != scalar_prefetch.len() {
        return Err(SourceError::new(
            SourceErrorClass::ValueError,
            format!(
                "values and scalar_prefetch must have the same length, got {} and {}",
                values.len(),
                scalar_prefetch.len()
            ),
        ));
    }
    let mut regular = Vec::new();
    let mut prefetched = Vec::new();
    for (value, is_prefetched) in values.iter().zip(scalar_prefetch) {
        if *is_prefetched {
            prefetched.push(value.clone());
        } else {
            regular.push(value.clone());
        }
    }
    Ok((regular, prefetched))
}

/// Source `block_spec_with_prefetch`: append the scalar-prefetch refs to each
/// block spec's index map.
pub fn block_spec_with_prefetch(
    block_specs: &[Option<BlockSpec>],
    scalar_prefetch_smem_refs: &[CoreIrValue],
) -> Vec<Option<BlockSpec>> {
    block_specs
        .iter()
        .map(|spec| {
            let Some(spec) = spec else {
                return None;
            };
            let Some(index_map) = &spec.index_map else {
                return Some(spec.clone());
            };
            let original = index_map.clone();
            let refs = scalar_prefetch_smem_refs.to_vec();
            let mut wrapped = spec.clone();
            wrapped.index_map = Some(IndexMapFunc::new(move |args: &[CoreIrValue]| {
                let mut extended = args.to_vec();
                extended.extend(refs.iter().cloned());
                original.call(&extended)
            }));
            Some(wrapped)
        })
        .collect()
}

/// The `no_block_spec` sentinel re-exported for callers.
pub const NO_BLOCK_SPEC_VALUE: crate::_src::pallas::core::NoBlockSpec =
    crate::_src::pallas::core::NO_BLOCK_SPEC;

/// Source `make_jaxpr` and `discharge_state` need the tracing/discharge layers.
pub fn discharge_state_boundary() -> crate::_src::core::CoreIrError {
    crate::_src::core::CoreIrError::Source(SourceError::new(
        crate::_src::core::SourceErrorClass::NotImplementedError,
        "fuser_utils.discharge_state needs the state-discharge jaxpr interpreter",
    ))
}

pub fn discharge_state() -> crate::_src::core::CoreIrError {
    discharge_state_boundary()
}
