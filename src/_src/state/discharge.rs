//! State-primitive discharge scaffolding from `jax/_src/state/discharge.py`.
//!
//! The full `discharge_state` interpreter needs the stateful tracing layer
//! (`run_state`, gather/scatter transforms, pjit and custom-call discharge
//! rules). This module translates the parts that are purely structural and
//! independently verifiable: the discharged abstract value, the environment,
//! the rule context, and the discharge-rule registry.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, LazyLock, RwLock};

use super::super::core::{
    AbstractValueRef, CoreIrError, CoreIrValue, JaxprParams, MemorySpace, PrimitiveRef,
    ShapedArray, SourceError, Var,
};

/// Source `Environment`: values bound to `Var`s during discharge interpretation.
#[derive(Default)]
pub struct Environment {
    // `Var`s are keyed by allocation identity (their aval is behind a lock).
    values: HashMap<usize, CoreIrValue>,
}

impl Environment {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn write(&mut self, var: &Var, value: CoreIrValue) {
        self.values.insert(var.allocation_id(), value);
    }

    pub fn read(&self, var: &Var) -> Option<&CoreIrValue> {
        self.values.get(&var.allocation_id())
    }
}

/// Source `DischargeContext`.
#[derive(Clone, Debug)]
pub struct DischargeContext {
    pub in_avals: Vec<AbstractValueRef>,
    pub out_avals: Vec<AbstractValueRef>,
    pub should_discharge: Vec<bool>,
    pub strip_memory_space: bool,
}

/// Source `DischargeRule`: returns `(new_invals, new_outvals)`.
///
/// `new_invals` has one entry per input, `None` when the input was not updated;
/// `new_outvals` has one entry per primitive result.
pub type DischargeRule = Arc<
    dyn Fn(
            &DischargeContext,
            &[CoreIrValue],
            &JaxprParams,
        ) -> Result<(Vec<Option<CoreIrValue>>, Vec<CoreIrValue>), SourceError>
        + Send
        + Sync,
>;

static DISCHARGE_RULES: LazyLock<RwLock<HashMap<usize, DischargeRule>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));

/// Source `register_discharge_rule`.
pub fn register_discharge_rule(prim: &super::super::core::Primitive, rule: DischargeRule) {
    DISCHARGE_RULES
        .write()
        .expect("discharge_rules lock poisoned")
        .insert(prim.allocation_id(), rule);
}

pub fn get_discharge_rule(prim: &PrimitiveRef) -> Option<DischargeRule> {
    DISCHARGE_RULES
        .read()
        .expect("discharge_rules lock poisoned")
        .get(&prim.allocation_id())
        .cloned()
}

static NEUTRAL_MEMORY_SPACES: LazyLock<RwLock<HashSet<MemorySpace>>> =
    LazyLock::new(|| RwLock::new(HashSet::from([MemorySpace::Device, MemorySpace::Any])));

/// Source `register_neutral_memory_space`.
pub fn register_neutral_memory_space(memory_space: MemorySpace) {
    NEUTRAL_MEMORY_SPACES
        .write()
        .expect("neutral_memory_spaces lock poisoned")
        .insert(memory_space);
}

/// Source `is_neutral_memory_space` (`None` is neutral by construction).
pub fn is_neutral_memory_space(memory_space: Option<MemorySpace>) -> bool {
    match memory_space {
        None => true,
        Some(memory_space) => NEUTRAL_MEMORY_SPACES
            .read()
            .expect("neutral_memory_spaces lock poisoned")
            .contains(&memory_space),
    }
}

/// Source `discharged_aval`.
pub fn discharged_aval(
    aval: &AbstractValueRef,
    discharge: bool,
    strip_memory_space: bool,
) -> AbstractValueRef {
    if !discharge {
        return aval.clone();
    }
    let Some((inner, memory_space)) = aval.ref_parts() else {
        return aval.clone();
    };
    let Some(comparison) = inner.comparison() else {
        return inner;
    };
    let Some(memory_space) = memory_space else {
        return inner;
    };
    let updated_memory_space = if strip_memory_space {
        MemorySpace::Device
    } else {
        memory_space
    };
    AbstractValueRef::new(ShapedArray::new_with(
        comparison.shape,
        comparison.dtype,
        comparison.weak_type,
        comparison.sharding,
        comparison.manual_axis_type,
        updated_memory_space,
        comparison.layout,
    ))
}

fn is_shaped(
    x: &CoreIrValue,
    provider: &dyn super::super::interpreters::partial_eval::PartialEvalValueProvider,
) -> Result<bool, CoreIrError> {
    Ok(
        super::super::interpreters::partial_eval::typeof_value(provider, x)?
            .comparison()
            .is_some(),
    )
}

fn neutral(memory_space: Option<MemorySpace>, additional: &[MemorySpace]) -> bool {
    is_neutral_memory_space(memory_space)
        || memory_space.is_some_and(|memory_space| additional.contains(&memory_space))
}

/// Source `unconstrain`: drop a non-neutral memory-space constraint.
pub fn unconstrain(
    x: &CoreIrValue,
    memory_space: Option<MemorySpace>,
    strip: bool,
    neutral_memory_spaces: &[MemorySpace],
    provider: &dyn super::super::interpreters::partial_eval::PartialEvalValueProvider,
) -> Result<CoreIrValue, CoreIrError> {
    if !is_shaped(x, provider)? {
        return Ok(Arc::clone(x));
    }
    if strip || neutral(memory_space, neutral_memory_spaces) {
        return Ok(Arc::clone(x));
    }
    super::primitives::with_memory_space_constraint(x, MemorySpace::Device)
}

/// Source `constrain`: apply the requested memory-space constraint.
pub fn constrain(
    x: &CoreIrValue,
    memory_space: Option<MemorySpace>,
    strip: bool,
    neutral_memory_spaces: &[MemorySpace],
    provider: &dyn super::super::interpreters::partial_eval::PartialEvalValueProvider,
) -> Result<CoreIrValue, CoreIrError> {
    if !is_shaped(x, provider)? {
        return Ok(Arc::clone(x));
    }
    if strip || neutral(memory_space, neutral_memory_spaces) {
        return Ok(Arc::clone(x));
    }
    super::primitives::with_memory_space_constraint(
        x,
        memory_space.expect("non-neutral memory space is present"),
    )
}
