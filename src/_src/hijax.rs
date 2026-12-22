//! Frontend contracts from `jax/_src/hijax.py`.

use std::collections::{BTreeMap, BTreeSet};

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

pub use crate::_src::effects::control_flow_allowed_effects;
pub use crate::_src::interpreters::ad::{GradAccum, UndefinedPrimal, instantiate_zeros,
    is_undefined_primal, linearize_from_jvp};
pub use crate::_src::state::types::TransformedRef;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HiPrimitiveSpec {
    pub name: String,
    pub has_effects: bool,
}

impl HiPrimitiveSpec {
    pub fn new(name: impl Into<String>, has_effects: bool) -> Self {
        Self {
            name: name.into(),
            has_effects,
        }
    }
}

fn source_error(class: SourceErrorClass, message: impl Into<String>) -> SourceError {
    SourceError::new(class, message)
}

/// Source `_must_override`, retaining the source error class and message.
pub fn must_override(type_name: &str, method: &str, needed_for: &str) -> CoreIrError {
    CoreIrError::Source(source_error(
        SourceErrorClass::NotImplementedError,
        format!(
            "{needed_for} requires {type_name} to implement the `{method}` method"
        ),
    ))
}

/// Metadata for a high-level type extension.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HiType {
    pub name: String,
}

impl HiType {
    pub fn new(name: impl Into<String>) -> Self {
        Self { name: name.into() }
    }

    pub fn require_override(&self, method: &str, needed_for: &str) -> CoreIrError {
        must_override(&self.name, method, needed_for)
    }
}

/// Opaque mapping metadata used by scan/vmap contracts.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct MappingSpec;

/// High-level partitioning metadata. Native mesh lowering remains provider-owned.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HiPspec {
    pub name: String,
}

impl HiPspec {
    pub fn new(name: impl Into<String>) -> Self {
        Self { name: name.into() }
    }

    pub fn require_override(&self, method: &str, needed_for: &str) -> CoreIrError {
        must_override(&self.name, method, needed_for)
    }
}

/// Source `HiPrim` construction/identity contract without executing transforms.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HiPrim {
    pub spec: HiPrimitiveSpec,
    pub in_avals: Vec<String>,
    pub out_aval: String,
    pub params: BTreeMap<String, String>,
    pub effects: BTreeSet<String>,
}

impl HiPrim {
    pub fn from_contract(
        name: impl Into<String>,
        in_avals: Option<Vec<String>>,
        out_aval: Option<String>,
        params: Option<BTreeMap<String, String>>,
        has_effects: bool,
    ) -> Result<Self, SourceError> {
        let in_avals = in_avals.ok_or_else(|| {
            source_error(
                SourceErrorClass::AttributeError,
                "subclass __init__ should set `self.in_avals`",
            )
        })?;
        let out_aval = out_aval.ok_or_else(|| {
            source_error(
                SourceErrorClass::AttributeError,
                "subclass __init__ should set `self.out_aval`",
            )
        })?;
        let params = params.ok_or_else(|| {
            source_error(
                SourceErrorClass::AttributeError,
                "subclass __init__ should set `self.params`",
            )
        })?;
        Ok(Self {
            spec: HiPrimitiveSpec::new(name, has_effects),
            in_avals,
            out_aval,
            params,
            effects: BTreeSet::new(),
        })
    }

    pub fn pp_params(&self) -> BTreeMap<String, String> {
        self.params
            .iter()
            .filter(|(name, _)| !name.starts_with('_'))
            .map(|(name, value)| (name.clone(), value.clone()))
            .collect()
    }

    pub fn expand_error(&self) -> CoreIrError {
        CoreIrError::Source(source_error(
            SourceErrorClass::NotImplementedError,
            format!(
                "subclass {} must implement `expand`",
                self.spec.name
            ),
        ))
    }

    pub fn physicalize_error(&self) -> CoreIrError {
        CoreIrError::UnsupportedProvider {
            operation: "HiPrim physicalization",
        }
    }
}
