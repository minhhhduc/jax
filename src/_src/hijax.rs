//! Frontend contracts from `jax/_src/hijax.py`.

use std::any::type_name;
use std::collections::{BTreeMap, BTreeSet};

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};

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

    pub fn lo_ty(&self) -> Result<Vec<String>, CoreIrError> {
        Err(self.require_override("lo_ty", "lowering (e.g. under jit)"))
    }

    pub fn lower_val(&self, _value: &CoreIrValue) -> Result<Vec<CoreIrValue>, CoreIrError> {
        Err(self.require_override("lower_val", "lowering values (e.g. under jit)"))
    }

    pub fn raise_val(&self, _values: &[CoreIrValue]) -> Result<CoreIrValue, CoreIrError> {
        Err(self.require_override("raise_val", "raising lowered values (e.g. under jit)"))
    }

    pub fn to_tangent_aval(&self) -> Result<Self, CoreIrError> {
        Err(self.require_override("to_tangent_aval", "autodiff"))
    }

    pub fn to_ct_aval(&self) -> Result<Self, CoreIrError> {
        self.to_tangent_aval()
    }

    pub fn vspace_zero(&self) -> Result<CoreIrValue, CoreIrError> {
        Err(self.require_override("vspace_zero", "use as a tangent/cotangent type"))
    }

    pub fn vspace_add(
        &self,
        _x: &CoreIrValue,
        _y: &CoreIrValue,
    ) -> Result<CoreIrValue, CoreIrError> {
        Err(self.require_override("vspace_add", "use as a tangent/cotangent type"))
    }

    pub fn dec_rank(&self, _size: Option<usize>, _spec: &MappingSpec) -> Result<Self, CoreIrError> {
        Err(self.require_override("dec_rank", "vmap"))
    }

    pub fn inc_rank(&self, _size: Option<usize>, _spec: &MappingSpec) -> Result<Self, CoreIrError> {
        Err(self.require_override("inc_rank", "vmap"))
    }

    pub fn leading_axis_spec(&self) -> Result<MappingSpec, CoreIrError> {
        Err(self.require_override("leading_axis_spec", "scan"))
    }

    pub fn shard(
        &self,
        _mesh: &str,
        _manual_axes: &BTreeSet<String>,
        _check_vma: bool,
        _spec: &HiPspec,
    ) -> Result<Self, CoreIrError> {
        Err(self.require_override("shard", "shard_map"))
    }

    pub fn unshard(
        &self,
        _mesh: &str,
        _check_vma: bool,
        _spec: &HiPspec,
    ) -> Result<Self, CoreIrError> {
        Err(self.require_override("unshard", "shard_map"))
    }

    pub fn nospec(
        &self,
        _mesh: &str,
        _check_vma: bool,
        _all_names: &[String],
    ) -> Result<HiPspec, CoreIrError> {
        Err(self.require_override("nospec", "autodiff through shard_map"))
    }

    pub fn reshard(&self, _sharding: &str) -> Result<Self, CoreIrError> {
        Err(self.require_override("reshard", "reshard"))
    }
}

/// Source `register_hitype`; canonicalization remains in the existing core registry.
pub fn register_hitype<T: 'static>(typeof_fn: crate::_src::core::PyTypeAvalFn) {
    crate::_src::core::register_pytype_aval_mapping::<T>(type_name::<T>(), typeof_fn);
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

    pub fn to_lo(&self) -> Result<Vec<String>, CoreIrError> {
        Err(self.require_override("to_lo", "shard_map"))
    }

    pub fn from_lo(&self, _lo_specs: &[String]) -> Result<Self, CoreIrError> {
        Err(self.require_override("from_lo", "explicit_axes / auto_axes"))
    }

    pub fn to_tangent_spec(&self) -> Result<Self, CoreIrError> {
        Err(self.require_override("to_tangent_spec", "autodiff through shard_map"))
    }

    pub fn to_ct_spec(&self) -> Result<Self, CoreIrError> {
        Err(self.require_override("to_ct_spec", "autodiff through shard_map"))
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

    pub fn has_effects(&self) -> bool {
        self.spec.has_effects
    }

    pub fn dce(&self, used_outs: &[bool]) -> Option<Self> {
        if !used_outs.iter().any(|used| *used) && !self.has_effects() {
            None
        } else {
            Some(self.clone())
        }
    }

    pub fn repr(&self) -> String {
        self.spec.name.clone()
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

fn shape_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(source_error(SourceErrorClass::ValueError, message))
}

/// Contract form of source `unmap_avals` for shape descriptors.
pub fn unmap_avals(
    axis_size: usize,
    avals: &[Vec<usize>],
    dims: &[Option<usize>],
) -> Result<Vec<Vec<usize>>, CoreIrError> {
    if avals.len() != dims.len() {
        return Err(shape_error(format!(
            "unmap_avals expected {} dims, got {}",
            avals.len(),
            dims.len()
        )));
    }
    avals
        .iter()
        .zip(dims)
        .map(|(aval, dim)| {
            let Some(dim) = dim else {
                return Ok(aval.clone());
            };
            if *dim >= aval.len() {
                return Err(shape_error(format!(
                    "mapped dimension {dim} is out of bounds for rank {}",
                    aval.len()
                )));
            }
            if aval[*dim] != axis_size {
                return Err(shape_error(format!(
                    "mapped dimension {dim} has size {}, expected {axis_size}",
                    aval[*dim]
                )));
            }
            let mut unmapped = aval.clone();
            unmapped.remove(*dim);
            Ok(unmapped)
        })
        .collect()
}

/// Contract form of source `bdims_at_front` for shape descriptors.
pub fn bdims_at_front(
    axis_size: usize,
    avals: &[Vec<usize>],
    dims: &[Option<usize>],
) -> Result<Vec<Vec<usize>>, CoreIrError> {
    if avals.len() != dims.len() {
        return Err(shape_error(format!(
            "bdims_at_front expected {} dims, got {}",
            avals.len(),
            dims.len()
        )));
    }
    avals
        .iter()
        .zip(dims)
        .map(|(aval, dim)| {
            let Some(dim) = dim else {
                return Ok(aval.clone());
            };
            if *dim >= aval.len() {
                return Err(shape_error(format!(
                    "mapped dimension {dim} is out of bounds for rank {}",
                    aval.len()
                )));
            }
            if aval[*dim] != axis_size {
                return Err(shape_error(format!(
                    "mapped dimension {dim} has size {}, expected {axis_size}",
                    aval[*dim]
                )));
            }
            let mut front = aval.clone();
            let size = front.remove(*dim);
            front.insert(0, size);
            Ok(front)
        })
        .collect()
}
