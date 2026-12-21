//! Port of `jax/experimental/colocated_python/func.py`.

use std::sync::Arc;

use crate::_src::core::{ShapeDtypeStruct, SourceError, SourceErrorClass};
use crate::_src::tree_util::RustTreeDef;

pub use super::ColocatedSpec;

/// Output-spec callback used by the front-end specialization contract.
pub type OutputSpecsFn = Arc<
    dyn Fn(&[ShapeDtypeStruct]) -> Result<Vec<ShapeDtypeStruct>, SourceError>
        + Send
        + Sync
        + 'static,
>;

/// Keyword-style overrides for [`Specialization::update`].
#[derive(Default)]
pub struct SpecializationUpdate {
    pub in_specs_treedef: Option<RustTreeDef>,
    pub in_specs_leaves: Option<Vec<ShapeDtypeStruct>>,
    pub out_specs_fn: Option<OutputSpecsFn>,
    pub out_specs_treedef: Option<RustTreeDef>,
    pub out_specs_leaves: Option<Vec<ShapeDtypeStruct>>,
    pub devices: Option<Vec<u64>>,
}

/// A single-use specialization, matching the source `Specialization` dataclass.
#[derive(Clone)]
pub struct Specialization {
    pub in_specs_treedef: Option<RustTreeDef>,
    pub in_specs_leaves: Option<Vec<ShapeDtypeStruct>>,
    pub out_specs_fn: Option<OutputSpecsFn>,
    pub out_specs_treedef: Option<RustTreeDef>,
    pub out_specs_leaves: Option<Vec<ShapeDtypeStruct>>,
    pub devices: Option<Vec<u64>>,
}

impl Default for Specialization {
    fn default() -> Self {
        Self {
            in_specs_treedef: None,
            in_specs_leaves: None,
            out_specs_fn: None,
            out_specs_treedef: None,
            out_specs_leaves: None,
            devices: None,
        }
    }
}

impl Specialization {
    /// Apply source-style overrides without allowing a field to be specified twice.
    pub fn update(&self, update: SpecializationUpdate) -> Result<Self, SourceError> {
        let in_specs_treedef = match update.in_specs_treedef {
            None => self.in_specs_treedef.clone(),
            Some(_) if self.in_specs_treedef.is_some() => {
                return Err(value_error("in_specs already specified"));
            }
            Some(value) => Some(value),
        };
        let in_specs_leaves = match update.in_specs_leaves {
            None => self.in_specs_leaves.clone(),
            Some(_) if self.in_specs_leaves.is_some() => {
                return Err(value_error("in_specs already specified"));
            }
            Some(value) => Some(value),
        };
        let out_specs_fn = match update.out_specs_fn {
            None => self.out_specs_fn.clone(),
            Some(_) if self.out_specs_fn.is_some() => {
                return Err(value_error("out_specs_fn already specified"));
            }
            Some(value) => Some(value),
        };
        let out_specs_treedef = match update.out_specs_treedef {
            None => self.out_specs_treedef.clone(),
            Some(_) if self.out_specs_treedef.is_some() => {
                return Err(value_error("out_specs already specified"));
            }
            Some(value) => Some(value),
        };
        let out_specs_leaves = match update.out_specs_leaves {
            None => self.out_specs_leaves.clone(),
            Some(_) if self.out_specs_leaves.is_some() => {
                return Err(value_error("out_specs already specified"));
            }
            Some(value) => Some(value),
        };
        let devices = match update.devices {
            None => self.devices.clone(),
            Some(_) if self.devices.is_some() => {
                return Err(value_error("devices already specified"));
            }
            Some(value) => Some(value),
        };
        Ok(Self {
            in_specs_treedef,
            in_specs_leaves,
            out_specs_fn,
            out_specs_treedef,
            out_specs_leaves,
            devices,
        })
    }
}

fn value_error(message: &'static str) -> SourceError {
    SourceError::new(SourceErrorClass::ValueError, message)
}
