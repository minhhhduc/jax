//! Port of `jax/experimental/colocated_python/func.py`.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use crate::_src::core::{ShapeDtypeStruct, SourceError, source_value_error};
use crate::_src::tree_util::RustTreeDef;

pub use super::ColocatedSpec;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FunctionInfo {
    pub name: String,
    pub sourceinfo: Option<String>,
    pub signature: Option<String>,
}

impl FunctionInfo {
    pub fn new(
        name: impl Into<String>,
        sourceinfo: Option<impl Into<String>>,
        signature: Option<impl Into<String>>,
    ) -> Self {
        Self {
            name: name.into(),
            sourceinfo: sourceinfo.map(Into::into),
            signature: signature.map(Into::into),
        }
    }

    pub fn validate(&self) -> Result<(), SourceError> {
        if self.name.is_empty() {
            return Err(source_value_error("colocated function name must be non-empty"));
        }
        Ok(())
    }
}

/// Array metadata used for input-spec inference before a native call.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ArraySpec {
    pub shape: Vec<usize>,
    pub dtype: String,
    pub device_ids: Vec<u64>,
}

impl ArraySpec {
    pub fn new(
        shape: impl IntoIterator<Item = usize>,
        dtype: impl Into<String>,
        device_ids: impl IntoIterator<Item = u64>,
    ) -> Self {
        Self {
            shape: shape.into_iter().collect(),
            dtype: dtype.into(),
            device_ids: device_ids.into_iter().collect(),
        }
    }

    pub fn validate(&self) -> Result<(), SourceError> {
        if self.dtype.is_empty() {
            return Err(source_value_error("array dtype must be non-empty"));
        }
        if self.device_ids.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(source_value_error("array device IDs must be unique"));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColocatedCallableContract {
    pub info: FunctionInfo,
    pub specialization: SpecializationContract,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecializationContract {
    pub has_input_specs: bool,
    pub has_output_specs: bool,
    pub device_ids: Vec<u64>,
}

impl ColocatedCallableContract {
    pub fn new(info: FunctionInfo, specialization: SpecializationContract) -> Result<Self, SourceError> {
        info.validate()?;
        specialization.validate()?;
        Ok(Self { info, specialization })
    }
}

impl SpecializationContract {
    pub fn validate(&self) -> Result<(), SourceError> {
        if self.has_output_specs && !self.has_input_specs {
            return Err(source_value_error("output specs require input specs"));
        }
        if self.device_ids.is_empty() {
            return Err(source_value_error("colocated function requires at least one device"));
        }
        if self.device_ids.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(source_value_error("specialization device IDs must be unique"));
        }
        Ok(())
    }
}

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
                return Err(source_value_error("in_specs already specified"));
            }
            Some(value) => Some(value),
        };
        let in_specs_leaves = match update.in_specs_leaves {
            None => self.in_specs_leaves.clone(),
            Some(_) if self.in_specs_leaves.is_some() => {
                return Err(source_value_error("in_specs already specified"));
            }
            Some(value) => Some(value),
        };
        let out_specs_fn = match update.out_specs_fn {
            None => self.out_specs_fn.clone(),
            Some(_) if self.out_specs_fn.is_some() => {
                return Err(source_value_error("out_specs_fn already specified"));
            }
            Some(value) => Some(value),
        };
        let out_specs_treedef = match update.out_specs_treedef {
            None => self.out_specs_treedef.clone(),
            Some(_) if self.out_specs_treedef.is_some() => {
                return Err(source_value_error("out_specs already specified"));
            }
            Some(value) => Some(value),
        };
        let out_specs_leaves = match update.out_specs_leaves {
            None => self.out_specs_leaves.clone(),
            Some(_) if self.out_specs_leaves.is_some() => {
                return Err(source_value_error("out_specs already specified"));
            }
            Some(value) => Some(value),
        };
        let devices = match update.devices {
            None => self.devices.clone(),
            Some(_) if self.devices.is_some() => {
                return Err(source_value_error("devices already specified"));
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

    pub fn validate(&self) -> Result<(), SourceError> {
        if self.in_specs_treedef.is_some() != self.in_specs_leaves.is_some() {
            return Err(source_value_error("in_specs treedef and leaves must be provided together"));
        }
        if self.out_specs_treedef.is_some() != self.out_specs_leaves.is_some() {
            return Err(source_value_error("out_specs treedef and leaves must be provided together"));
        }
        if self.out_specs_fn.is_some() && self.out_specs_leaves.is_some() {
            return Err(source_value_error("out_specs_fn cannot be combined with out_specs"));
        }
        if self.devices.as_ref().is_some_and(Vec::is_empty) {
            return Err(source_value_error("devices must be non-empty"));
        }
        Ok(())
    }
}

pub fn infer_devices_from_args(args: &[ArraySpec]) -> Result<Option<Vec<u64>>, SourceError> {
    let mut lists = BTreeSet::new();
    for arg in args {
        arg.validate()?;
        if !arg.device_ids.is_empty() {
            lists.insert(arg.device_ids.clone());
        }
    }
    match lists.len() {
        0 => Ok(None),
        1 => Ok(lists.into_iter().next()),
        _ => Err(source_value_error(
            "All arguments must use the same device list, but got multiple device lists",
        )),
    }
}

pub fn is_prng_key_dtype(dtype: &str) -> bool {
    dtype.starts_with("key<") || dtype == "prng_key"
}

pub fn get_prng_key_info(specs: &[ArraySpec]) -> Result<BTreeMap<usize, String>, SourceError> {
    let mut result = BTreeMap::new();
    for (index, spec) in specs.iter().enumerate() {
        spec.validate()?;
        if is_prng_key_dtype(&spec.dtype) {
            let implementation = spec
                .dtype
                .strip_prefix("key<")
                .and_then(|dtype| dtype.strip_suffix('>'))
                .unwrap_or("default");
            result.insert(index, implementation.to_owned());
        }
    }
    Ok(result)
}

pub fn validate_call_specs(
    args: &[ArraySpec],
    expected: &[ArraySpec],
) -> Result<(), SourceError> {
    if args.len() != expected.len() {
        return Err(source_value_error(format!(
            "expected {} arguments, got {}",
            expected.len(),
            args.len()
        )));
    }
    for (index, (arg, spec)) in args.iter().zip(expected).enumerate() {
        arg.validate()?;
        spec.validate()?;
        if arg.shape != spec.shape || arg.dtype != spec.dtype {
            return Err(source_value_error(format!("argument {index} does not match its input spec")));
        }
    }
    Ok(())
}

