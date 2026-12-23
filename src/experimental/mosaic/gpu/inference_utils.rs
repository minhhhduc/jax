//! Source translation of `jax/experimental/mosaic/gpu/inference_utils.py`.

use std::collections::BTreeMap;

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

pub const MODULE_KIND: &str = "mosaic_gpu_inference_utils";

/// Minimal attribute map modeling an MLIR operation's layout/transform attrs.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OpLayoutAttrs {
    pub name: String,
    pub attrs: BTreeMap<String, Vec<String>>,
}

impl OpLayoutAttrs {
    fn get_array(&self, attr: &str) -> Result<&[String], CoreIrError> {
        self.attrs.get(attr).map(Vec::as_slice).ok_or_else(|| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                format!("{} does not have an {attr} attribute", self.name),
            ))
        })
    }

    pub fn in_layouts(&self) -> Result<&[String], CoreIrError> {
        self.get_array("in_layouts")
    }

    pub fn out_layouts(&self) -> Result<&[String], CoreIrError> {
        self.get_array("out_layouts")
    }

    pub fn in_transforms(&self) -> Result<&[String], CoreIrError> {
        self.get_array("in_transforms")
    }

    pub fn out_transforms(&self) -> Result<&[String], CoreIrError> {
        self.get_array("out_transforms")
    }

    pub fn in_tmem_layouts(&self) -> Result<&[String], CoreIrError> {
        self.get_array("in_tmem_layouts")
    }

    pub fn out_tmem_layouts(&self) -> Result<&[String], CoreIrError> {
        self.get_array("out_tmem_layouts")
    }
}
