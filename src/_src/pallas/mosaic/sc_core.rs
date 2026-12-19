//! Source translation of `jax/_src/pallas/mosaic/sc_core.py`
//! (`ScalarSubcoreMesh` and `VectorSubcoreMesh` validation & compatibility).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

fn value_error(msg: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, msg))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScalarSubcoreMesh {
    pub axis_name: String,
    pub num_cores: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VectorSubcoreMesh {
    pub core_axis_name: String,
    pub subcore_axis_name: String,
    pub num_cores: usize,
    pub num_subcores: usize,
}

impl ScalarSubcoreMesh {
    pub fn validate(&self, max_cores: usize) -> Result<(), CoreIrError> {
        if self.num_cores > max_cores {
            return Err(value_error(format!(
                "Mesh has {} cores, but the current TPU chip has only {max_cores} SparseCores",
                self.num_cores
            )));
        }
        Ok(())
    }

    pub fn check_compatible_with_scalar(&self, _other: &ScalarSubcoreMesh) -> Result<(), CoreIrError> {
        Err(value_error("You can't use two different ScalarSubcoreMeshes."))
    }

    pub fn check_compatible_with_vector(&self, other: &VectorSubcoreMesh) -> Result<(), CoreIrError> {
        if self.axis_name == other.core_axis_name && self.num_cores == other.num_cores {
            Ok(())
        } else {
            Err(value_error(format!(
                "{self:?} should have the same core axis name and number of cores as the VectorSubcoreMesh {other:?}."
            )))
        }
    }
}

impl VectorSubcoreMesh {
    pub fn validate(&self, max_cores: usize, max_subcores: usize) -> Result<(), CoreIrError> {
        if self.num_cores > max_cores {
            return Err(value_error(format!(
                "Mesh has {} cores, but the current TPU chip has only {max_cores} SparseCores",
                self.num_cores
            )));
        }
        if self.num_subcores > max_subcores {
            return Err(value_error(format!(
                "Mesh has {} subcores, but the current TPU chip has only {max_subcores} subcores",
                self.num_subcores
            )));
        }
        Ok(())
    }
}
