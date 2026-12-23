//! Source translation of `jax/_src/pallas/mosaic/sc_core.py`
//! (`ScalarSubcoreMesh` and `VectorSubcoreMesh` validation & compatibility).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

fn value_error(msg: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, msg))
}

fn overflow_error(msg: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::OverflowError, msg))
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

use crate::_src::core::{AbstractValueRef, ShapedArray};
use crate::_src::dtypes::DType;
use crate::_src::pallas::mosaic::core::{
    GridDimensionSemantics, MemorySpace, MemorySpaceValue, TensorCoreMesh,
};
use crate::_src::tpu_info::SparseCoreInfo;

fn runtime_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::RuntimeError, message))
}

/// Source `get_sparse_core_info`: the sparse-core descriptor of the device.
pub fn get_sparse_core_info(
    info: Option<&SparseCoreInfo>,
) -> Result<SparseCoreInfo, CoreIrError> {
    info.cloned()
        .ok_or_else(|| runtime_error("The current TPU does not have SparseCores"))
}

/// Source `supported_shapes`: SparseCore array shapes for `dtype`.
pub fn supported_shapes(
    dtype: DType,
    num_lanes: usize,
) -> Result<Vec<Vec<usize>>, CoreIrError> {
    let bitwidth = usize::from(
        crate::_src::dtypes::itemsize_bits(dtype)
            .map_err(|err| runtime_error(err.to_string()))?,
    );
    let itemsize = (bitwidth / 8).max(1);
    if itemsize > 4 {
        return Err(value_error(format!("Unsupported dtype: {dtype}")));
    }
    let packing_factor = 4 / itemsize;
    if packing_factor == 1 {
        return Ok(vec![vec![num_lanes]]);
    }
    let packed_lanes = num_lanes
        .checked_mul(packing_factor)
        .ok_or_else(|| overflow_error("SparseCore shape exceeds host limits"))?;
    Ok(vec![
        vec![packed_lanes],
        vec![packing_factor, num_lanes],
    ])
}

/// Source `Indices`: gather/scatter indices with an optional ignored value.
#[derive(Clone, Debug)]
pub struct Indices {
    /// The index values.
    pub values: AbstractValueRef,
    /// Indices equal to this value are ignored.
    pub ignored_value: Option<i64>,
}

impl PartialEq for Indices {
    fn eq(&self, other: &Self) -> bool {
        self.values.ptr_eq(&other.values) && self.ignored_value == other.ignored_value
    }
}

impl Indices {
    /// Source `pretty_print` (the values render through the caller's printer).
    pub fn pretty_print(&self, values: &str) -> String {
        match self.ignored_value {
            None => values.to_owned(),
            Some(ignored) => format!("{values}~{ignored}"),
        }
    }
}

/// Source `SharedMemRefSliceTransform`: slices a `VMEM_SHARED` ref along its
/// minor dimension into subcore `VMEM`.
#[derive(Clone, Debug, Default)]
pub struct SharedMemRefSliceTransform;

impl SharedMemRefSliceTransform {
    fn num_subcores(info: Option<&SparseCoreInfo>) -> Result<usize, CoreIrError> {
        Ok(get_sparse_core_info(info)?.num_subcores)
    }
}

impl crate::_src::state::types::Transform for SharedMemRefSliceTransform {
    fn pretty_print(
        &self,
        _context: &crate::_src::core::JaxprPpContext,
    ) -> crate::_src::pretty_printer::Doc {
        crate::_src::pretty_printer::text("{shared_memref_slice}", None, None, None)
    }

    fn transform_type(&self, x: &AbstractValueRef) -> Result<AbstractValueRef, CoreIrError> {
        let Some(comparison) = x.comparison() else {
            // Provider boundary: ref avals are opaque to the port's comparison
            // data, so the source's AbstractRef branch is unreachable here.
            return Err(CoreIrError::UnsupportedProvider {
                operation: "SharedMemRefSliceTransform.transform_type on a ref aval",
            });
        };
        if comparison.shape.is_empty() {
            return Err(value_error(
                "Cannot slice subcore VMEM from a 0D VMEM_SHARED reference.",
            ));
        }
        let num_subcores = Self::num_subcores(None)?;
        let last: usize = comparison
            .shape
            .last()
            .expect("checked non-empty shape")
            .try_into()
            .map_err(|_| value_error("negative VMEM_SHARED dimension"))?;
        if last % num_subcores != 0 {
            return Err(value_error(format!(
                "VMEM_SHARED last dimension ({last}) must be divisible by the total number of physical subcores, including inactive ones ({num_subcores})."
            )));
        }
        let mut shape = comparison.shape.clone();
        let last_index = shape.len() - 1;
        shape[last_index] = num_bigint::BigInt::from(last / num_subcores);
        Ok(AbstractValueRef::new(ShapedArray::new(
            shape,
            comparison.dtype,
            comparison.weak_type,
        )))
    }
}

/// The mesh variants that participate in `check_is_compatible_with`.
#[derive(Clone, Copy, Debug)]
pub enum MeshKind<'a> {
    /// A scalar-subcore mesh.
    Scalar(&'a ScalarSubcoreMesh),
    /// A vector-subcore mesh.
    Vector(&'a VectorSubcoreMesh),
    /// A TensorCore mesh.
    TensorCore(&'a TensorCoreMesh),
    /// Any other mesh.
    Other,
}

impl ScalarSubcoreMesh {
    /// Source `core_type`.
    pub const fn core_type(&self) -> crate::_src::pallas::mosaic::core::CoreType {
        crate::_src::pallas::mosaic::core::CoreType::ScScalarSubcore
    }

    /// Source `default_memory_space`.
    pub fn default_memory_space(&self) -> MemorySpaceValue {
        MemorySpaceValue::Mosaic(MemorySpace::Hbm)
    }

    /// Source `shape`.
    pub fn shape(&self) -> Vec<(String, usize)> {
        vec![(self.axis_name.clone(), self.num_cores)]
    }

    /// Source `size`.
    pub const fn size(&self) -> usize {
        self.num_cores
    }

    /// Source `dimension_semantics`.
    pub fn dimension_semantics(&self) -> Vec<GridDimensionSemantics> {
        vec![GridDimensionSemantics::CoreParallel]
    }

    /// Source `discharges_effect`.
    pub const fn discharges_effect(&self) -> bool {
        false
    }

    /// Source `supported_memory_spaces`.
    pub fn supported_memory_spaces(&self) -> Vec<MemorySpaceValue> {
        vec![
            MemorySpaceValue::Mosaic(MemorySpace::VmemShared),
            MemorySpaceValue::Mosaic(MemorySpace::Smem),
            MemorySpaceValue::Mosaic(MemorySpace::Semaphore),
        ]
    }

    /// Source `check_is_compatible_with`.
    pub fn check_is_compatible_with(
        &self,
        other: MeshKind<'_>,
    ) -> Result<bool, CoreIrError> {
        match other {
            MeshKind::Scalar(_) => Err(value_error(
                "You can't use two different ScalarSubcoreMeshes.",
            )),
            MeshKind::Vector(other) => {
                if self.axis_name == other.core_axis_name && self.num_cores == other.num_cores {
                    Ok(true)
                } else {
                    Err(value_error(format!(
                        "{self:?} should have the same core axis name and number of cores as the VectorSubcoreMesh {other:?}."
                    )))
                }
            }
            MeshKind::TensorCore(other) => {
                if self.axis_name == other.axis_name {
                    Err(value_error(format!(
                        "{self:?} should have a different axis name from the TensorCoreMesh {other:?}."
                    )))
                } else {
                    Ok(true)
                }
            }
            MeshKind::Other => Err(value_error(format!(
                "Mesh {self:?} is not compatible with another mesh."
            ))),
        }
    }
}

impl VectorSubcoreMesh {
    /// Source `core_type`.
    pub const fn core_type(&self) -> crate::_src::pallas::mosaic::core::CoreType {
        crate::_src::pallas::mosaic::core::CoreType::ScVectorSubcore
    }

    /// Source `default_memory_space`.
    pub fn default_memory_space(&self) -> MemorySpaceValue {
        MemorySpaceValue::Mosaic(MemorySpace::Hbm)
    }

    /// Source `shape`.
    pub fn shape(&self) -> Vec<(String, usize)> {
        vec![
            (self.core_axis_name.clone(), self.num_cores),
            (self.subcore_axis_name.clone(), self.num_subcores),
        ]
    }

    /// Source `size`.
    pub const fn size(&self) -> usize {
        self.num_cores * self.num_subcores
    }

    /// Source `dimension_semantics`.
    pub fn dimension_semantics(&self) -> Vec<GridDimensionSemantics> {
        vec![
            GridDimensionSemantics::CoreParallel,
            GridDimensionSemantics::SubcoreParallel,
        ]
    }

    /// Source `discharges_effect`.
    pub const fn discharges_effect(&self) -> bool {
        false
    }

    /// Source `supported_memory_spaces`.
    pub fn supported_memory_spaces(&self) -> Vec<MemorySpaceValue> {
        vec![
            MemorySpaceValue::Mosaic(MemorySpace::Vmem),
            MemorySpaceValue::Mosaic(MemorySpace::VmemShared),
            MemorySpaceValue::Mosaic(MemorySpace::Smem),
            MemorySpaceValue::Mosaic(MemorySpace::Semaphore),
        ]
    }

    /// Source `check_is_compatible_with`.
    pub fn check_is_compatible_with(
        &self,
        other: MeshKind<'_>,
    ) -> Result<bool, CoreIrError> {
        match other {
            MeshKind::Vector(_) => Err(value_error(
                "You can't use two different VectorSubcoreMeshes.",
            )),
            MeshKind::Scalar(other) => {
                if other.axis_name == self.core_axis_name && other.num_cores == self.num_cores {
                    Ok(true)
                } else {
                    Err(value_error(format!(
                        "{self:?} should have the same core axis name and number of cores as the ScalarSubcoreMesh {other:?}."
                    )))
                }
            }
            MeshKind::TensorCore(other) => {
                if self.core_axis_name == other.axis_name {
                    return Err(value_error(format!(
                        "{self:?} should have a different axis name from the TensorCoreMesh {other:?}."
                    )));
                }
                if self.subcore_axis_name == other.axis_name {
                    return Err(value_error(format!(
                        "{self:?} should have a different subcore axis name from the TensorCoreMesh {other:?}."
                    )));
                }
                Ok(true)
            }
            MeshKind::Other => Err(value_error(format!(
                "Mesh {self:?} is not compatible with another mesh."
            ))),
        }
    }
}
