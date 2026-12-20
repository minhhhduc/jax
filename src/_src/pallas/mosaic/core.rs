//! Source translation of `jax/_src/pallas/mosaic/core.py`
//! (`CoreType`, `GridDimensionSemantics`, `SideEffectType`).

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CoreType {
    Tc,
    ScScalarSubcore,
    ScVectorSubcore,
}

impl CoreType {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Tc => "tc",
            Self::ScScalarSubcore => "sc_scalar_subcore",
            Self::ScVectorSubcore => "sc_vector_subcore",
        }
    }
}

impl std::fmt::Display for CoreType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GridDimensionSemantics {
    Parallel,
    CoreParallel,
    SubcoreParallel,
    Arbitrary,
}

impl GridDimensionSemantics {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Parallel => "parallel",
            Self::CoreParallel => "core_parallel",
            Self::SubcoreParallel => "subcore_parallel",
            Self::Arbitrary => "arbitrary",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SideEffectType {
    Pure,
    DataflowSideEffecting,
    SideEffecting,
}

impl SideEffectType {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pure => "pure",
            Self::DataflowSideEffecting => "dataflow_side_effecting",
            Self::SideEffecting => "side_effecting",
        }
    }
}

// ---------------------------------------------------------------------------
// Memory spaces, accumulators and semaphores
// ---------------------------------------------------------------------------


use crate::_src::core::{
    AbstractValueRef, CoreIrError, CoreIrValue, JaxprPpContext, ShapedArray, SourceError,
    SourceErrorClass,
};
use crate::_src::dtypes::DType;
use crate::_src::pallas::core as pallas_core;
use crate::_src::pretty_printer::{self as pp, Doc};
use crate::_src::state::types::Transform;
use crate::_src::tpu_info::TpuInfo;

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

/// Source `mosaic.core.MemorySpace`: TPU memory spaces.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MemorySpace {
    /// Vector memory.
    Vmem,
    /// Shared vector memory.
    VmemShared,
    /// Scalar memory.
    Smem,
    /// Capacity memory.
    Cmem,
    /// Semaphore memory.
    Semaphore,
    /// Host memory.
    Hbm,
}

impl MemorySpace {
    /// Source `MemorySpace.value`.
    pub const fn value(self) -> &'static str {
        match self {
            Self::Vmem => "vmem",
            Self::VmemShared => "vmem_shared",
            Self::Smem => "smem",
            Self::Cmem => "cmem",
            Self::Semaphore => "semaphore_mem",
            Self::Hbm => "hbm",
        }
    }

    /// Source `MemorySpace.memory_kind`.
    pub fn memory_kind(self) -> &'static str {
        "device"
    }

    /// Source `MemorySpace.from_type`.
    pub fn from_type(self, inner_aval: AbstractValueRef) -> pallas_core::MemoryRef<MemorySpace> {
        pallas_core::MemoryRef::new(inner_aval, Some(self))
    }

    /// Source `MemorySpace.__call__`: a ref over a `ShapedArray`.
    pub fn array(self, shape: &[usize], dtype: DType) -> pallas_core::MemoryRef<MemorySpace> {
        self.from_type(AbstractValueRef::new(ShapedArray::new(
            shape
                .iter()
                .map(|&dim| num_bigint::BigInt::from(dim))
                .collect(),
            dtype,
            false,
        )))
    }
}

impl std::fmt::Display for MemorySpace {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.value())
    }
}

/// The array aval of a Mosaic `MemoryRef`.
///
/// Port limitation: the core `ShapedArray` carries the core device memory
/// space; the TPU space stays on the `MemoryRef`.
pub fn memory_ref_array_aval(
    reference: &pallas_core::MemoryRef<MemorySpace>,
) -> Result<AbstractValueRef, CoreIrError> {
    let comparison = reference
        .inner_aval()
        .comparison()
        .ok_or_else(|| value_error("Mosaic MemoryRef requires a shaped aval"))?;
    Ok(AbstractValueRef::new(ShapedArray::new_with(
        comparison.shape,
        comparison.dtype,
        comparison.weak_type,
        comparison.sharding,
        comparison.manual_axis_type,
        crate::_src::core::MemorySpace::Device,
        comparison.layout,
    )))
}

/// Source `check_accumulator_ref`: validate an accumulator ref type.
pub fn check_accumulator_ref(
    shape: &[usize],
    dtype: DType,
    mxu_id: usize,
    info: &TpuInfo,
) -> Result<(), CoreIrError> {
    if shape.len() < 2 {
        return Err(value_error(format!(
            "Acc ref must be at least 2D, got shape ({})",
            shape
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        )));
    }
    if !matches!(dtype, DType::Float32 | DType::Int32) {
        return Err(value_error(format!(
            "Acc ref dtype must be float32 or int32, got {}",
            crate::_src::lax::utils::dtype_to_string(dtype)
        )));
    }
    if info.num_accumulators == 0 {
        return Err(value_error(format!(
            "Accumulators are not available on TPU {}",
            info.chip_version.as_str()
        )));
    }
    if mxu_id >= info.num_mxus {
        return Err(value_error(format!(
            "mxu_id must be in [0, {}), got mxu_id={mxu_id}",
            info.num_mxus
        )));
    }
    let n = shape[shape.len() - 1];
    if n != info.mxu_column_size {
        return Err(value_error(format!(
            "The minor dimension size of an accumulator ref must be {} but got {n}",
            info.mxu_column_size
        )));
    }
    let m: usize = shape[..shape.len() - 1].iter().product();
    if m == 0 || !m.is_multiple_of(info.num_sublanes) {
        return Err(value_error(format!(
            "The product of the major dimensions must be a multiple of {}, but got {m}",
            info.num_sublanes
        )));
    }
    Ok(())
}

/// Source `AccMemorySpace`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AccMemorySpace {
    /// The matrix unit that owns the accumulator.
    pub mxu_id: usize,
}

impl AccMemorySpace {
    /// Source `AccMemorySpace.__call__`: validate then build the ref type.
    pub fn array(
        self,
        shape: &[usize],
        dtype: DType,
        info: &TpuInfo,
    ) -> Result<pallas_core::MemoryRef<MemorySpace>, CoreIrError> {
        check_accumulator_ref(shape, dtype, self.mxu_id, info)?;
        // `AccMemorySpace` is not a `MemorySpace`; model the ref over `SEMAPHORE`
        // would be wrong, so the accumulator space is recorded through the
        // generic `MemoryRef` parameter using the `MemorySpace::Cmem` slot.
        Ok(pallas_core::MemoryRef::new(
            AbstractValueRef::new(ShapedArray::new(
                shape
                    .iter()
                    .map(|&dim| num_bigint::BigInt::from(dim))
                    .collect(),
                dtype,
                false,
            )),
            Some(MemorySpace::Cmem),
        ))
    }
}

impl std::fmt::Display for AccMemorySpace {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "ACC(mxu_id={})", self.mxu_id)
    }
}

/// Source `dma_semaphore` / `DMASemaphore`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct DMASemaphore;

impl pallas_core::AbstractSemaphoreTyRules for DMASemaphore {}

impl DMASemaphore {
    /// Source `DMASemaphore.name`.
    pub const NAME: &'static str = "dma_sem";
}

/// Source `SemaphoreType`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SemaphoreType {
    /// The regular semaphore.
    Regular,
    /// The DMA semaphore.
    Dma,
    /// The barrier semaphore.
    Barrier,
}

/// The semaphore dtype identified by a [`SemaphoreType`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SemaphoreDType {
    /// `pallas_core.Semaphore`.
    Regular,
    /// `DMASemaphore`.
    Dma,
    /// `pallas_core.BarrierSemaphore`.
    Barrier,
}

impl SemaphoreType {
    /// Source `SemaphoreType.dtype`.
    pub fn dtype(self) -> SemaphoreDType {
        match self {
            Self::Regular => SemaphoreDType::Regular,
            Self::Dma => SemaphoreDType::Dma,
            Self::Barrier => SemaphoreDType::Barrier,
        }
    }

    /// Source `SemaphoreType.__call__`: a semaphore-memory ref.
    pub fn array(self, shape: &[usize]) -> pallas_core::MemoryRef<MemorySpace> {
        pallas_core::MemoryRef::new(
            AbstractValueRef::new(ShapedArray::new(
                shape
                    .iter()
                    .map(|&dim| num_bigint::BigInt::from(dim))
                    .collect(),
                pallas_core::SEMAPHORE_INTERPRET_DTYPE,
                false,
            )),
            Some(MemorySpace::Semaphore),
        )
    }

    /// Source `SemaphoreType.get_array_aval`: the scalar array type.
    pub fn get_array_aval(self) -> Result<AbstractValueRef, CoreIrError> {
        memory_ref_array_aval(&self.array(&[]))
    }
}

// ---------------------------------------------------------------------------
// Access assumptions
// ---------------------------------------------------------------------------

/// Source `AccessAssumption`: Mosaic reference access assumptions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct AccessAssumption {
    /// The reference is never stored to.
    pub no_store: bool,
    /// No bank conflicts.
    pub no_bank_conflict: bool,
    /// No RAW hazards.
    pub no_hazard: bool,
    /// No RAW hazards and no dependencies.
    pub no_hazard_no_deps: bool,
}

impl AccessAssumption {
    /// Source `AccessAssumption.__post_init__` validation.
    pub fn new(
        no_store: bool,
        no_bank_conflict: bool,
        no_hazard: bool,
        no_hazard_no_deps: bool,
    ) -> Result<Self, CoreIrError> {
        let has_hazard = no_hazard || no_hazard_no_deps;
        if no_store && has_hazard {
            return Err(value_error(
                "AccessAssumption contradiction: reference is marked 'no_store' yet also \
                 specifies RAW hazard flags ('no_hazard' or 'no_hazard_no_deps'). No-store \
                 memory slices cannot be written to.",
            ));
        }
        if no_hazard && no_hazard_no_deps {
            return Err(value_error(
                "AccessAssumption redundancy: reference specifies both 'no_hazard' and \
                 'no_hazard_no_deps'. 'no_hazard_no_deps' strictly subsumes 'no_hazard'.",
            ));
        }
        Ok(Self {
            no_store,
            no_bank_conflict,
            no_hazard,
            no_hazard_no_deps,
        })
    }

    /// Source `AccessAssumption.union`.
    pub fn union(self, other: Self) -> Self {
        Self {
            no_store: self.no_store || other.no_store,
            no_bank_conflict: self.no_bank_conflict || other.no_bank_conflict,
            no_hazard: self.no_hazard || other.no_hazard,
            no_hazard_no_deps: self.no_hazard_no_deps || other.no_hazard_no_deps,
        }
    }
}

impl std::fmt::Display for AccessAssumption {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "AccessAssumption(no_store={}, no_bank_conflict={}, no_hazard={}, \
             no_hazard_no_deps={})",
            self.no_store, self.no_bank_conflict, self.no_hazard, self.no_hazard_no_deps
        )
    }
}

/// Source `AccessAssumptionTransform`: attach assumptions to a ref.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AccessAssumptionTransform {
    /// The attached assumption.
    pub assumption: AccessAssumption,
}

impl Transform for AccessAssumptionTransform {
    fn transform_type(&self, x: &AbstractValueRef) -> Result<AbstractValueRef, CoreIrError> {
        Ok(x.clone())
    }

    fn transform_array(&self, x: CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
        Ok(x)
    }

    fn undo(&self, _x: &AbstractValueRef) -> Result<Box<dyn Transform>, CoreIrError> {
        Ok(Box::new(*self))
    }

    fn pretty_print(&self, _context: &JaxprPpContext) -> Doc {
        pp::text(format!("{{annotate({})}}", self.assumption), None, None, None)
    }
}

// ---------------------------------------------------------------------------
// Memory space conversion
// ---------------------------------------------------------------------------

/// A memory space value as accepted by the TPU conversion helpers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MemorySpaceValue {
    /// No memory space.
    None,
    /// A Pallas core memory space.
    Pallas(pallas_core::MemorySpace),
    /// An aval memory space.
    Aval(crate::_src::core::MemorySpace),
    /// A memory space tied to a mesh core type.
    CoreWrapped {
        /// The inner value.
        memory_space: Box<MemorySpaceValue>,
        /// The mesh core type (absent when the caller cannot report it).
        mesh_core_type: Option<CoreType>,
    },
    /// An accumulator memory space.
    Acc(AccMemorySpace),
    /// A Mosaic memory space.
    Mosaic(MemorySpace),
}

/// Source `memory_space_to_tpu_memory_space`.
pub fn memory_space_to_tpu_memory_space(
    memory_space: &MemorySpaceValue,
    core_type: CoreType,
) -> Result<MemorySpaceValue, CoreIrError> {
    use pallas_core::MemorySpace as Pallas;
    match memory_space {
        MemorySpaceValue::None => Ok(match core_type {
            CoreType::Tc => MemorySpaceValue::Pallas(Pallas::Any),
            CoreType::ScScalarSubcore | CoreType::ScVectorSubcore => {
                MemorySpaceValue::Mosaic(MemorySpace::Hbm)
            }
        }),
        MemorySpaceValue::Pallas(Pallas::Default) => Ok(match core_type {
            CoreType::Tc | CoreType::ScVectorSubcore => MemorySpaceValue::Mosaic(MemorySpace::Vmem),
            CoreType::ScScalarSubcore => MemorySpaceValue::Mosaic(MemorySpace::Smem),
        }),
        MemorySpaceValue::Pallas(Pallas::Any)
        | MemorySpaceValue::Aval(crate::_src::core::MemorySpace::Host) => Ok(memory_space.clone()),
        MemorySpaceValue::Pallas(
            Pallas::Error | Pallas::Index | Pallas::Key,
        ) => Ok(MemorySpaceValue::Mosaic(MemorySpace::Smem)),
        MemorySpaceValue::CoreWrapped {
            memory_space: inner,
            mesh_core_type,
        } => {
            if *mesh_core_type == Some(core_type) {
                Ok((**inner).clone())
            } else {
                Ok(memory_space.clone())
            }
        }
        MemorySpaceValue::Acc(acc) => Ok(MemorySpaceValue::Acc(*acc)),
        MemorySpaceValue::Mosaic(space) => Ok(MemorySpaceValue::Mosaic(*space)),
        other => Err(value_error(format!("Invalid memory space: {other:?}"))),
    }
}

/// Source `unwrap_core_memory_space`.
pub fn unwrap_core_memory_space(memory_space: MemorySpaceValue) -> MemorySpaceValue {
    match memory_space {
        MemorySpaceValue::CoreWrapped { memory_space, .. } => *memory_space,
        other => other,
    }
}

/// Source `TensorCoreMesh`: a mesh of TensorCores.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorCoreMesh {
    /// The mesh axis name.
    pub axis_name: String,
    /// The number of TensorCores.
    pub num_cores: usize,
}

impl TensorCoreMesh {
    /// Source `core_type`.
    pub const fn core_type(&self) -> CoreType {
        CoreType::Tc
    }

    /// Source `default_memory_space` (`pallas_core.MemorySpace.ANY`).
    pub fn default_memory_space(&self) -> MemorySpaceValue {
        MemorySpaceValue::Pallas(pallas_core::MemorySpace::Any)
    }

    /// Source `shape`.
    pub fn shape(&self) -> Vec<(String, usize)> {
        vec![(self.axis_name.clone(), self.num_cores)]
    }

    /// Source `dimension_semantics`.
    pub fn dimension_semantics(&self) -> Vec<GridDimensionSemantics> {
        vec![GridDimensionSemantics::Parallel]
    }

    /// Source `discharges_effect`.
    pub const fn discharges_effect(&self) -> bool {
        false
    }

    /// Source `supported_memory_spaces`.
    pub fn supported_memory_spaces(&self) -> Vec<MemorySpaceValue> {
        vec![
            MemorySpaceValue::Mosaic(MemorySpace::Vmem),
            MemorySpaceValue::Mosaic(MemorySpace::Smem),
            MemorySpaceValue::Mosaic(MemorySpace::Cmem),
            MemorySpaceValue::Mosaic(MemorySpace::Semaphore),
        ]
    }

    /// Source `check_is_compatible_with` for another TensorCore mesh.
    pub fn check_is_compatible_with(
        &self,
        other: &TensorCoreMesh,
    ) -> Result<bool, CoreIrError> {
        if self != other {
            return Err(value_error("You can't use two different TensorCoreMeshes."));
        }
        Ok(true)
    }
}
