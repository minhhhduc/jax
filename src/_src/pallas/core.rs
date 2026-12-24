//! Port of `jax/_src/pallas/core.py`: the Pallas data model.
//!
//! Scope: grid/semaphore metadata, `RevisitMode`/`Buffered`, memory spaces and
//! `MemoryRef`, the `Mesh` provider trait, the grid tracing environment, the
//! block-dimension model with its shape helpers, `BlockSpec`/`NoBlockSpec`,
//! the backend lowering-rule registry and `CostEstimate`.
//!
//! Provider boundaries kept explicit:
//! - `BlockSpec::to_block_mapping`, `BlockMapping`, `GridMapping`,
//!   `GridSpec`/`get_grid_mapping`, `core_map`, `lower_as_mlir` and
//!   `_convert_out_shape_to_aval` need the unported jaxpr-tracing and export
//!   layers; they are not represented here yet.
//! - `MemoryRef::get_array_aval` attaches the core `Device`/`Host`/`Any`
//!   memory space to the returned aval; the Pallas-specific spaces
//!   (`ERROR`/`INDEX`/`KEY`, backend spaces) stay on the `MemoryRef` because
//!   `core::ShapedArray` has no slot for them.
//! - `debug_check` cannot record a checkify error without the unported
//!   `checkify.debug_check` primitive; an enabled failing check reports that
//!   boundary instead of silently succeeding.

use std::any::{Any, TypeId};
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, RwLock};

use crate::_src::core::{
    AbstractValueRef, CoreIrError, CoreIrValue, Jaxpr, ShapedArray, SourceError, SourceErrorClass,
};
use crate::_src::dtypes::DType;
use crate::_src::effects::{self, EffectValue};
use crate::_src::state::types::AbstractRef;

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn overflow_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::OverflowError, message))
}

fn type_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::TypeError, message))
}

fn not_implemented(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::NotImplementedError, message))
}

/// Source `DynamicGridDim`: a grid dimension whose size is known only at run
/// time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct DynamicGridDim;

/// Source `dynamic_grid_dim`.
pub const DYNAMIC_GRID_DIM: DynamicGridDim = DynamicGridDim;

impl std::fmt::Display for DynamicGridDim {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("DynamicGridDim")
    }
}

/// One element of `GridMappingGrid`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GridMappingDim {
    /// A statically known grid dimension.
    Static(usize),
    /// `dynamic_grid_dim`.
    Dynamic(DynamicGridDim),
}

impl std::fmt::Display for GridMappingDim {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Static(size) => write!(formatter, "{size}"),
            Self::Dynamic(dim) => write!(formatter, "{dim}"),
        }
    }
}

/// Source `StaticGrid`.
pub type StaticGrid = Vec<usize>;
/// Source `GridMappingGrid`.
pub type GridMappingGrid = Vec<GridMappingDim>;
/// Source `OriginStr`.
pub type OriginStr = String;

// ---------------------------------------------------------------------------
// Semaphore dtypes
// ---------------------------------------------------------------------------

/// Source `SEMAPHORE_INTERPRET_DTYPE` (`jnp.int16`).
pub const SEMAPHORE_INTERPRET_DTYPE: DType = DType::Int16;
/// Source `SEMAPHORE_MAX_VALUE` (`jnp.iinfo(SEMAPHORE_INTERPRET_DTYPE).max`).
pub const SEMAPHORE_MAX_VALUE: i32 = i16::MAX as i32;

/// The abstract semaphore dtype rules (source `AbstractSemaphoreTyRules`).
pub trait AbstractSemaphoreTyRules {
    /// Whether conversions into the semaphore dtype are allowed.
    const ALLOW_CONVERSION: bool = true;

    /// Source `pallas_interpret_element_aval`: `int16` scalar.
    fn pallas_interpret_element_aval() -> Vec<usize> {
        Vec::new()
    }

    /// Source `physical_element_aval`: `int32` scalar.
    fn physical_element_aval() -> Vec<usize> {
        Vec::new()
    }
}

/// Source `Semaphore` (`semaphore` extended dtype).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Semaphore;

impl AbstractSemaphoreTyRules for Semaphore {}

impl Semaphore {
    /// Source `Semaphore.name`.
    pub const NAME: &'static str = "semaphore";
    /// Type rules attached to the dtype.
    pub const ALLOW_CONVERSION: bool = true;
}

/// Source `BarrierSemaphore` (`barrier_semaphore` extended dtype).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct BarrierSemaphore;

impl AbstractSemaphoreTyRules for BarrierSemaphore {}

impl BarrierSemaphore {
    /// Source `BarrierSemaphore.name`.
    pub const NAME: &'static str = "barrier_semaphore";
    /// Type rules attached to the dtype.
    pub const ALLOW_CONVERSION: bool = true;
}

// ---------------------------------------------------------------------------
// Compiler params and lowering-rule registry
// ---------------------------------------------------------------------------

/// Source `CompilerParams` protocol: every compiler-params class is a
/// dataclass. Rust implementors are plain marker types.
pub trait CompilerParams: Any + Send + Sync {}

type LoweringRule = Arc<dyn Any + Send + Sync>;

static BACKEND_LOWERING_RULES: LazyLock<RwLock<HashMap<TypeId, (LoweringRule, String)>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));

/// Source `register_lowering_rule`: keyed by the compiler-params class.
pub fn register_lowering_rule<P: 'static>(rule: impl Any + Send + Sync, platform: &str) {
    BACKEND_LOWERING_RULES
        .write()
        .expect("pallas lowering-rule lock poisoned")
        .insert(TypeId::of::<P>(), (Arc::new(rule), platform.to_owned()));
}

/// Source `get_lowering_rule`: `None` when unregistered, a platform mismatch
/// raises, otherwise the registered rule.
pub fn get_lowering_rule<P: 'static>(
    expected_platform: &str,
) -> Result<Option<LoweringRule>, CoreIrError> {
    let entry = BACKEND_LOWERING_RULES
        .read()
        .expect("pallas lowering-rule lock poisoned")
        .get(&TypeId::of::<P>())
        .cloned();
    let Some((rule, platform)) = entry else {
        return Ok(None);
    };
    if platform != expected_platform {
        return Err(value_error(format!(
            "Compiler params for platform {platform} cannot be used for {expected_platform} \
             lowering."
        )));
    }
    Ok(Some(rule))
}

// ---------------------------------------------------------------------------
// Debug flags
// ---------------------------------------------------------------------------

static DEBUG_CHECKS: AtomicBool = AtomicBool::new(false);
static POISON_BUFFERS: AtomicBool = AtomicBool::new(false);

/// Source `jax_pallas_enable_debug_checks`.
pub fn set_debug_checks(enabled: bool) {
    DEBUG_CHECKS.store(enabled, Ordering::Relaxed);
}

/// Source `debug_checks_enabled`.
pub fn debug_checks_enabled() -> bool {
    DEBUG_CHECKS.load(Ordering::Relaxed)
}

/// Source `jax_pallas_poison_buffers`.
pub fn set_poison_buffers(enabled: bool) {
    POISON_BUFFERS.store(enabled, Ordering::Relaxed);
}

/// Source `poison_buffers_enabled`.
pub fn poison_buffers_enabled() -> bool {
    POISON_BUFFERS.load(Ordering::Relaxed)
}

/// Source `debug_check`: no-op unless debug checks are enabled.
///
/// Provider boundary: the source records the failure through
/// `checkify.debug_check`, whose primitive is not translated yet, so an
/// enabled failing check reports that boundary.
pub fn debug_check(condition: bool, message: &str) -> Result<(), CoreIrError> {
    if !debug_checks_enabled() || condition {
        return Ok(());
    }
    Err(not_implemented(format!(
        "checkify.debug_check is not translated; pallas debug check failed: {message}"
    )))
}

// ---------------------------------------------------------------------------
// Revisit mode and buffering
// ---------------------------------------------------------------------------

/// Source `RevisitMode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RevisitMode {
    /// Immediate revisiting only.
    Immediate,
    /// Arbitrary revisiting (extra DMAs).
    Any,
}

impl RevisitMode {
    /// The source enum value string.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Immediate => "immediate",
            Self::Any => "any",
        }
    }
}

/// Source `Buffered.buffer_count`: an int or an `(in, out)` pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BufferCount {
    /// A single buffer count (outputs buffer at 1).
    Single(usize),
    /// Separate input/output buffer counts.
    Pair(usize, usize),
}

impl BufferCount {
    fn input_count(self) -> usize {
        match self {
            Self::Single(count) => count,
            Self::Pair(inputs, _) => inputs,
        }
    }
}

/// Source `Buffered`: how a block is buffered for a pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Buffered {
    /// Number of buffers (or separate input/output counts).
    pub buffer_count: BufferCount,
    /// Whether to use lookahead on the buffer.
    pub use_lookahead: bool,
    /// Revisit policy for output blocks.
    pub revisit: Option<RevisitMode>,
    /// Slots pre-populated before entering the pipeline.
    pub prefetched_count: usize,
}

impl Buffered {
    /// Source `Buffered.__post_init__`: lookahead needs at least two input
    /// buffers.
    pub fn new(
        buffer_count: BufferCount,
        use_lookahead: bool,
        revisit: Option<RevisitMode>,
        prefetched_count: usize,
    ) -> Result<Self, CoreIrError> {
        if use_lookahead {
            let input_count = buffer_count.input_count();
            if input_count < 2 {
                return Err(value_error(format!(
                    "use_lookahead=True requires input buffer_count >= 2, got buffer_count={}.",
                    match buffer_count {
                        BufferCount::Single(count) => count.to_string(),
                        BufferCount::Pair(inputs, outputs) => format!("({inputs},{outputs})"),
                    }
                )));
            }
        }
        Ok(Self {
            buffer_count,
            use_lookahead,
            revisit,
            prefetched_count,
        })
    }

    /// Convenience constructor with the source defaults.
    pub fn with_count(buffer_count: BufferCount) -> Result<Self, CoreIrError> {
        Self::new(buffer_count, false, None, 0)
    }
}

// ---------------------------------------------------------------------------
// Memory spaces and refs
// ---------------------------------------------------------------------------

/// Source `MemorySpace`: logical, device-agnostic memory spaces.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MemorySpace {
    /// Unrestricted memory space (usually HBM).
    Any,
    /// Default memory space (decided by the backend).
    Default,
    /// Memory space for checkify errors.
    Error,
    /// Memory space for scalar prefetch arguments.
    Index,
    /// Memory space for PRNG keys.
    Key,
}

impl MemorySpace {
    /// Source `MemorySpace.value`.
    pub const fn value(self) -> &'static str {
        match self {
            Self::Any => "any",
            Self::Default => "default",
            Self::Error => "error",
            Self::Index => "index",
            Self::Key => "key",
        }
    }

    /// Source `MemorySpace.memory_kind`.
    pub fn memory_kind(self) -> &'static str {
        "device"
    }

    /// The core aval memory space used when this space is attached to an aval.
    pub fn to_core(self) -> crate::_src::core::MemorySpace {
        match self {
            Self::Any => crate::_src::core::MemorySpace::Any,
            _ => crate::_src::core::MemorySpace::Device,
        }
    }

    /// Source `MemorySpace.from_type`.
    pub fn from_type(self, inner_aval: AbstractValueRef) -> MemoryRef {
        MemoryRef::new(inner_aval, Some(self))
    }

    /// Source `MemorySpace.__call__`: a `MemoryRef` over a `ShapedArray`.
    pub fn array(self, shape: &[usize], dtype: DType) -> MemoryRef {
        self.from_type(AbstractValueRef::new(ShapedArray::new(
            shape.iter().map(|&dim| num_bigint::BigInt::from(dim)).collect(),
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

/// Source `MemoryRef`: like `ShapeDtypeStruct` but with a memory space.
///
/// The type parameter mirrors the source's `Any` memory-space slot so backend
/// spaces (for example mosaic `VMEM`) can carry their own type.
#[derive(Clone, Debug)]
pub struct MemoryRef<S = MemorySpace> {
    inner_aval: AbstractValueRef,
    memory_space: Option<S>,
}

fn option_value_eq(left: &Option<CoreIrValue>, right: &Option<CoreIrValue>) -> bool {
    match (left, right) {
        (None, None) => true,
        (Some(left), Some(right)) => Arc::ptr_eq(left, right),
        _ => false,
    }
}

/// Structural aval equality, matching the source dataclass comparisons.
fn aval_eq(left: &AbstractValueRef, right: &AbstractValueRef) -> bool {
    match (left.comparison(), right.comparison()) {
        (Some(left), Some(right)) => {
            left.shape == right.shape
                && left.dtype == right.dtype
                && left.weak_type == right.weak_type
                && left.memory_space == right.memory_space
                && option_value_eq(&left.sharding, &right.sharding)
                && option_value_eq(&left.manual_axis_type, &right.manual_axis_type)
                && option_value_eq(&left.layout, &right.layout)
        }
        _ => left.ptr_eq(right),
    }
}

impl<S: PartialEq> PartialEq for MemoryRef<S> {
    fn eq(&self, other: &Self) -> bool {
        aval_eq(&self.inner_aval, &other.inner_aval) && self.memory_space == other.memory_space
    }
}

impl<S> MemoryRef<S> {
    /// Build a ref type over an inner aval and memory space.
    pub fn new(inner_aval: AbstractValueRef, memory_space: Option<S>) -> Self {
        Self {
            inner_aval,
            memory_space,
        }
    }

    /// The inner aval.
    pub fn inner_aval(&self) -> &AbstractValueRef {
        &self.inner_aval
    }

    /// The memory space (`None` when unspecified).
    pub fn memory_space(&self) -> Option<&S> {
        self.memory_space.as_ref()
    }

    /// Source `MemoryRef.dtype`.
    pub fn dtype(&self) -> Result<DType, CoreIrError> {
        self.inner_aval
            .comparison()
            .map(|comparison| comparison.dtype)
            .ok_or_else(|| type_error("MemoryRef inner aval must be shaped"))
    }

    /// Source `MemoryRef.shape`.
    pub fn shape(&self) -> Result<Vec<num_bigint::BigInt>, CoreIrError> {
        self.inner_aval
            .comparison()
            .map(|comparison| comparison.shape)
            .ok_or_else(|| type_error("MemoryRef inner aval must be shaped"))
    }
}

impl MemoryRef<MemorySpace> {
    /// Source `MemoryRef.get_array_aval`.
    pub fn get_array_aval(&self) -> Result<AbstractValueRef, CoreIrError> {
        let comparison = self.inner_aval.comparison().ok_or_else(|| {
            type_error(format!(
                "MemoryRef type must be a ShapedArray, got a non-shaped aval"
            ))
        })?;
        let memory_space = self.memory_space.unwrap_or(MemorySpace::Default).to_core();
        Ok(AbstractValueRef::new(ShapedArray::new_with(
            comparison.shape,
            comparison.dtype,
            comparison.weak_type,
            comparison.sharding,
            comparison.manual_axis_type,
            memory_space,
            comparison.layout,
        )))
    }

    /// Source `MemoryRef.get_ref_aval`.
    pub fn get_ref_aval(&self) -> Result<AbstractRef, CoreIrError> {
        let memory_space = self
            .memory_space
            .unwrap_or(MemorySpace::Default)
            .to_core();
        AbstractRef::new(self.inner_aval.clone(), Some(memory_space), None)
            .map_err(CoreIrError::Source)
    }
}

/// Source `Mesh` protocol: the backend mesh a Pallas kernel runs on.
pub trait Mesh {
    /// The default memory space of this mesh.
    fn default_memory_space(&self) -> MemorySpace;
    /// Mesh axis sizes, in the source's `OrderedDict` order.
    fn shape(&self) -> Vec<(String, usize)>;
    /// The mesh core type name (for example `TensorCore`).
    fn core_type_name(&self) -> &str;
    /// Whether the mesh discharges `effect`.
    fn discharges_effect(&self, effect: &EffectValue) -> bool;
    /// Memory spaces supported by this mesh.
    fn supported_memory_spaces(&self) -> Vec<MemorySpace>;
    /// Raise when `other` cannot be used together with this mesh.
    fn check_is_compatible_with(&self, other: &dyn Mesh) -> Result<(), CoreIrError> {
        Err(value_error(format!(
            "Mesh {} is not compatible with {}.",
            self.core_type_name(),
            other.core_type_name()
        )))
    }
}

/// Source `CoreMemorySpace`: a memory space tied to a Pallas mesh.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoreMemorySpace<M> {
    /// The memory space.
    pub memory_space: MemorySpace,
    /// The mesh that owns the memory space.
    pub mesh: M,
}

impl<M: Mesh> CoreMemorySpace<M> {
    /// Validate that the mesh supports the memory space.
    pub fn new(memory_space: MemorySpace, mesh: M) -> Result<Self, CoreIrError> {
        if !mesh.supported_memory_spaces().contains(&memory_space) {
            return Err(value_error(format!(
                "Memory space {memory_space} is not supported by mesh {}",
                mesh.core_type_name()
            )));
        }
        Ok(Self { memory_space, mesh })
    }

    /// Source `CoreMemorySpace.__call__`: a `MemoryRef` over the space.
    pub fn array(&self, shape: &[usize], dtype: DType) -> MemoryRef<MemorySpace> {
        MemoryRef::new(
            AbstractValueRef::new(ShapedArray::new(
                shape.iter().map(|&dim| num_bigint::BigInt::from(dim)).collect(),
                dtype,
                false,
            )),
            Some(self.memory_space),
        )
    }

    /// Source `CoreMemorySpace.name`.
    pub fn name(&self) -> String {
        format!("{}@{}", self.memory_space, self.mesh.core_type_name())
    }

    /// Source `CoreMemorySpace.memory_kind`.
    pub fn memory_kind(&self) -> &'static str {
        self.memory_space.memory_kind()
    }
}

impl<M: Mesh> std::fmt::Display for CoreMemorySpace<M> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{}@{}", self.memory_space, self.mesh.core_type_name())
    }
}

// ---------------------------------------------------------------------------
// Grid tracing environment
// ---------------------------------------------------------------------------

/// Source `PallasGridContext`: the active grid and its mapped dimensions.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PallasGridContext {
    /// Grid sizes; `dynamic_grid_dim` marks run-time sizes.
    pub grid: GridMappingGrid,
    /// Dimensions that are mapped by the enclosing `vmap`.
    pub mapped_dims: Vec<usize>,
}

impl PallasGridContext {
    /// Source `PallasGridContext.size`.
    pub fn size(&self, axis: usize) -> Result<GridMappingDim, CoreIrError> {
        self.grid.get(axis).copied().ok_or_else(|| {
            value_error(format!(
                "Axis {axis} is out of bounds for grid {}",
                format_grid(&self.grid)
            ))
        })
    }
}

fn format_grid(grid: &[GridMappingDim]) -> String {
    if grid.is_empty() {
        return "()".to_owned();
    }
    let items: Vec<String> = grid.iter().map(ToString::to_string).collect();
    if items.len() == 1 {
        format!("({},)", items[0])
    } else {
        format!("({})", items.join(", "))
    }
}

thread_local! {
    static GRID_CONTEXT: RefCell<Option<PallasGridContext>> = const { RefCell::new(None) };
    static GRID_ENV_STACK: RefCell<Vec<Vec<GridAxis>>> = const { RefCell::new(Vec::new()) };
}

struct GridContextGuard(Option<PallasGridContext>);

impl Drop for GridContextGuard {
    fn drop(&mut self) {
        let previous = self.0.take();
        GRID_CONTEXT.with(|slot| {
            *slot.borrow_mut() = previous;
        });
    }
}

/// Run `body` with `context` as the active `PallasGridContext`.
pub fn with_grid_context<R>(context: PallasGridContext, body: impl FnOnce() -> R) -> R {
    let _guard = GridContextGuard(GRID_CONTEXT.with(|slot| slot.replace(Some(context))));
    body()
}

/// Source `axis_frame`: the active `PallasGridContext`.
pub fn axis_frame() -> Result<PallasGridContext, CoreIrError> {
    GRID_CONTEXT
        .with(|slot| slot.borrow().clone())
        .ok_or_else(|| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::AssertionError,
                "no active Pallas grid context",
            ))
        })
}

/// Source `GridAxis`: the kernel position and size along one grid axis.
#[derive(Clone, Debug)]
pub struct GridAxis {
    index: CoreIrValue,
    size: usize,
}

impl PartialEq for GridAxis {
    fn eq(&self, other: &Self) -> bool {
        self.size == other.size && Arc::ptr_eq(&self.index, &other.index)
    }
}

impl GridAxis {
    /// Build a grid axis from an index value and size.
    pub fn new(index: CoreIrValue, size: usize) -> Self {
        Self { index, size }
    }

    /// Build a grid axis from a concrete index.
    pub fn concrete(index: usize, size: usize) -> Self {
        Self {
            index: Arc::new(num_bigint::BigInt::from(index)) as CoreIrValue,
            size,
        }
    }

    /// Source `GridAxis.index`.
    pub fn index(&self) -> &CoreIrValue {
        &self.index
    }

    /// Source `GridAxis.size`.
    pub fn size(&self) -> usize {
        self.size
    }
}

/// Source `GridEnv`.
pub type GridEnv = Vec<GridAxis>;

/// Source `grid_env`: run `body` with `env` pushed on the grid-env stack.
pub fn grid_env<R>(env: GridEnv, body: impl FnOnce() -> R) -> R {
    GRID_ENV_STACK.with(|stack| stack.borrow_mut().push(env));
    struct GridEnvGuard;
    impl Drop for GridEnvGuard {
        fn drop(&mut self) {
            GRID_ENV_STACK.with(|stack| {
                stack.borrow_mut().pop();
            });
        }
    }
    let _guard = GridEnvGuard;
    body()
}

/// Source `current_grid_env`.
pub fn current_grid_env() -> Option<GridEnv> {
    GRID_ENV_STACK.with(|stack| stack.borrow().last().cloned())
}

// ---------------------------------------------------------------------------
// Cost estimate (core flavour)
// ---------------------------------------------------------------------------

/// Source `CostEstimate` (`core.py` flavour, with remote-byte accounting).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CostEstimate {
    /// Estimated floating-point operations.
    pub flops: i64,
    /// Estimated transcendental operations.
    pub transcendentals: i64,
    /// Estimated bytes read or written.
    pub bytes_accessed: i64,
    /// Estimated remote bytes transferred.
    pub remote_bytes_transferred: i64,
}

impl CostEstimate {
    /// Source `CostEstimate.to_json`.
    pub fn to_json(&self) -> Vec<u8> {
        format!(
            "{{\"flops\": {}, \"transcendentals\": {}, \"bytes_accessed\": {}, \
             \"remote_bytes_transferred\": {}}}",
            self.flops, self.transcendentals, self.bytes_accessed, self.remote_bytes_transferred
        )
        .into_bytes()
    }
}

// ---------------------------------------------------------------------------
// Block dimensions
// ---------------------------------------------------------------------------

/// Source `BlockDim`: how one array dimension is sliced into a ref block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BlockDim {
    /// `Element(block_size, padding)`: index by element start.
    Element {
        /// Number of elements in the block.
        block_size: usize,
        /// Virtual `(low, high)` padding before slicing.
        padding: (isize, isize),
    },
    /// `Squeezed()`: index a single element and drop the axis.
    Squeezed,
    /// `Blocked(block_size)`: index by block index.
    Blocked(usize),
    /// `BoundedSlice(block_size)`: dynamic-length window, static block size.
    BoundedSlice(usize),
    /// `Indirect(block_size)`: gather/scatter indices along the axis.
    Indirect(usize),
}

impl BlockDim {
    /// Source `Squeezed()` singleton.
    pub const SQUEEZED: Self = Self::Squeezed;

    /// Source `_canonicalize_block_dim` for an `int`.
    pub const fn blocked(block_size: usize) -> Self {
        Self::Blocked(block_size)
    }

    /// Source `_canonicalize_block_dim` for `None`/`int`/`BlockDim`.
    pub fn canonicalize(dim: Option<BlockDimOrInt>) -> Result<Self, CoreIrError> {
        match dim {
            None => Ok(Self::Squeezed),
            Some(BlockDimOrInt::Size(block_size)) => Ok(Self::Blocked(block_size)),
            Some(BlockDimOrInt::Dim(dim)) => Ok(dim),
        }
    }

    /// Source `_get_block_dim_size`.
    pub fn dim_size(self) -> usize {
        match self {
            Self::Squeezed => 1,
            Self::Element { block_size, .. }
            | Self::Blocked(block_size)
            | Self::BoundedSlice(block_size)
            | Self::Indirect(block_size) => block_size,
        }
    }

    /// Source `get_block_size`.
    pub fn block_size(self) -> usize {
        self.dim_size()
    }

    /// Source `_get_start_index`.
    pub fn start_index(self, index: usize) -> Result<usize, CoreIrError> {
        match self {
            Self::Squeezed | Self::Element { .. } => Ok(index),
            Self::Blocked(block_size) => block_size
                .checked_mul(index)
                .ok_or_else(|| overflow_error("blocked dimension start index overflows usize")),
            other => Err(value_error(format!(
                "Unsupported block dim type: {other:?}"
            ))),
        }
    }
}

impl std::fmt::Display for BlockDim {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Element { block_size, padding } => {
                if *padding == (0, 0) {
                    write!(formatter, "Element({block_size})")
                } else {
                    write!(
                        formatter,
                        "Element({block_size}, padding=({}, {}))",
                        padding.0, padding.1
                    )
                }
            }
            Self::Squeezed => formatter.write_str("Squeezed()"),
            Self::Blocked(block_size) => write!(formatter, "Blocked({block_size})"),
            Self::BoundedSlice(block_size) => write!(formatter, "BoundedSlice({block_size})"),
            Self::Indirect(block_size) => write!(formatter, "Indirect({block_size})"),
        }
    }
}

/// Source `BlockDim | int` argument form.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockDimOrInt {
    /// A raw integer block size (`Blocked(int)`).
    Size(usize),
    /// An explicit block dimension.
    Dim(BlockDim),
}

impl From<usize> for BlockDimOrInt {
    fn from(size: usize) -> Self {
        Self::Size(size)
    }
}

impl From<BlockDim> for BlockDimOrInt {
    fn from(dim: BlockDim) -> Self {
        Self::Dim(dim)
    }
}

/// Source `_canonicalize_block_shape`.
pub fn canonicalize_block_shape(
    block_shape: &[Option<BlockDimOrInt>],
) -> Result<Vec<BlockDim>, CoreIrError> {
    block_shape
        .iter()
        .map(|dim| BlockDim::canonicalize(*dim))
        .collect()
}

/// Source `_get_block_shape`.
pub fn block_shape(block_shape: &[BlockDim]) -> Vec<usize> {
    block_shape.iter().map(|dim| dim.dim_size()).collect()
}

/// Source `_get_ref_block_shape`: dropped `Squeezed` axes are removed.
pub fn ref_block_shape(block_shape: &[BlockDim]) -> Vec<usize> {
    block_shape
        .iter()
        .filter(|dim| !matches!(dim, BlockDim::Squeezed))
        .map(|dim| dim.dim_size())
        .collect()
}

// ---------------------------------------------------------------------------
// Block specs
// ---------------------------------------------------------------------------

/// The erased index-map callable of a `BlockSpec`.
///
/// The source wraps the user callable in `_IndexMapFunc`, which normalizes the
/// result to a tuple and compares callables by identity.
#[derive(Clone)]
pub struct IndexMapFunc(
    pub  Arc<
        dyn Fn(&[CoreIrValue]) -> Result<Vec<GridMapIndex>, CoreIrError> + Send + Sync,
    >,
);

impl IndexMapFunc {
    /// Wrap an index-map callable.
    pub fn new(
        callable: impl Fn(&[CoreIrValue]) -> Result<Vec<GridMapIndex>, CoreIrError>
        + Send
        + Sync
        + 'static,
    ) -> Self {
        Self(Arc::new(callable))
    }

    /// Invoke the callable.
    pub fn call(&self, args: &[CoreIrValue]) -> Result<Vec<GridMapIndex>, CoreIrError> {
        (self.0)(args)
    }
}

impl PartialEq for IndexMapFunc {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl std::fmt::Debug for IndexMapFunc {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("_IndexMapFunc(...)")
    }
}

/// One entry returned by an index map.
#[derive(Clone, Debug)]
pub enum GridMapIndex {
    /// A concrete index.
    Index(usize),
    /// A dynamic index value.
    Value(CoreIrValue),
}

impl PartialEq for GridMapIndex {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Index(left), Self::Index(right)) => left == right,
            (Self::Value(left), Self::Value(right)) => Arc::ptr_eq(left, right),
            _ => false,
        }
    }
}

/// Source `BlockSpec`: how an array is sliced for each kernel invocation.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BlockSpec {
    /// Raw block shape; `None` means "one block per element" (all squeezed).
    pub block_shape: Option<Vec<BlockDim>>,
    /// Optional index map producing each dimension's start index.
    pub index_map: Option<IndexMapFunc>,
    /// Memory space of the produced refs.
    pub memory_space: Option<MemorySpace>,
    /// Pipeline buffering mode.
    pub pipeline_mode: Option<Buffered>,
}

impl BlockSpec {
    /// Build a block spec from a canonical block shape and memory space.
    pub fn new(block_shape: Vec<BlockDim>, memory_space: Option<MemorySpace>) -> Self {
        Self {
            block_shape: Some(block_shape),
            index_map: None,
            memory_space,
            pipeline_mode: None,
        }
    }

    /// Source `BlockSpec` with the source defaults (`block_shape=None`).
    pub fn empty() -> Self {
        Self::default()
    }

    /// Attach an index map.
    pub fn with_index_map(mut self, index_map: IndexMapFunc) -> Self {
        self.index_map = Some(index_map);
        self
    }

    /// Attach a pipeline mode.
    pub fn with_pipeline_mode(mut self, pipeline_mode: Buffered) -> Self {
        self.pipeline_mode = Some(pipeline_mode);
        self
    }

    /// Source `BlockSpec.to_block_mapping` block-shape validation: an explicit
    /// block shape must have the array's rank.
    pub fn check_rank(&self, origin: &str, array_shape: &[usize]) -> Result<(), CoreIrError> {
        if let Some(block_shape) = &self.block_shape {
            if block_shape.len() != array_shape.len() {
                return Err(value_error(format!(
                    "Block shape for {origin} (= {}) must have the same number of dimensions as \
                     the array shape {}.",
                    format_block_shape(block_shape),
                    format_shape(array_shape)
                )));
            }
        }
        Ok(())
    }

    /// Canonical block shape: the explicit shape, or every array axis squeezed.
    pub fn canonical_block_shape(&self, array_shape: &[usize]) -> Vec<BlockDim> {
        match &self.block_shape {
            Some(block_shape) => block_shape.clone(),
            None => array_shape.iter().map(|_| BlockDim::Squeezed).collect(),
        }
    }

    /// Memory space, defaulting to `MemorySpace.DEFAULT` like the source.
    pub fn memory_space(&self) -> MemorySpace {
        self.memory_space.unwrap_or(MemorySpace::Default)
    }

    /// Source `default_index_map`: all-zero indices for `ndim` dimensions.
    pub fn default_index_map(ndim: usize) -> IndexMapFunc {
        IndexMapFunc::new(move |_args| Ok(vec![GridMapIndex::Index(0); ndim]))
    }
}

fn format_block_shape(block_shape: &[BlockDim]) -> String {
    let items: Vec<String> = block_shape.iter().map(ToString::to_string).collect();
    format!("({})", items.join(", "))
}

fn format_shape(shape: &[usize]) -> String {
    let items: Vec<String> = shape.iter().map(ToString::to_string).collect();
    format!("({})", items.join(", "))
}

/// Source `NoBlockSpec`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NoBlockSpec;

/// Source `no_block_spec`.
pub const NO_BLOCK_SPEC: NoBlockSpec = NoBlockSpec;

/// Source `ScratchShapeTree` leaves: a memory space, an aval or a block spec.
#[derive(Clone, Debug)]
pub enum ScratchShape {
    /// A memory space with a `(shape, dtype)` allocation type.
    MemorySpace(MemorySpace, Vec<usize>, DType),
    /// An abstract value.
    Aval(AbstractValueRef),
    /// A block spec.
    BlockSpec(BlockSpec),
}

impl PartialEq for ScratchShape {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (
                Self::MemorySpace(left_space, left_shape, left_dtype),
                Self::MemorySpace(right_space, right_shape, right_dtype),
            ) => left_space == right_space && left_shape == right_shape && left_dtype == right_dtype,
            (Self::Aval(left), Self::Aval(right)) => aval_eq(left, right),
            (Self::BlockSpec(left), Self::BlockSpec(right)) => left == right,
            _ => false,
        }
    }
}

// ---------------------------------------------------------------------------
// Effects
// ---------------------------------------------------------------------------

/// Source `CommsEffect`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CommsEffect;

impl effects::Effect for CommsEffect {}

/// Source `comms_effect`.
pub fn comms_effect() -> EffectValue {
    static COMMS_EFFECT: LazyLock<EffectValue> =
        LazyLock::new(|| EffectValue::new(CommsEffect));
    COMMS_EFFECT.clone()
}

/// Source `get_interpret_effects`.
///
/// Provider boundary: the mosaic interpret-params classes are not translated,
/// so interpret mode currently reports no effects.
pub fn get_interpret_effects() -> effects::Effects {
    effects::no_effects.clone()
}


// ---------------------------------------------------------------------------
// Ref transforms
// ---------------------------------------------------------------------------

use crate::_src::state::types as state_types;

/// Source `undo_transforms`: the transforms that reverse `transforms`.
pub fn undo_transforms(
    aval: &AbstractValueRef,
    memory_transforms: &[Arc<dyn state_types::Transform>],
) -> Result<Vec<Box<dyn state_types::Transform>>, CoreIrError> {
    if memory_transforms.is_empty() {
        return Ok(Vec::new());
    }
    let mut avals = vec![aval.clone()];
    let mut current = aval.clone();
    for transform in &memory_transforms[..memory_transforms.len() - 1] {
        current = transform.transform_type(&current)?;
        avals.push(current.clone());
    }
    let mut undos = Vec::with_capacity(memory_transforms.len());
    for (transform, aval) in memory_transforms.iter().zip(avals.iter()).rev() {
        undos.push(transform.undo(aval)?);
    }
    Ok(undos)
}

/// Source `_UnpadRef`: slice back to the original shape.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnpadRefTransform {
    /// The target shape after unpadding.
    pub shape: Vec<usize>,
}

impl state_types::Transform for UnpadRefTransform {
    fn transform_type(&self, _x: &AbstractValueRef) -> Result<AbstractValueRef, CoreIrError> {
        Err(CoreIrError::NotImplemented {
            method: "_UnpadRef.transform_type",
        })
    }

    fn pretty_print(
        &self,
        _context: &crate::_src::core::JaxprPpContext,
    ) -> crate::_src::pretty_printer::Doc {
        crate::_src::pretty_printer::text(
            format!("{{unpad({:?})}}", self.shape),
            None,
            None,
            None,
        )
    }
}

/// Source `PadTransform`: virtually pad a ref to `shape`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PadTransform {
    /// The padded shape.
    pub shape: Vec<usize>,
}

impl state_types::Transform for PadTransform {
    fn transform_type(&self, x: &AbstractValueRef) -> Result<AbstractValueRef, CoreIrError> {
        if let Some((inner, memory_space)) = x.ref_parts() {
            let inner = self.transform_type(&inner)?;
            let reference = state_types::AbstractRef::new(inner, memory_space, x.ref_kind())
                .map_err(CoreIrError::Source)?;
            return Ok(AbstractValueRef::new(reference));
        }
        let comparison = x.comparison().ok_or_else(|| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                "Cannot pad a non-shaped abstract value",
            ))
        })?;
        if comparison.shape.len() != self.shape.len() {
            return Err(value_error(format!(
                "Padded shape rank {} does not match ref rank {}",
                self.shape.len(),
                comparison.shape.len()
            )));
        }
        for (orig_dim, pad_dim) in comparison.shape.iter().zip(self.shape.iter()) {
            let orig = orig_dim.to_string().parse::<usize>().unwrap_or(0);
            if orig > *pad_dim {
                return Err(value_error(format!(
                    "Padded dim {pad_dim} cannot be smaller than original dim {orig}"
                )));
            }
        }
        Ok(AbstractValueRef::new(ShapedArray::new_with(
            self.shape
                .iter()
                .map(|&dim| num_bigint::BigInt::from(dim))
                .collect(),
            comparison.dtype,
            comparison.weak_type,
            comparison.sharding,
            comparison.manual_axis_type,
            comparison.memory_space,
            comparison.layout,
        )))
    }

    fn undo(
        &self,
        x: &AbstractValueRef,
    ) -> Result<Box<dyn state_types::Transform>, CoreIrError> {
        let shape = x
            .comparison()
            .map(|comparison| {
                comparison
                    .shape
                    .iter()
                    .map(|dim| dim.to_string().parse::<usize>().unwrap_or(0))
                    .collect()
            })
            .unwrap_or_default();
        Ok(Box::new(UnpadRefTransform { shape }))
    }

    fn pretty_print(
        &self,
        _context: &crate::_src::core::JaxprPpContext,
    ) -> crate::_src::pretty_printer::Doc {
        crate::_src::pretty_printer::text(
            format!("{{pad({:?})}}", self.shape),
            None,
            None,
            None,
        )
    }
}

/// Source `pad_ref`: append a [`PadTransform`] to a ref view.
pub fn pad_ref(
    reference: &state_types::TransformedRef,
    shape: &[usize],
) -> Result<state_types::TransformedRef, CoreIrError> {
    state_types::apply_transform(reference, Arc::new(PadTransform {
        shape: shape.to_vec(),
    }))
    .map_err(CoreIrError::Source)
}

// ---------------------------------------------------------------------------
// Block mappings
// ---------------------------------------------------------------------------

fn usize_of(dim: &num_bigint::BigInt) -> usize {
    dim.to_string().parse::<usize>().unwrap_or(0)
}

/// Source `BlockMapping`: the canonicalized `BlockSpec` for one operand.
#[derive(Clone, Debug)]
pub struct BlockMapping {
    /// Canonical block shape.
    pub block_shape: Vec<BlockDim>,
    /// The block's ref aval.
    pub block_aval: AbstractValueRef,
    /// The traced index-map jaxpr (its outvars are the start indices).
    pub index_map_jaxpr: Jaxpr,
    /// The whole array's aval.
    pub array_aval: AbstractValueRef,
    /// The source origin string (for diagnostics).
    pub origin: OriginStr,
    /// Pipeline buffering mode.
    pub pipeline_mode: Option<Buffered>,
    /// Whether to print full mappings.
    pub debug: bool,
}

impl BlockMapping {
    /// Source `BlockMapping.__post_init__`: captured constants are rejected
    /// unless the caller permits them.
    pub fn new(
        block_shape: Vec<BlockDim>,
        block_aval: AbstractValueRef,
        index_map_jaxpr: Jaxpr,
        array_aval: AbstractValueRef,
        origin: OriginStr,
        pipeline_mode: Option<Buffered>,
        debug: bool,
        allow_captured_consts: bool,
    ) -> Result<Self, CoreIrError> {
        if !allow_captured_consts {
            let consts = index_map_jaxpr
                .consts()
                .read()
                .expect("jaxpr consts lock poisoned")
                .clone();
            if !consts.is_empty() {
                let rendered: Vec<String> = consts
                    .iter()
                    .map(crate::_src::core::value_source_repr)
                    .collect();
                return Err(value_error(format!(
                    "BlockMapping for {origin} has captured constants: [{}]",
                    rendered.join(", ")
                )));
            }
        }
        let mapping = Self {
            block_shape,
            block_aval,
            index_map_jaxpr,
            array_aval,
            origin,
            pipeline_mode,
            debug,
        };
        mapping.check_invariants()?;
        Ok(mapping)
    }

    /// Source `check_invariants`.
    pub fn check_invariants(&self) -> Result<(), CoreIrError> {
        let ref_block_shape = ref_block_shape(&self.block_shape);
        let block_inner = match self.block_aval.ref_parts() {
            Some((inner, _)) => inner,
            None => self.block_aval.clone(),
        };
        let block_comparison = block_inner.comparison().ok_or_else(|| {
            value_error(format!(
                "BlockMapping for {} requires a shaped block aval",
                self.origin
            ))
        })?;
        let block_shape: Vec<usize> = block_comparison.shape.iter().map(usize_of).collect();
        if ref_block_shape != block_shape {
            return Err(value_error(format!(
                "BlockMapping for {} has block shape {:?} but ref block shape {:?}",
                self.origin, ref_block_shape, block_shape
            )));
        }
        let array_comparison = self.array_aval.comparison().ok_or_else(|| {
            value_error(format!(
                "BlockMapping for {} requires a shaped array aval",
                self.origin
            ))
        })?;
        if self.block_shape.len() != array_comparison.shape.len() {
            return Err(value_error(format!(
                "BlockMapping for {} has {} block dims for an array of rank {}",
                self.origin,
                self.block_shape.len(),
                array_comparison.shape.len()
            )));
        }
        for out in self
            .index_map_jaxpr
            .outvars()
            .read()
            .expect("jaxpr outvars lock poisoned")
            .iter()
        {
            let comparison = out.aval().comparison().ok_or_else(|| {
                value_error("index map outputs must be shaped")
            })?;
            let is_scalar_int = comparison.shape.is_empty()
                && matches!(comparison.dtype, DType::Int32 | DType::Int64);
            if !is_scalar_int {
                return Err(value_error(format!(
                    "BlockMapping for {} index map outputs must be scalar int32/int64",
                    self.origin
                )));
            }
        }
        Ok(())
    }

    /// Source `replace`: update fields and re-check invariants.
    #[allow(clippy::too_many_arguments)]
    pub fn replace(
        &self,
        block_shape: Option<Vec<BlockDim>>,
        block_aval: Option<AbstractValueRef>,
        array_aval: Option<AbstractValueRef>,
        pipeline_mode: Option<Option<Buffered>>,
        debug: Option<bool>,
    ) -> Result<Self, CoreIrError> {
        let mapping = Self {
            block_shape: block_shape.unwrap_or_else(|| self.block_shape.clone()),
            block_aval: block_aval.unwrap_or_else(|| self.block_aval.clone()),
            index_map_jaxpr: self.index_map_jaxpr.clone(),
            array_aval: array_aval.unwrap_or_else(|| self.array_aval.clone()),
            origin: self.origin.clone(),
            pipeline_mode: pipeline_mode.unwrap_or(self.pipeline_mode),
            debug: debug.unwrap_or(self.debug),
        };
        mapping.check_invariants()?;
        Ok(mapping)
    }

    /// Source `has_trivial_window`: the block covers the array and the index
    /// map returns zeros.
    pub fn has_trivial_window(&self) -> bool {
        let Some(comparison) = self.array_aval.comparison() else {
            return false;
        };
        for (dim, array_dim) in self.block_shape.iter().zip(comparison.shape.iter()) {
            if dim.dim_size() != usize_of(array_dim) {
                return false;
            }
        }
        for atom in self
            .index_map_jaxpr
            .outvars()
            .read()
            .expect("jaxpr outvars lock poisoned")
            .iter()
        {
            let crate::_src::core::Atom::Literal(literal) = atom else {
                return false;
            };
            let value = literal.val();
            let zero = crate::_src::lax::eval::value_as_host_array(&value)
                .ok()
                .and_then(|array| array.scalar_value().ok())
                .is_some_and(|scalar| match scalar {
                    crate::_src::host_array::HostScalar::I64(value) => value == 0,
                    crate::_src::host_array::HostScalar::U64(value) => value == 0,
                    crate::_src::host_array::HostScalar::F32(value) => value == 0.0,
                    crate::_src::host_array::HostScalar::F64(value) => value == 0.0,
                    _ => false,
                });
            if !zero {
                return false;
            }
        }
        true
    }
}

// ---------------------------------------------------------------------------
// Grid mappings
// ---------------------------------------------------------------------------

/// Source slice objects over `*index, *ins, *outs, *scratch` operand lists.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpSlice {
    /// A `start..end` range.
    Index(usize, usize),
    /// The last `n` operands.
    Tail(usize),
}

/// Source `GridMapping`: the canonicalized `GridSpec`.
#[derive(Clone, Debug)]
pub struct GridMapping {
    /// Grid sizes (`dynamic_grid_dim` marks run-time sizes).
    pub grid: GridMappingGrid,
    /// Grid axis names, when the grid is named.
    pub grid_names: Option<Vec<String>>,
    /// Block mappings for `*inputs, *outputs`.
    pub block_mappings: Vec<BlockMapping>,
    /// Avals of the index-map inputs (`*program_ids, *index`).
    pub index_map_avals: Vec<AbstractValueRef>,
    /// Which grid dimensions are vmapped.
    pub vmapped_dims: Vec<usize>,
    /// Scratch avals.
    pub scratch_avals: Vec<AbstractValueRef>,
    /// Number of scalar-prefetch index operands.
    pub num_index_operands: usize,
    /// Number of inputs.
    pub num_inputs: usize,
    /// Number of outputs.
    pub num_outputs: usize,
    /// Whether to print full mappings.
    pub debug: bool,
}

impl GridMapping {
    /// Source `check_invariants`.
    pub fn check_invariants(&self) -> Result<(), CoreIrError> {
        let expected_block_mappings = self
            .num_inputs
            .checked_add(self.num_outputs)
            .ok_or_else(|| overflow_error("GridMapping block-mapping count overflows usize"))?;
        if self.block_mappings.len() != expected_block_mappings {
            return Err(value_error(format!(
                "GridMapping expects {} block mappings for {} inputs and {} outputs",
                expected_block_mappings,
                self.num_inputs,
                self.num_outputs
            )));
        }
        let expected_index_map_avals = self
            .grid
            .len()
            .checked_add(self.num_index_operands)
            .ok_or_else(|| overflow_error("GridMapping index-aval count overflows usize"))?;
        if self.index_map_avals.len() != expected_index_map_avals {
            return Err(value_error(
                "GridMapping index_map_avals must cover the grid and index operands",
            ));
        }
        for (index, aval) in self.index_map_avals.iter().enumerate() {
            if index >= self.grid.len() {
                break;
            }
            let comparison = aval.comparison().ok_or_else(|| {
                value_error("GridMapping program-id avals must be shaped")
            })?;
            if !comparison.shape.is_empty()
                || comparison.dtype != DType::Int32
            {
                return Err(value_error(
                    "GridMapping program-id avals must be int32 scalars",
                ));
            }
        }
        if self.vmapped_dims.len() > self.grid.len()
            || self.vmapped_dims.iter().any(|&dim| dim >= self.grid.len())
        {
            return Err(value_error(
                "GridMapping vmapped_dims must be in range of the grid",
            ));
        }
        if let Some(names) = &self.grid_names {
            if names.len() != self.grid.len() {
                return Err(value_error(
                    "GridMapping grid_names must have one name per grid dimension",
                ));
            }
        }
        for mapping in &self.block_mappings {
            mapping.check_invariants()?;
            let index_map_invars_lock = mapping.index_map_jaxpr.invars();
            let index_map_invars = index_map_invars_lock
                .read()
                .expect("jaxpr invars lock poisoned");
            if index_map_invars.len() != self.index_map_avals.len()
                || index_map_invars
                    .iter()
                    .zip(&self.index_map_avals)
                    .any(|(var, aval)| !aval_eq(&var.aval(), aval))
            {
                return Err(value_error(
                    "GridMapping index_map_avals must match every index-map jaxpr input",
                ));
            }
        }
        Ok(())
    }

    /// Source `replace`: update fields and re-check invariants.
    pub fn replace(
        &self,
        block_mappings: Option<Vec<BlockMapping>>,
        num_inputs: Option<usize>,
        num_outputs: Option<usize>,
        scratch_avals: Option<Vec<AbstractValueRef>>,
    ) -> Result<Self, CoreIrError> {
        let mapping = Self {
            grid: self.grid.clone(),
            grid_names: self.grid_names.clone(),
            block_mappings: block_mappings.unwrap_or_else(|| self.block_mappings.clone()),
            index_map_avals: self.index_map_avals.clone(),
            vmapped_dims: self.vmapped_dims.clone(),
            scratch_avals: scratch_avals.unwrap_or_else(|| self.scratch_avals.clone()),
            num_index_operands: self.num_index_operands,
            num_inputs: num_inputs.unwrap_or(self.num_inputs),
            num_outputs: num_outputs.unwrap_or(self.num_outputs),
            debug: self.debug,
        };
        mapping.check_invariants()?;
        Ok(mapping)
    }

    /// Source `num_dynamic_grid_bounds`.
    pub fn num_dynamic_grid_bounds(&self) -> usize {
        self.grid
            .iter()
            .filter(|dim| matches!(dim, GridMappingDim::Dynamic(_)))
            .count()
    }

    /// Source `num_scratch_operands`.
    pub fn num_scratch_operands(&self) -> usize {
        self.scratch_avals.len()
    }

    /// Run `body` with the source Pallas grid context installed.
    ///
    /// The Rust tracing layer does not yet expose Python's axis environment;
    /// the grid context is the native contract consumed by translated Pallas
    /// helpers and is restored when `body` returns.
    pub fn trace_env<R>(&self, body: impl FnOnce() -> R) -> R {
        with_grid_context(
            PallasGridContext {
                grid: self.grid.clone(),
                mapped_dims: self.vmapped_dims.clone(),
            },
            body,
        )
    }

    /// Source `static_grid`: the grid sizes, requiring fully static bounds.
    pub fn static_grid(&self) -> Result<StaticGrid, CoreIrError> {
        if self.num_dynamic_grid_bounds() != 0 {
            return Err(value_error("Expected a grid with fully static bounds"));
        }
        Ok(self
            .grid
            .iter()
            .map(|dim| match dim {
                GridMappingDim::Static(size) => *size,
                GridMappingDim::Dynamic(_) => 0,
            })
            .collect())
    }

    /// Source `slice_index_ops`.
    pub fn slice_index_ops(&self) -> OpSlice {
        OpSlice::Index(0, self.num_index_operands)
    }

    /// Source `slice_block_ops`.
    pub fn slice_block_ops(&self) -> OpSlice {
        OpSlice::Index(
            self.num_index_operands,
            self.num_index_operands + self.block_mappings.len(),
        )
    }

    /// Source `slice_scratch_ops`.
    pub fn slice_scratch_ops(&self) -> OpSlice {
        if self.num_scratch_operands() != 0 {
            OpSlice::Tail(self.num_scratch_operands())
        } else {
            OpSlice::Index(0, 0)
        }
    }

    /// Source `block_mappings_output`.
    pub fn block_mappings_output(&self) -> &[BlockMapping] {
        let Some(end) = self.num_inputs.checked_add(self.num_outputs) else {
            return &[];
        };
        self.block_mappings
            .get(self.num_inputs..end)
            .unwrap_or(&[])
    }

    /// Return the shapes and dtypes passed to an index map and kernel.
    ///
    /// The leading grid dimensions are program IDs and are omitted here; the
    /// remaining index-map avals are scalar-prefetch operands followed by the
    /// complete input arrays.
    pub fn in_shapes(&self) -> Vec<(Vec<num_bigint::BigInt>, DType)> {
        let mut shapes = self
            .index_map_avals
            .iter()
            .skip(self.grid.len())
            .filter_map(|aval| {
                aval.comparison()
                    .map(|comparison| (comparison.shape, comparison.dtype))
            })
            .collect::<Vec<_>>();
        shapes.extend(self.block_mappings[..self.num_inputs].iter().filter_map(|mapping| {
            mapping
                .array_aval
                .comparison()
                .map(|comparison| (comparison.shape, comparison.dtype))
        }));
        shapes
    }

    /// Source `out_shapes`: the output `(shape, dtype)` pairs.
    pub fn out_shapes(&self) -> Vec<(Vec<num_bigint::BigInt>, DType)> {
        self.block_mappings_output()
            .iter()
            .filter_map(|mapping| {
                mapping
                    .array_aval
                    .comparison()
                    .map(|comparison| (comparison.shape, comparison.dtype))
            })
            .collect()
    }
}

impl std::fmt::Display for BlockMapping {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.debug {
            write!(
                formatter,
                "BlockMapping(block_shape={:?}, origin={})",
                self.block_shape, self.origin
            )
        } else {
            write!(formatter, "BlockMapping(block_shape={:?})", self.block_shape)
        }
    }
}

// ---------------------------------------------------------------------------
// Grid specs and memory-space avals
// ---------------------------------------------------------------------------

/// The grid argument forms accepted by [`GridSpec`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GridSpecInput {
    /// A single grid dimension.
    Single(usize),
    /// A positional grid.
    Tuple(Vec<usize>),
    /// A positional grid containing static or dynamic dimensions.
    ///
    /// The source accepts concrete, symbolic, and array-valued dimensions;
    /// `GridMappingDim::Dynamic` is the Rust descriptor for the latter two.
    Dimensions(Vec<GridMappingDim>),
    /// A named grid of `(name, size)` pairs.
    Named(Vec<(String, usize)>),
    /// A named grid containing static or dynamic dimensions.
    NamedDimensions(Vec<(String, GridMappingDim)>),
}

/// Source `GridSpec`: the grid parameters for `pallas_call`.
#[derive(Clone, Debug, PartialEq)]
pub struct GridSpec {
    /// The grid sizes.
    pub grid: Vec<GridMappingDim>,
    /// The grid axis names, when the grid is named.
    pub grid_names: Option<Vec<String>>,
    /// Input block specs (`None` for `no_block_spec`).
    pub in_specs: Vec<Option<BlockSpec>>,
    /// Output block specs.
    pub out_specs: Vec<Option<BlockSpec>>,
    /// Scratch shape tree leaves.
    pub scratch_shapes: Vec<ScratchShape>,
}

impl GridSpec {
    /// Source `GridSpec.__init__` (the list→tuple leniency is type-level here;
    /// a non-sequence `in_specs` cannot be expressed).
    pub fn new(
        grid: GridSpecInput,
        in_specs: Vec<Option<BlockSpec>>,
        out_specs: Vec<Option<BlockSpec>>,
        scratch_shapes: Vec<ScratchShape>,
    ) -> Result<Self, CoreIrError> {
        let (grid_names, grid) = match grid {
            GridSpecInput::Single(size) => (None, vec![GridMappingDim::Static(size)]),
            GridSpecInput::Tuple(sizes) => (
                None,
                sizes.into_iter().map(GridMappingDim::Static).collect(),
            ),
            GridSpecInput::Dimensions(dimensions) => (None, dimensions),
            GridSpecInput::Named(pairs) => {
                let (names, sizes): (Vec<String>, Vec<usize>) = pairs.into_iter().unzip();
                (
                    Some(names),
                    sizes.into_iter().map(GridMappingDim::Static).collect(),
                )
            }
            GridSpecInput::NamedDimensions(pairs) => {
                let (names, dimensions): (Vec<String>, Vec<GridMappingDim>) =
                    pairs.into_iter().unzip();
                (Some(names), dimensions)
            }
        };
        Ok(Self {
            grid,
            grid_names,
            in_specs,
            out_specs,
            scratch_shapes,
        })
    }
}

/// Source `unzip_dynamic_grid_bounds`.
///
/// Returns the grid spec with dynamic bounds replaced by `None` (unless
/// dynamic-shape export is enabled) and the dynamic bounds in order.
pub fn unzip_dynamic_grid_bounds(
    grid_spec: &GridSpec,
    dynamic_shapes_export_enabled: bool,
) -> (Vec<Option<GridMappingDim>>, Vec<GridMappingDim>) {
    let dynamic_bounds: Vec<GridMappingDim> = grid_spec
        .grid
        .iter()
        .copied()
        .filter(|dim| matches!(dim, GridMappingDim::Dynamic(_)))
        .collect();
    let new_grid = grid_spec
        .grid
        .iter()
        .map(|dim| match dim {
            GridMappingDim::Static(size) => Some(GridMappingDim::Static(*size)),
            GridMappingDim::Dynamic(_) => {
                if dynamic_shapes_export_enabled {
                    Some(*dim)
                } else {
                    None
                }
            }
        })
        .collect();
    (new_grid, dynamic_bounds)
}

/// One RustTree mismatch: `(path, what1-shape/kind, what2-shape/kind, reason)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RustTreeMismatch {
    /// The key path to the mismatching leaf (empty for the root).
    pub path: String,
    /// The first tree's node description.
    pub thing1: String,
    /// The second tree's node description.
    pub thing2: String,
    /// Why the nodes differ.
    pub explanation: String,
}

/// Source `pytreedef_mismatch_err_msg`.
pub fn rusttreedef_mismatch_err_msg(
    what1: &str,
    what2: &str,
    mismatches: &[RustTreeMismatch],
) -> String {
    let mut msg = vec![format!(
        "RustTree for {what1} and {what2} do not match. There are {} mismatches, including:",
        mismatches.len()
    )];
    for mismatch in mismatches {
        let where_ = if mismatch.path.is_empty() {
            String::new()
        } else {
            format!("at {}, ", mismatch.path)
        };
        msg.push(format!(
            "    * {where_}{what1} is a {} but {what2} is a {}, so {}",
            mismatch.thing1, mismatch.thing2, mismatch.explanation
        ));
    }
    msg.join("\n")
}

/// Source `get_memory_space_aval`: the core memory space of an aval, if any.
pub fn get_memory_space_aval(
    aval: &AbstractValueRef,
) -> Result<Option<crate::_src::core::MemorySpace>, CoreIrError> {
    if let Some((inner, memory_space)) = aval.ref_parts() {
        if let Some(space) = memory_space {
            return Ok(Some(space));
        }
        return get_memory_space_aval(&inner);
    }
    if let Some(comparison) = aval.comparison() {
        if comparison.memory_space == crate::_src::core::MemorySpace::Host {
            return Ok(Some(crate::_src::core::MemorySpace::Host));
        }
    }
    Ok(None)
}

/// Source `_get_sds`: the shape/dtype/space descriptor of a ref or array aval.
pub fn get_sds(
    aval: &AbstractValueRef,
) -> Result<MemoryRef<MemorySpace>, CoreIrError> {
    if let Some((inner, memory_space)) = aval.ref_parts() {
        if let Some(space) = memory_space {
            let comparison = inner.comparison().ok_or_else(|| {
                value_error("memory-space ref avals must be shaped")
            })?;
            let pallas_space = match space {
                crate::_src::core::MemorySpace::Any => MemorySpace::Any,
                _ => MemorySpace::Default,
            };
            return Ok(MemoryRef::new(
                AbstractValueRef::new(ShapedArray::new(
                    comparison.shape,
                    comparison.dtype,
                    comparison.weak_type,
                )),
                Some(pallas_space),
            ));
        }
        return get_sds(&inner);
    }
    let comparison = aval.comparison().ok_or_else(|| {
        value_error("Unsupported abstract value for pallas_out_shape")
    })?;
    let pallas_space = match comparison.memory_space {
        crate::_src::core::MemorySpace::Any => MemorySpace::Any,
        _ => MemorySpace::Default,
    };
    Ok(MemoryRef::new(
        AbstractValueRef::new(ShapedArray::new(
            comparison.shape,
            comparison.dtype,
            comparison.weak_type,
        )),
        Some(pallas_space),
    ))
}
