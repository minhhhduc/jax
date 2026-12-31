//! Shape and dimension protocols from `jax._src.core`.
//!
//! This first slice intentionally stops at source-compatible dimension
//! canonicalization and memory-space conversion.  Tracers, arrays, sharding,
//! and abstract values are provider frontiers, not eager Rust fallbacks.

use std::any::{Any, TypeId};
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet};
use std::collections::{HashMap, HashSet, VecDeque};
use std::error::Error;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, OnceLock, RwLock, Weak};

use indexmap::IndexMap;
use num_bigint::BigInt;

use super::config::{
    Config, ConfigError, ConfigMetadata, NativeConfigProvider, NativeSlot, State, StateOptions,
};
use super::deprecations::python_repr;
pub use super::effects::Effects;
use super::effects::{
    DimensionOwnerError, DimensionOwnerErrorClass, Effect, OwnedDimensionValue, ShapeDim,
};
use super::linear_util::{DebugInfo, DebugInfoReplacement};
use super::partition_spec::UnreducedKind;
use super::pretty_printer::{self as pp, Doc};
use super::tree_util::{RustTreeAuxValue, RustTreeNone, RustTreeTuple};
pub use jax_macros::dataclass;

/// An owned value passed through an abstract-value provider boundary.
pub type CoreIrValue = Arc<dyn Any + Send + Sync>;

/// Concrete source `AxisEnv` metadata used by frontend callers that do not
/// need the opaque runtime provider. Axis names are narrowed to strings, as in
/// the ported mesh and partition contracts.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct AxisEnv {
    axis_sizes: BTreeMap<String, usize>,
    spmd_axis_names: BTreeSet<String>,
    explicit_mesh_axis_names: BTreeSet<String>,
}

impl AxisEnv {
    pub fn new(
        axis_sizes: BTreeMap<String, usize>,
        spmd_axis_names: BTreeSet<String>,
        explicit_mesh_axis_names: BTreeSet<String>,
    ) -> Self {
        Self {
            axis_sizes,
            spmd_axis_names,
            explicit_mesh_axis_names,
        }
    }

    pub fn with_axis(mut self, name: impl Into<String>, size: usize) -> Self {
        self.axis_sizes.insert(name.into(), size);
        self
    }

    pub fn axis_size(&self, name: &str) -> Result<usize, SourceError> {
        self.axis_sizes.get(name).copied().ok_or_else(|| {
            SourceError::new(
                SourceErrorClass::NameError,
                format!("unbound axis name: {name}"),
            )
        })
    }

    pub fn axis_exists(&self, name: &str) -> bool {
        self.axis_sizes.contains_key(name)
    }

    pub fn axis_names(&self) -> Vec<String> {
        self.axis_sizes.keys().cloned().collect()
    }

    pub fn spmd_axis_names(&self) -> &BTreeSet<String> {
        &self.spmd_axis_names
    }

    pub fn explicit_mesh_axis_names(&self) -> &BTreeSet<String> {
        &self.explicit_mesh_axis_names
    }

    pub fn pop_pure(&self, name: &str) -> Self {
        let mut output = self.clone();
        output.axis_sizes.remove(name);
        output
    }

    pub fn extend_pure(&self, pairs: &[(String, usize)]) -> Self {
        let mut output = self.clone();
        output.axis_sizes.extend(pairs.iter().cloned());
        output
    }

    pub fn add_spmd_axis_names(&self, names: &BTreeSet<String>) -> Self {
        let mut output = self.clone();
        output.spmd_axis_names.extend(names.iter().cloned());
        output
    }

    pub fn add_explicit_mesh_axis_names(&self, names: &BTreeSet<String>) -> Self {
        let mut output = self.clone();
        output.explicit_mesh_axis_names.extend(names.iter().cloned());
        output
    }

    pub fn remove_explicit_mesh_axis_names(&self, names: &BTreeSet<String>) -> Self {
        let mut output = self.clone();
        for name in names {
            output.explicit_mesh_axis_names.remove(name);
        }
        output
    }
}

/// Source `ManualAxisType` metadata independent of the provider-owned mesh.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ManualAxisType {
    varying: BTreeSet<String>,
    unreduced: BTreeSet<String>,
    reduced: BTreeSet<String>,
    unreduced_kind: Option<UnreducedKind>,
}

impl ManualAxisType {
    pub fn new(
        varying: BTreeSet<String>,
        unreduced: BTreeSet<String>,
        reduced: BTreeSet<String>,
        unreduced_kind: Option<UnreducedKind>,
    ) -> Result<Self, SourceError> {
        if !varying.is_disjoint(&unreduced) {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                format!(
                    "varying and unreduced cannot have common mesh axes. Got varying={varying:?} and unreduced={unreduced:?}"
                ),
            ));
        }
        if !varying.is_disjoint(&reduced) {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                format!(
                    "varying and reduced cannot have common mesh axes. Got varying={varying:?} and reduced={reduced:?}"
                ),
            ));
        }
        if !unreduced.is_disjoint(&reduced) {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                format!(
                    "`unreduced` and `reduced` argument to ManualAxisType cannot overlap. Got unreduced: {unreduced:?} and reduced: {reduced:?}"
                ),
            ));
        }
        let unreduced_kind = match (unreduced.is_empty(), unreduced_kind) {
            (false, None) => Some(UnreducedKind::Sum),
            (true, Some(kind)) => {
                return Err(SourceError::new(
                    SourceErrorClass::ValueError,
                    format!(
                        "`unreduced_kind` should be `None` when an `unreduced` set is empty. Got unreduced_kind={kind:?} and unreduced={unreduced:?}"
                    ),
                ));
            }
            (_, kind) => kind,
        };
        Ok(Self {
            varying,
            unreduced,
            reduced,
            unreduced_kind,
        })
    }

    pub fn empty() -> Self {
        Self {
            varying: BTreeSet::new(),
            unreduced: BTreeSet::new(),
            reduced: BTreeSet::new(),
            unreduced_kind: None,
        }
    }

    pub fn varying(&self) -> &BTreeSet<String> {
        &self.varying
    }

    pub fn unreduced(&self) -> &BTreeSet<String> {
        &self.unreduced
    }

    pub fn reduced(&self) -> &BTreeSet<String> {
        &self.reduced
    }

    pub fn unreduced_kind(&self) -> Option<UnreducedKind> {
        self.unreduced_kind
    }

    pub fn is_empty(&self) -> bool {
        self.varying.is_empty() && self.unreduced.is_empty() && self.reduced.is_empty()
    }

    pub fn vur(&self) -> BTreeSet<String> {
        self.varying
            .union(&self.unreduced)
            .cloned()
            .chain(self.reduced.iter().cloned())
            .collect()
    }

    pub fn invarying(&self, manual_axes: &BTreeSet<String>) -> BTreeSet<String> {
        manual_axes.difference(&self.vur()).cloned().collect()
    }

    pub fn to_ct_mat(&self) -> Result<Self, SourceError> {
        if self.unreduced_kind.is_some_and(|kind| kind != UnreducedKind::Sum) {
            return Err(SourceError::new(
                SourceErrorClass::AssertionError,
                "ManualAxisType cotangent conversion requires sum unreduced_kind",
            ));
        }
        Self::new(
            self.varying.clone(),
            self.reduced.clone(),
            self.unreduced.clone(),
            (!self.reduced.is_empty()).then_some(UnreducedKind::Sum),
        )
    }
}

/// The raw callback ABI shared by primitive implementation and
/// abstract-evaluation rules.
pub type PrimitiveCallback = Arc<
    dyn Fn(&[CoreIrValue], &JaxprParams) -> Result<CoreIrValue, CoreIrError>
        + Send
        + Sync
        + 'static,
>;

/// An explicit source-level tuple value for Jaxpr parameter traversal.
///
/// Rust collections do not retain whether they originated as a Python tuple
/// or list, so traversal only recognizes this tag and never treats a `Vec` as
/// a tuple implicitly.
#[derive(Clone, Debug)]
pub struct JaxprTuple {
    items: Arc<[CoreIrValue]>,
}

impl JaxprTuple {
    pub fn new(items: Vec<CoreIrValue>) -> Self {
        Self {
            items: Arc::from(items),
        }
    }

    pub fn items(&self) -> Arc<[CoreIrValue]> {
        self.items.clone()
    }
}

impl From<Vec<CoreIrValue>> for JaxprTuple {
    fn from(items: Vec<CoreIrValue>) -> Self {
        Self::new(items)
    }
}

/// Errors from the bounded core IR provider frontier.
#[derive(Debug)]
pub enum CoreIrError {
    NotImplemented { method: &'static str },
    UnsupportedProvider { operation: &'static str },
    ValueError { message: String },
    KeyError { key: Var },
    Source(SourceError),
}

impl CoreIrError {
    pub fn source_class(&self) -> Option<SourceErrorClass> {
        match self {
            Self::NotImplemented { .. } => Some(SourceErrorClass::NotImplementedError),
            Self::ValueError { .. } => Some(SourceErrorClass::ValueError),
            Self::KeyError { .. } => Some(SourceErrorClass::KeyError),
            Self::Source(error) => Some(error.class),
            Self::UnsupportedProvider { .. } => None,
        }
    }
}

impl fmt::Display for CoreIrError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotImplemented { .. } => formatter.write_str("must override"),
            Self::UnsupportedProvider { operation } => {
                write!(
                    formatter,
                    "core IR provider operation {operation} is not implemented"
                )
            }
            Self::ValueError { message } => formatter.write_str(message),
            // Var formatting can itself fail through its aval provider. Use
            // `try_source_message` when the source diagnostic is required.
            Self::KeyError { .. } => formatter.write_str("KeyError"),
            Self::Source(error) => error.fmt(formatter),
        }
    }
}

impl CoreIrError {
    /// Render a source-facing diagnostic without losing fallible Var repr
    /// errors. Non-key errors use their ordinary non-fallible display form.
    pub fn try_source_message(&self) -> Result<String, SourceError> {
        match self {
            Self::KeyError { key } => key.try_repr(),
            _ => Ok(self.to_string()),
        }
    }
}

impl Error for CoreIrError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Source(error) => Some(error),
            _ => None,
        }
    }
}

/// The object-safe provider hooks for an abstract value. Source self-defaults
/// live on [`AbstractValueRef`] so identity is enforced by the shared handle.
pub trait AbstractValue: Send + Sync {
    fn concrete_type_id(&self) -> Option<TypeId> {
        None
    }

    fn is_high(&self) -> bool {
        false
    }

    fn to_tangent_aval(&self) -> Result<AbstractValueRef, CoreIrError> {
        Err(CoreIrError::NotImplemented {
            method: "to_tangent_aval",
        })
    }

    fn to_ct_aval(&self) -> Result<AbstractValueRef, CoreIrError> {
        Err(CoreIrError::NotImplemented {
            method: "to_ct_aval",
        })
    }

    fn update(&self, _kwargs: &[(String, CoreIrValue)]) -> Result<AbstractValueRef, CoreIrError> {
        Err(CoreIrError::NotImplemented { method: "update" })
    }

    /// Return `Some` only when a concrete provider changes weak-type metadata;
    /// `None` selects the source identity-preserving no-op on the handle.
    fn update_weak_type(&self, _weak_type: bool) -> Option<AbstractValueRef> {
        None
    }

    /// Fields compared by the source `cmp_shape_shd_mat_memsp`.
    ///
    /// Provider avals that carry no shaped-array view return `None` and fall
    /// back to the rendered short form.
    fn comparison(&self) -> Option<AvalComparison> {
        None
    }

    /// Source `weak_type`: only shaped avals answer; others raise
    /// `AttributeError` like the source `hasattr` guard.
    fn weak_type(&self) -> Option<bool> {
        None
    }

    /// Source ref `typematch` branch: the inner aval and its memory space.
    fn ref_parts(&self) -> Option<(AbstractValueRef, Option<MemorySpace>)> {
        None
    }

    /// Ref-kind metadata carried by an `AbstractRef`.
    fn ref_kind(&self) -> Option<CoreIrValue> {
        None
    }

    /// Dimensions of a dynamic-shape aval: static dimensions are `BigInt`
    /// values, dynamic ones are provider handles.
    fn dynamic_shape(&self) -> Option<Vec<CoreIrValue>> {
        None
    }

    /// Return `Some` only when a concrete provider changes manual-axis
    /// metadata; `None` selects the source identity-preserving no-op.
    fn update_manual_axis_type(&self, _mat: &dyn Any) -> Option<AbstractValueRef> {
        None
    }

    fn lo_ty(&self) -> Option<Vec<AbstractValueRef>> {
        None
    }

    fn leading_axis_spec(&self) -> Option<usize> {
        None
    }

    fn lower_val(&self, value: CoreIrValue) -> Result<Vec<CoreIrValue>, CoreIrError> {
        Ok(vec![value])
    }

    fn raise_val(&self, values: &[CoreIrValue]) -> Result<CoreIrValue, CoreIrError> {
        match values {
            [value] => Ok(Arc::clone(value)),
            [] => Err(CoreIrError::ValueError {
                message: "not enough values to unpack (expected 1, got 0)".to_owned(),
            }),
            _values => Err(CoreIrError::ValueError {
                message: "too many values to unpack (expected 1)".to_owned(),
            }),
        }
    }

    fn str_short(
        &self,
        _short_dtypes: bool,
        _mesh_axis_types: bool,
    ) -> Result<String, SourceError> {
        self.source_repr()
    }

    fn source_repr(&self) -> Result<String, SourceError>;

    fn dec_rank(&self, _size: usize, _spec: &dyn Any) -> Result<AbstractValueRef, CoreIrError> {
        Err(CoreIrError::UnsupportedProvider {
            operation: "mapped_aval",
        })
    }

    fn inc_rank(&self, _size: usize, _spec: &dyn Any) -> Result<AbstractValueRef, CoreIrError> {
        Err(CoreIrError::UnsupportedProvider {
            operation: "unmapped_aval",
        })
    }

    fn shard(
        &self,
        _mesh: &dyn Any,
        _manual_axes: &dyn Any,
        _check_vma: bool,
        _spec: &dyn Any,
    ) -> Result<AbstractValueRef, CoreIrError> {
        Err(CoreIrError::UnsupportedProvider {
            operation: "shard_aval",
        })
    }

    fn unshard(
        &self,
        _mesh: &dyn Any,
        _check_vma: bool,
        _spec: &dyn Any,
    ) -> Result<AbstractValueRef, CoreIrError> {
        Err(CoreIrError::UnsupportedProvider {
            operation: "unshard_aval",
        })
    }

    fn reshard(&self, _sharding: &dyn Any) -> Result<AbstractValueRef, CoreIrError> {
        Err(CoreIrError::UnsupportedProvider {
            operation: "reshard_aval",
        })
    }

    fn vspace_add(&self, _x: CoreIrValue, _y: CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
        Err(CoreIrError::UnsupportedProvider {
            operation: "add_jaxvals",
        })
    }
}

/// An object-safe provider for source flatten/unflatten operations.
pub trait FlatTreeProvider: Send + Sync {
    fn unflatten(&self, values: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError>;
    fn flatten(&self, values: Vec<CoreIrValue>) -> Result<FlatTreeValues, CoreIrError>;
}

/// Flattened values plus provider-owned tree metadata.
pub struct FlatTreeValues {
    pub values: Vec<CoreIrValue>,
    pub metadata: Arc<dyn Any + Send + Sync>,
}

/// A shared abstract-value handle.  Source self-defaults are implemented on
/// this handle so they return this exact allocation, not a provider-created
/// clone.
#[derive(Clone)]
pub struct AbstractValueRef(Arc<dyn AbstractValue>);

/// Extract concrete host-sized dimensions from a shaped [`AbstractValueRef`].
pub(crate) fn aval_shape(aval: &AbstractValueRef) -> Result<Vec<usize>, CoreIrError> {
    let cmp = aval
        .comparison()
        .ok_or_else(|| type_error("expected a shaped abstract value"))?;
    cmp.shape
        .iter()
        .map(|dim| {
            usize::try_from(dim.clone()).map_err(|_| {
                value_error("abstract shape dimension must be a non-negative host-sized integer")
            })
        })
        .collect()
}

/// The static fields compared by the source `cmp_shape_shd_mat_memsp`.
#[derive(Clone, Debug)]
pub struct AvalComparison {
    pub shape: Vec<BigInt>,
    pub dtype: DType,
    pub weak_type: bool,
    pub memory_space: MemorySpace,
    pub manual_axis_type: Option<CoreIrValue>,
    pub layout: Option<CoreIrValue>,
    pub sharding: Option<CoreIrValue>,
}

impl AbstractValueRef {
    pub fn new<A>(value: A) -> Self
    where
        A: AbstractValue + 'static,
    {
        Self(Arc::new(value))
    }

    pub fn from_arc(value: Arc<dyn AbstractValue>) -> Self {
        Self(value)
    }

    pub fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    pub fn allocation_id(&self) -> usize {
        Arc::as_ptr(&self.0) as *const () as usize
    }

    pub fn concrete_type_id(&self) -> Option<TypeId> {
        self.0.concrete_type_id()
    }

    pub fn comparison(&self) -> Option<AvalComparison> {
        self.0.comparison()
    }

    pub fn weak_type(&self) -> Option<bool> {
        self.0.weak_type()
    }

    pub fn ref_parts(&self) -> Option<(AbstractValueRef, Option<MemorySpace>)> {
        self.0.ref_parts()
    }

    pub fn ref_kind(&self) -> Option<CoreIrValue> {
        self.0.ref_kind()
    }

    pub fn dynamic_shape(&self) -> Option<Vec<CoreIrValue>> {
        self.0.dynamic_shape()
    }

    /// Source `source_repr` for aval diagnostics.
    pub fn source_repr(&self) -> Result<String, SourceError> {
        self.0.source_repr()
    }

    pub fn is_high(&self) -> bool {
        self.0.is_high()
    }

    pub fn to_tangent_aval(&self) -> Result<Self, CoreIrError> {
        self.0.to_tangent_aval()
    }

    pub fn to_ct_aval(&self) -> Result<Self, CoreIrError> {
        self.0.to_ct_aval()
    }

    pub fn at_least_vspace(&self) -> Result<Self, CoreIrError> {
        self.to_tangent_aval()
    }

    pub fn update_weak_type(&self, weak_type: bool) -> Self {
        self.0
            .update_weak_type(weak_type)
            .unwrap_or_else(|| self.clone())
    }

    pub fn update_manual_axis_type(&self, mat: &dyn Any) -> Self {
        self.0
            .update_manual_axis_type(mat)
            .unwrap_or_else(|| self.clone())
    }

    pub fn strip_weak_type(&self) -> Self {
        self.update_weak_type(false)
    }

    pub fn normalize(&self) -> Self {
        self.strip_weak_type()
    }

    pub fn update(&self, kwargs: &[(String, CoreIrValue)]) -> Result<Self, CoreIrError> {
        self.0.update(kwargs)
    }

    pub fn lo_ty(&self) -> Vec<Self> {
        self.0.lo_ty().unwrap_or_else(|| vec![self.clone()])
    }

    pub fn lower_val(&self, value: CoreIrValue) -> Result<Vec<CoreIrValue>, CoreIrError> {
        self.0.lower_val(value)
    }

    pub fn raise_val(&self, values: &[CoreIrValue]) -> Result<CoreIrValue, CoreIrError> {
        self.0.raise_val(values)
    }

    pub fn str_short(
        &self,
        short_dtypes: bool,
        mesh_axis_types: bool,
    ) -> Result<String, SourceError> {
        self.0.str_short(short_dtypes, mesh_axis_types)
    }

    pub fn dec_rank(&self, size: usize, spec: &dyn Any) -> Result<Self, CoreIrError> {
        self.0.dec_rank(size, spec)
    }

    pub fn inc_rank(&self, size: usize, spec: &dyn Any) -> Result<Self, CoreIrError> {
        self.0.inc_rank(size, spec)
    }

    pub fn leading_axis_spec(&self) -> usize {
        self.0.leading_axis_spec().unwrap_or(0)
    }

    pub fn shard(
        &self,
        mesh: &dyn Any,
        manual_axes: &dyn Any,
        check_vma: bool,
        spec: &dyn Any,
    ) -> Result<Self, CoreIrError> {
        self.0.shard(mesh, manual_axes, check_vma, spec)
    }

    pub fn unshard(
        &self,
        mesh: &dyn Any,
        check_vma: bool,
        spec: &dyn Any,
    ) -> Result<Self, CoreIrError> {
        self.0.unshard(mesh, check_vma, spec)
    }

    pub fn reshard(&self, sharding: &dyn Any) -> Result<Self, CoreIrError> {
        self.0.reshard(sharding)
    }

    pub fn vspace_add(&self, x: CoreIrValue, y: CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
        self.0.vspace_add(x, y)
    }

    pub fn raise_val2(
        &self,
        provider: &dyn FlatTreeProvider,
        values: &[CoreIrValue],
    ) -> Result<CoreIrValue, CoreIrError> {
        let values = provider.unflatten(values)?;
        self.raise_val(&values)
    }

    pub fn lower_val2(
        &self,
        provider: &dyn FlatTreeProvider,
        value: CoreIrValue,
    ) -> Result<FlatTreeValues, CoreIrError> {
        provider.flatten(self.lower_val(value)?)
    }
}

impl fmt::Debug for AbstractValueRef {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.str_short(false, false) {
            Ok(value) => formatter.write_str(&value),
            Err(error) => write!(formatter, "<aval repr error: {error}>"),
        }
    }
}

/// A conversion seam that keeps `Var::new` ergonomic for concrete and shared
/// provider implementations alike.
pub trait IntoAbstractValue {
    fn into_abstract_value(self) -> AbstractValueRef;
}

impl<T> IntoAbstractValue for T
where
    T: AbstractValue + 'static,
{
    fn into_abstract_value(self) -> AbstractValueRef {
        AbstractValueRef::new(self)
    }
}

impl<T> IntoAbstractValue for Arc<T>
where
    T: AbstractValue + 'static,
{
    fn into_abstract_value(self) -> AbstractValueRef {
        AbstractValueRef::from_arc(self)
    }
}

impl IntoAbstractValue for AbstractValueRef {
    fn into_abstract_value(self) -> AbstractValueRef {
        self
    }
}

/// The naming context used by `Var::pretty_print`.
pub trait VarNameContext {
    fn var_name(&self, var: &Var) -> Result<String, SourceError>;
}

/// Identity-bearing Jaxpr variable shell.
///
/// Cloning a `Var` clones its handle, not its source identity.  The allocation
/// address is used as the runtime identity adapter because the source uses
/// Python's `id(self)` and does not maintain a gensym counter.
#[derive(Clone)]
pub struct Var {
    inner: Arc<VarInner>,
}

struct VarInner {
    aval: RwLock<AbstractValueRef>,
    drop_var: bool,
}

impl Var {
    pub fn new<A>(aval: A) -> Self
    where
        A: IntoAbstractValue,
    {
        Self::from_abstract_value(aval.into_abstract_value())
    }

    pub fn from_abstract_value(aval: AbstractValueRef) -> Self {
        Self {
            inner: Arc::new(VarInner {
                aval: RwLock::new(aval),
                drop_var: false,
            }),
        }
    }

    fn from_abstract_value_kind(aval: AbstractValueRef, drop_var: bool) -> Self {
        Self {
            inner: Arc::new(VarInner {
                aval: RwLock::new(aval),
                drop_var,
            }),
        }
    }

    pub fn aval(&self) -> AbstractValueRef {
        self.inner
            .aval
            .read()
            .expect("core Var aval lock poisoned")
            .clone()
    }

    /// Non-blocking aval access used by provider teardown callbacks and
    /// diagnostics that must not wait on a writer holding the lock.
    pub fn try_aval(&self) -> Option<AbstractValueRef> {
        self.inner.aval.try_read().ok().map(|guard| guard.clone())
    }

    pub fn set_aval<A>(&self, aval: A)
    where
        A: IntoAbstractValue,
    {
        let old = {
            let mut guard = self
                .inner
                .aval
                .write()
                .expect("core Var aval lock poisoned");
            std::mem::replace(&mut *guard, aval.into_abstract_value())
        };
        drop(old);
    }

    pub fn is_drop_var(&self) -> bool {
        self.inner.drop_var
    }

    pub fn same_identity(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    pub fn allocation_id(&self) -> usize {
        Arc::as_ptr(&self.inner) as usize
    }

    pub fn pretty_print<C>(&self, context: &C, _print_dtype: bool) -> Result<String, SourceError>
    where
        C: VarNameContext + ?Sized,
    {
        if self.is_drop_var() {
            return Ok("_".to_owned());
        }
        context.var_name(self)
    }

    pub fn try_repr(&self) -> Result<String, SourceError> {
        if self.is_drop_var() {
            Ok("_".to_owned())
        } else {
            Ok(format!(
                "Var(id={}):{}",
                self.allocation_id(),
                self.aval().str_short(false, false)?
            ))
        }
    }
}

impl fmt::Debug for Var {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.try_repr() {
            Ok(repr) => formatter.write_str(&repr),
            Err(error) => write!(formatter, "Var(<repr error: {error}>)"),
        }
    }
}

impl fmt::Display for Var {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.try_repr() {
            Ok(repr) => formatter.write_str(&repr),
            Err(error) => write!(formatter, "Var(<repr error: {error}>)"),
        }
    }
}

impl PartialEq for Var {
    fn eq(&self, other: &Self) -> bool {
        self.same_identity(other)
    }
}

impl Eq for Var {}

impl Hash for Var {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.allocation_id().hash(state);
    }
}

/// A dead equation output.  It retains `Var` identity and aval mutability,
/// while making the source drop predicate explicit in the handle.
#[derive(Clone)]
pub struct DropVar {
    var: Var,
}

impl DropVar {
    pub fn new<A>(aval: A) -> Self
    where
        A: IntoAbstractValue,
    {
        Self {
            var: Var::from_abstract_value_kind(aval.into_abstract_value(), true),
        }
    }

    pub fn as_var(&self) -> Var {
        self.var.clone()
    }

    pub fn aval(&self) -> AbstractValueRef {
        self.var.aval()
    }

    pub fn set_aval<A>(&self, aval: A)
    where
        A: IntoAbstractValue,
    {
        self.var.set_aval(aval);
    }

    pub fn is_drop_var(&self) -> bool {
        true
    }

    pub fn same_identity(&self, other: &Self) -> bool {
        self.var.same_identity(&other.var)
    }

    pub fn pretty_print<C>(&self, _context: &C, _print_dtype: bool) -> Result<String, SourceError>
    where
        C: VarNameContext + ?Sized,
    {
        Ok("_".to_owned())
    }

    pub fn try_repr(&self) -> Result<String, SourceError> {
        Ok("_".to_owned())
    }
}

impl From<DropVar> for Var {
    fn from(value: DropVar) -> Self {
        value.var
    }
}

impl From<&DropVar> for Var {
    fn from(value: &DropVar) -> Self {
        value.var.clone()
    }
}

impl fmt::Debug for DropVar {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("_")
    }
}

impl fmt::Display for DropVar {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("_")
    }
}

impl PartialEq for DropVar {
    fn eq(&self, other: &Self) -> bool {
        self.same_identity(other)
    }
}

impl Eq for DropVar {}

impl Hash for DropVar {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.var.allocation_id().hash(state);
    }
}

/// Rust equivalent of source `gensym`: return the `Var` constructor rather
/// than introducing a process-global integer counter.
pub type GensymConstructor = fn(AbstractValueRef) -> Var;

pub fn gensym() -> GensymConstructor {
    Var::from_abstract_value
}

/// Source error classes used by core's dynamic protocols.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum SourceErrorClass {
    Exception,
    TypeError,
    IndexError,
    ValueError,
    OverflowError,
    ZeroDivisionError,
    MemoryError,
    BufferError,
    KeyError,
    NameError,
    ImportError,
    NotImplementedError,
    JaxTypeError,
    JaxIndexError,
    JaxprTypeError,
    UnexpectedTracerError,
    ConcretizationTypeError,
    TracerIntegerConversionError,
    SpecMatchError,
    InconclusiveDimensionOperation,
    ShardingTypeError,
    ForbiddenCollectiveError,
    AttributeError,
    ProviderError,
    AssertionError,
    StopIteration,
    RuntimeError,
    RecursionError,
    RuntimeWarning,
}

impl SourceErrorClass {
    pub const fn is_type_error(self) -> bool {
        matches!(
            self,
            Self::TypeError
                | Self::JaxTypeError
                | Self::JaxprTypeError
                | Self::UnexpectedTracerError
                | Self::ConcretizationTypeError
                | Self::TracerIntegerConversionError
        )
    }
}

/// Required provider boundary for source tracer concretization.
///
/// The core layer never guesses whether an opaque `CoreIrValue` is a tracer;
/// callers must supply the adapter that owns that classification and its
/// tracer diagnostics.
pub trait ConcreteValueProvider {
    fn is_tracer(&self, value: &CoreIrValue) -> Result<bool, SourceError>;

    fn to_concrete_value(&self, value: &CoreIrValue) -> Result<Option<CoreIrValue>, SourceError>;

    fn tracer_error_info(
        &self,
        value: &CoreIrValue,
    ) -> Result<Arc<dyn crate::_src::errors::TracerErrorInfo>, SourceError>;
}

fn is_plain_none(value: &CoreIrValue) -> bool {
    let any = &**value as &dyn Any;
    any.is::<RustTreeNone>() || any.is::<()>()
}

/// Source `to_concrete_value` with an explicit opaque-tracer provider.
pub fn to_concrete_value(
    value: &CoreIrValue,
    provider: &dyn ConcreteValueProvider,
) -> Result<Option<CoreIrValue>, SourceError> {
    if provider.is_tracer(value)? {
        provider.to_concrete_value(value)
    } else if is_plain_none(value) {
        Ok(None)
    } else {
        Ok(Some(Arc::clone(value)))
    }
}

/// Source `is_concrete`; plain `None` is intentionally non-concrete.
pub fn is_concrete(
    value: &CoreIrValue,
    provider: &dyn ConcreteValueProvider,
) -> Result<bool, SourceError> {
    Ok(to_concrete_value(value, provider)?.is_some())
}

/// Source `concrete_or_error` with force-after-selection ordering.
pub fn concrete_or_error<F>(
    force: Option<F>,
    value: &CoreIrValue,
    context: &str,
    provider: &dyn ConcreteValueProvider,
) -> Result<CoreIrValue, SourceError>
where
    F: FnOnce(&CoreIrValue) -> Result<CoreIrValue, SourceError>,
{
    if !provider.is_tracer(value)? {
        return force.map_or_else(|| Ok(Arc::clone(value)), |callback| callback(value));
    }
    let Some(concrete) = provider.to_concrete_value(value)? else {
        let info = provider.tracer_error_info(value)?;
        return Err(crate::_src::errors::concretization_type_error(
            info.as_ref(),
            context,
        ));
    };
    match force {
        Some(callback) => callback(&concrete),
        None => Ok(concrete),
    }
}

/// Source `escaped_tracer_error`: builds `UnexpectedTracerError` when a leaked
/// tracer escapes its enclosing transformation scope.
pub fn escaped_tracer_error(
    aval_short: &str,
    tracer_type_name: &str,
    debug_info: Option<&DebugInfo>,
    detail: Option<&str>,
) -> SourceError {
    let mut msg = format!(
        "Encountered an unexpected tracer. A function transformed by JAX had a side effect, allowing for a reference to an intermediate value with type {aval_short} wrapped in a {tracer_type_name} to escape the scope of the transformation.\nJAX transformations require that functions explicitly return their outputs, and disallow saving intermediate values to global state."
    );
    if let Some(dbg) = debug_info {
        msg.push_str(&format!(
            "\nThe function being traced when the value leaked was {} traced for {}.",
            dbg.func_src_info(),
            dbg.traced_for()
        ));
    }
    msg.push_str(
        "\nTo catch the leak earlier, try setting the environment variable JAX_CHECK_TRACER_LEAKS or using the `jax.checking_leaks` context manager.",
    );
    if let Some(detail) = detail.filter(|text| !text.is_empty()) {
        msg.push_str(&format!("\nDetail: {detail}"));
    }
    crate::_src::errors::unexpected_tracer_error(msg)
}

/// An error from a source protocol, retaining its class and cause.
pub struct SourceError {
    pub class: SourceErrorClass,
    pub message: String,
    cause: Option<Arc<dyn Error + Send + Sync>>,
    arguments: Option<Arc<dyn Any + Send + Sync>>,
}

impl SourceError {
    pub fn new(class: SourceErrorClass, message: impl Into<String>) -> Self {
        Self {
            class,
            message: message.into(),
            cause: None,
            arguments: None,
        }
    }

    pub fn with_cause<E>(class: SourceErrorClass, message: impl Into<String>, cause: E) -> Self
    where
        E: Error + Send + Sync + 'static,
    {
        Self {
            class,
            message: message.into(),
            cause: Some(Arc::new(cause)),
            arguments: None,
        }
    }

    /// Retain identity-bearing source arguments without eagerly formatting
    /// them.  [`Self::try_message_with`] is the explicit fallible render path.
    pub fn with_arguments<T>(
        class: SourceErrorClass,
        message: impl Into<String>,
        arguments: T,
    ) -> Self
    where
        T: Any + Send + Sync + 'static,
    {
        Self {
            class,
            message: message.into(),
            cause: None,
            arguments: Some(Arc::new(arguments)),
        }
    }

    /// Render retained source arguments through a caller-supplied fallible
    /// representation provider.  Ordinary errors return their stored message.
    pub fn try_message_with<T, F>(&self, render: F) -> Result<String, SourceError>
    where
        T: Any + Send + Sync + 'static,
        F: FnOnce(&T) -> Result<String, SourceError>,
    {
        let Some(arguments) = self.arguments.as_ref() else {
            return Ok(self.message.clone());
        };
        let Some(arguments) = arguments.downcast_ref::<T>() else {
            return Ok(self.message.clone());
        };
        render(arguments)
    }

    pub fn cause(&self) -> Option<&(dyn Error + 'static)> {
        self.cause
            .as_deref()
            .map(|error| error as &(dyn Error + 'static))
    }

    pub const fn class(&self) -> SourceErrorClass {
        self.class
    }

    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Debug for SourceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SourceError")
            .field("class", &self.class)
            .field("message", &self.message)
            .field("cause", &self.cause().map(ToString::to_string))
            .finish()
    }
}

impl fmt::Display for SourceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl Error for SourceError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        self.cause()
    }
}

/// Shared mutable list storage used by the source Jaxpr containers.
pub type SharedList<T> = Arc<RwLock<Vec<T>>>;

/// Runtime seam for the source `config.enable_checks.value` reads. Each call
/// site invokes this method independently, preserving observable providers.
pub trait JaxprConstructionRuntime: Send + Sync {
    fn enable_checks(&self) -> bool;
}

/// Errors from Jaxpr construction and compatibility operations.
#[derive(Debug)]
pub enum JaxprError {
    Assertion { message: String },
    ValueError { message: String },
    Source(SourceError),
    Core(CoreIrError),
    Deprecation(super::deprecations::DeprecationError),
}

impl fmt::Display for JaxprError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Assertion { message } | Self::ValueError { message } => {
                formatter.write_str(message)
            }
            Self::Source(error) => error.fmt(formatter),
            Self::Core(error) => error.fmt(formatter),
            Self::Deprecation(error) => error.fmt(formatter),
        }
    }
}

impl Error for JaxprError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Source(error) => Some(error),
            Self::Core(error) => Some(error),
            Self::Deprecation(error) => Some(error),
            Self::Assertion { .. } | Self::ValueError { .. } => None,
        }
    }
}

impl JaxprError {
    /// Return the source-facing exception class represented by this error.
    pub fn source_class(&self) -> Option<SourceErrorClass> {
        match self {
            Self::Assertion { .. } => Some(SourceErrorClass::AssertionError),
            Self::ValueError { .. } => Some(SourceErrorClass::ValueError),
            Self::Source(error) => Some(error.class),
            Self::Core(error) => error.source_class(),
            Self::Deprecation(_) => None,
        }
    }

    /// Return a classified source cause when this adapter wraps one.
    pub fn cause_class(&self) -> Option<SourceErrorClass> {
        match self {
            Self::Source(error) => error
                .cause()
                .and_then(|cause| cause.downcast_ref::<SourceError>())
                .map(|cause| cause.class),
            Self::Core(error) => error.source_class(),
            _ => None,
        }
    }
}

/// A Jaxpr atom. Literal identity is retained through the shared handle.
#[derive(Clone, Debug)]
pub enum Atom {
    Var(Var),
    Literal(Literal),
}

impl Atom {
    pub fn aval(&self) -> AbstractValueRef {
        match self {
            Self::Var(var) => var.aval(),
            Self::Literal(literal) => literal.aval(),
        }
    }
}

impl PartialEq for Atom {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Var(left), Self::Var(right)) => left == right,
            (Self::Literal(left), Self::Literal(right)) => left.same_identity(right),
            _ => false,
        }
    }
}

impl Eq for Atom {}

/// A raw literal value and its abstract value. NumPy-dependent conversions
/// and literal hashing remain provider frontiers.
#[derive(Clone)]
pub struct Literal {
    inner: Arc<LiteralInner>,
}

struct LiteralInner {
    val: CoreIrValue,
    aval: AbstractValueRef,
}

/// Source `Literal.pretty_print`'s scalar branch: scalars print their value,
/// non-scalar host values print `[...]`.
fn scalar_literal_repr(value: &CoreIrValue) -> String {
    let any = &**value as &dyn Any;
    if let Some(flag) = any.downcast_ref::<bool>() {
        return if *flag { "True" } else { "False" }.to_owned();
    }
    if let Some(number) = any.downcast_ref::<i64>() {
        return number.to_string();
    }
    if let Some(number) = any.downcast_ref::<i32>() {
        return number.to_string();
    }
    if let Some(number) = any.downcast_ref::<u64>() {
        return number.to_string();
    }
    if let Some(number) = any.downcast_ref::<usize>() {
        return number.to_string();
    }
    if let Some(number) = any.downcast_ref::<f64>() {
        return format_python_float(*number);
    }
    if let Some(text) = any.downcast_ref::<String>() {
        return text.clone();
    }
    "[...]".to_owned()
}

impl Literal {
    pub fn new(val: CoreIrValue, aval: AbstractValueRef) -> Self {
        Self {
            inner: Arc::new(LiteralInner { val, aval }),
        }
    }

    pub fn val(&self) -> CoreIrValue {
        Arc::clone(&self.inner.val)
    }

    pub fn aval(&self) -> AbstractValueRef {
        self.inner.aval.clone()
    }

    /// Source `Literal.pretty_print`.
    pub fn pretty_print<C>(&self, _context: &C, print_dtype: bool) -> Result<String, SourceError>
    where
        C: VarNameContext + ?Sized,
    {
        let val_str = scalar_literal_repr(&self.val());
        if print_dtype {
            Ok(format!("{val_str}:{}", self.aval().str_short(true, false)?))
        } else {
            Ok(val_str)
        }
    }

    pub fn try_repr(&self) -> Result<String, SourceError> {
        Ok(scalar_literal_repr(&self.val()))
    }

    pub fn same_identity(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    pub fn allocation_id(&self) -> usize {
        Arc::as_ptr(&self.inner) as usize
    }
}

impl fmt::Debug for Literal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Literal")
            .field("identity", &(Arc::as_ptr(&self.inner) as usize))
            .finish()
    }
}

/// An arbitrary source-level value returned by the `Trace.main` tag lookup.
///
/// Unlike [`CoreIrValue`], this deliberately does not impose `Send + Sync`:
/// the source attribute may contain any Python object, including falsey
/// values.  Cloning the handle preserves the value's identity.
pub type TraceTagValue = Arc<dyn Any>;

/// Narrow provider operations needed to preserve opaque tracing-state
/// identity without introducing a second TLS or global store.
pub trait TraceStateProvider: NativeConfigProvider {
    fn weak_ref(&self, value: &Self::Value) -> Result<Self::Value, Self::Error>;
    fn same_identity(&self, left: &Self::Value, right: &Self::Value) -> Result<bool, Self::Error>;
    fn none_value(&self) -> Self::Value;
}

/// Provider operations for source trace weak-reference attributes and
/// comparisons. Equality remains fallible because the opaque value may be a
/// native object with provider-defined live/dead behavior.
pub trait TraceWeakRefProvider: TraceStateProvider {
    fn trace_weak_ref(&self, trace: &Self::Value) -> Result<Self::Value, Self::Error>;
    fn weak_ref_equal(&self, left: &Self::Value, right: &Self::Value) -> Result<bool, Self::Error>;
}

/// Provider operations for the source's unsafe trace-stack introspection.
///
/// `trace_parent_lookup` is deliberately one attribute lookup.  The stack
/// helper calls it once for `hasattr` and, when present, once again for the
/// actual `getattr`, preserving both source side effects and arbitrary value
/// identity.  Missing `parent_trace` must be reported as `AttributeError`;
/// only that class is suppressed by the helper.  The provider owns recursion
/// policy through the required entry guard; no fixed Rust recursion limit is
/// imposed here.
pub trait TraceIntrospectionProvider: TraceStateProvider {
    type TraceRecursionGuard;

    fn trace_recursion_enter(&self) -> Result<Self::TraceRecursionGuard, SourceError>;
    fn trace_parent_lookup(&self, trace: &Self::Value) -> Result<Self::Value, SourceError>;

    fn trace_stack_str(&self, stack: &[Self::Value]) -> Result<String, SourceError>;
}

/// Required provider operations for the source axis-environment queries.
///
/// The provider owns the opaque `axis_sizes` mapping and its protocol
/// behavior.  The helpers deliberately read the context axis environment and
/// its `axis_sizes` attribute exactly once per operation.
pub trait AxisEnvIntrospectionProvider: TraceStateProvider {
    type AxisSizes;

    fn axis_sizes(&self, axis_env: &Self::Value) -> Result<Self::AxisSizes, SourceError>;
    fn axis_sizes_truthy(&self, axis_sizes: &Self::AxisSizes) -> Result<bool, SourceError>;
    fn axis_sizes_keys(
        &self,
        axis_sizes: &Self::AxisSizes,
    ) -> Result<Vec<Self::Value>, SourceError>;
    fn axis_size(
        &self,
        axis_env: &Self::Value,
        axis_name: &Self::Value,
    ) -> Result<Self::Value, SourceError>;
}

/// Required provider operations for the source axis-environment scopes.
///
/// Axis names and name/size pairs stay opaque to the core layer so a native
/// adapter can preserve their iteration order, identity, and provider errors.
/// In particular, `None` for the optional name sets is represented by the
/// Rust `Option` and is not conflated with an empty provider value.
pub trait AxisEnvProvider: TraceStateProvider {
    type NameSizePairs: 'static;
    type AxisNames: 'static;

    fn extend_pure(
        &self,
        axis_env: &Self::Value,
        name_size_pairs: &Self::NameSizePairs,
    ) -> Result<Self::Value, Self::Error>;
    fn add_spmd_axis_names(
        &self,
        axis_env: &Self::Value,
        axis_names: &Self::AxisNames,
    ) -> Result<Self::Value, Self::Error>;
    fn add_explicit_mesh_axis_names(
        &self,
        axis_env: &Self::Value,
        axis_names: &Self::AxisNames,
    ) -> Result<Self::Value, Self::Error>;
    fn remove_explicit_mesh_axis_names(
        &self,
        axis_env: &Self::Value,
        axis_names: &Self::AxisNames,
    ) -> Result<Self::Value, Self::Error>;
}

/// Required native/GC seam for source leak-checking trace scopes. There is no
/// fallback: leak checking cannot claim success without these operations.
pub trait TraceLeakProvider: TraceWeakRefProvider {
    fn check_tracer_leaks_enabled(&self) -> Result<bool, Self::Error>;
    fn invalidate_trace(&self, trace: &Self::Value) -> Result<(), Self::Error>;
    fn dereference_weak(&self, weak: &Self::Value) -> Result<Option<Self::Value>, Self::Error>;
    fn find_leaked_tracers(&self, live_trace: &Self::Value) -> Result<Self::Value, Self::Error>;
    fn value_truthy(&self, value: &Self::Value) -> Result<bool, Self::Error>;
    fn leaked_tracer_error(
        &self,
        live_trace: &Self::Value,
        leaked_tracers: &Self::Value,
    ) -> Result<String, Self::Error>;
}

/// The three config-backed values that form one source tracing context.
pub struct TracingContext<P: TraceStateProvider> {
    provider: Arc<P>,
    trace_state: State<P>,
    trace_state_strong_ref: State<P>,
    axis_env_state: State<P>,
    eval_trace: P::Value,
    top_axis_env: P::Value,
}

impl<P: TraceStateProvider> Clone for TracingContext<P> {
    fn clone(&self) -> Self {
        Self {
            provider: Arc::clone(&self.provider),
            trace_state: self.trace_state.clone(),
            trace_state_strong_ref: self.trace_state_strong_ref.clone(),
            axis_env_state: self.axis_env_state.clone(),
            eval_trace: self.eval_trace.clone(),
            top_axis_env: self.top_axis_env.clone(),
        }
    }
}

impl<P: TraceStateProvider> TracingContext<P> {
    pub fn new(
        config: &Config<P>,
        eval_trace: P::Value,
        top_axis_env: P::Value,
    ) -> Result<Self, ConfigError<P::Error>> {
        let provider = Arc::clone(config.provider());
        let weak_eval_trace = provider
            .weak_ref(&eval_trace)
            .map_err(ConfigError::Provider)?;
        let trace_state = config.register_state(
            "trace_state",
            weak_eval_trace,
            StateOptions {
                metadata: ConfigMetadata {
                    include_in_jit_key: true,
                    ..Default::default()
                },
                ..Default::default()
            },
        )?;
        let trace_state_strong_ref = config.register_state(
            "trace_state_strong_ref",
            eval_trace.clone(),
            StateOptions::default(),
        )?;
        let axis_env_state = config.register_state(
            "axis_env_state",
            top_axis_env.clone(),
            StateOptions {
                metadata: ConfigMetadata {
                    include_in_jit_key: true,
                    include_in_trace_context: true,
                    ..Default::default()
                },
                ..Default::default()
            },
        )?;
        Ok(Self {
            provider,
            trace_state,
            trace_state_strong_ref,
            axis_env_state,
            eval_trace,
            top_axis_env,
        })
    }

    pub fn trace_state(&self) -> &State<P> {
        &self.trace_state
    }

    pub fn trace_state_strong_ref(&self) -> &State<P> {
        &self.trace_state_strong_ref
    }

    pub fn axis_env_state(&self) -> &State<P> {
        &self.axis_env_state
    }

    pub fn trace(&self) -> Result<P::Value, ConfigError<P::Error>> {
        self.trace_state_strong_ref.value()
    }

    pub fn axis_env(&self) -> Result<P::Value, ConfigError<P::Error>> {
        self.axis_env_state.value()
    }

    pub fn is_top_level(&self) -> Result<bool, ConfigError<P::Error>> {
        let trace = self.trace()?;
        if !self
            .provider
            .same_identity(&trace, &self.eval_trace)
            .map_err(ConfigError::Provider)?
        {
            return Ok(false);
        }
        let axis_env = self.axis_env()?;
        self.provider
            .same_identity(&axis_env, &self.top_axis_env)
            .map_err(ConfigError::Provider)
    }

    pub fn is_empty(&self) -> Result<bool, ConfigError<P::Error>> {
        let trace = self.trace()?;
        Ok(self.provider.is_none(&trace))
    }

    /// Test whether a provider value represents the source empty trace.
    pub fn is_none_value(&self, value: &P::Value) -> bool {
        self.provider.is_none(value)
    }

    pub fn set_trace(&self, trace: Option<P::Value>) -> Result<(), ConfigError<P::Error>> {
        let (strong_value, none_value) = match trace {
            Some(value) if self.provider.is_none(&value) => (value.clone(), Some(value)),
            Some(value) => (value, None),
            None => {
                let value = self.provider.none_value();
                (value.clone(), Some(value))
            }
        };
        let weak_source = strong_value.clone();
        self.trace_state_strong_ref
            .set_local(NativeSlot::Value(strong_value))?;
        let weak_value = match none_value {
            Some(value) => value,
            None => self
                .provider
                .weak_ref(&weak_source)
                .map_err(ConfigError::Provider)?,
        };
        self.trace_state.set_local(NativeSlot::Value(weak_value))?;
        Ok(())
    }

    pub fn set_axis_env(&self, axis_env: P::Value) -> Result<(), ConfigError<P::Error>> {
        self.axis_env_state.set_local(NativeSlot::Value(axis_env))
    }

    pub fn reset(&self) -> Result<(), ConfigError<P::Error>> {
        self.trace_state.set_local(NativeSlot::Unset)?;
        self.trace_state_strong_ref.set_local(NativeSlot::Unset)?;
        self.axis_env_state.set_local(NativeSlot::Unset)?;
        Ok(())
    }
}

pub fn tracing_context<P: TraceStateProvider>(
    config: &Config<P>,
    eval_trace: P::Value,
    top_axis_env: P::Value,
) -> Result<TracingContext<P>, ConfigError<P::Error>> {
    TracingContext::new(config, eval_trace, top_axis_env)
}

#[derive(Debug)]
pub enum TraceContextError<E> {
    Config(ConfigError<E>),
    Source(SourceError),
    Core(CoreIrError),
    MissingPrevious,
    MissingSetPrevious,
    MissingAxisPrevious(&'static str),
    MissingTrace,
    OpaqueTraceMissing,
    LeakDetected(String),
}

impl<E: fmt::Display> fmt::Display for TraceContextError<E> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(error) => error.fmt(formatter),
            Self::Source(error) => error.fmt(formatter),
            Self::Core(error) => error.fmt(formatter),
            Self::MissingPrevious => formatter
                .write_str("'TakeCurrentTraceContextManager' object has no attribute 'prev'"),
            Self::MissingSetPrevious => formatter
                .write_str("'SetCurrentTraceContextManager' object has no attribute 'prev'"),
            Self::MissingAxisPrevious(name) => {
                write!(formatter, "'{name}' object has no attribute 'prev'")
            }
            Self::MissingTrace => formatter
                .write_str("'SetCurrentTraceContextManager' object has no attribute 'trace'"),
            Self::OpaqueTraceMissing => Ok(()),
            Self::LeakDetected(message) => formatter.write_str(message),
        }
    }
}

impl<E: Error + 'static> Error for TraceContextError<E> {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Config(error) => Some(error),
            Self::Source(error) => Some(error),
            Self::Core(error) => Some(error),
            Self::MissingPrevious
            | Self::MissingSetPrevious
            | Self::MissingAxisPrevious(_)
            | Self::MissingTrace
            | Self::OpaqueTraceMissing
            | Self::LeakDetected(_) => None,
        }
    }
}

impl<E> From<ConfigError<E>> for TraceContextError<E> {
    fn from(error: ConfigError<E>) -> Self {
        Self::Config(error)
    }
}

impl<E> From<SourceError> for TraceContextError<E> {
    fn from(error: SourceError) -> Self {
        Self::Source(error)
    }
}

/// Source `take_current_trace` context manager over the injected tracing
/// states. Manual entry has no implicit Drop restoration.
type SharedTracePrevious<P> = Arc<RwLock<Option<Arc<Option<<P as NativeConfigProvider>::Value>>>>>;
type SharedAxisPrevious<P> = Arc<RwLock<Option<Arc<<P as NativeConfigProvider>::Value>>>>;

pub struct TakeCurrentTraceContextManager<P: TraceStateProvider> {
    context: TracingContext<P>,
    prev: SharedTracePrevious<P>,
}

impl<P: TraceStateProvider> Clone for TakeCurrentTraceContextManager<P> {
    fn clone(&self) -> Self {
        Self {
            context: self.context.clone(),
            prev: Arc::clone(&self.prev),
        }
    }
}

impl<P: TraceStateProvider> TakeCurrentTraceContextManager<P> {
    pub fn new(context: TracingContext<P>) -> Self {
        Self {
            context,
            prev: Arc::new(RwLock::new(None)),
        }
    }

    pub fn enter(&mut self) -> Result<Option<P::Value>, TraceContextError<P::Error>> {
        let current = self.context.trace().map_err(TraceContextError::Config)?;
        let previous = if self.context.provider.is_none(&current) {
            None
        } else {
            Some(current)
        };
        let previous_handle = Arc::new(previous.clone());
        let old_previous = {
            let mut previous_slot = self.prev.write().expect("trace context lock poisoned");
            (*previous_slot).replace(previous_handle)
        };
        drop(old_previous);
        self.context
            .set_trace(None)
            .map_err(TraceContextError::Config)?;
        Ok(previous)
    }

    pub fn exit(
        &mut self,
        _exc_type: Option<&P::Value>,
        _exc_value: Option<&P::Value>,
        _traceback: Option<&P::Value>,
    ) -> Result<(), TraceContextError<P::Error>> {
        let previous_handle = {
            let previous_slot = self.prev.read().expect("trace context lock poisoned");
            previous_slot
                .as_ref()
                .ok_or(TraceContextError::MissingPrevious)?
                .clone()
        };
        let previous = (*previous_handle).clone();
        self.context
            .set_trace(previous)
            .map_err(TraceContextError::Config)
    }

    pub fn context(&self) -> &TracingContext<P> {
        &self.context
    }
}

pub fn take_current_trace<P: TraceStateProvider>(
    context: TracingContext<P>,
) -> TakeCurrentTraceContextManager<P> {
    TakeCurrentTraceContextManager::new(context)
}

/// Source `set_current_trace` context manager. Leak checking is delegated to
/// required provider hooks and never treated as an empty-success fallback.
pub struct SetCurrentTraceContextManager<P: TraceLeakProvider> {
    context: TracingContext<P>,
    trace: Arc<RwLock<Option<Arc<P::Value>>>>,
    check_leaks: bool,
    prev: SharedTracePrevious<P>,
}

impl<P: TraceLeakProvider> Clone for SetCurrentTraceContextManager<P> {
    fn clone(&self) -> Self {
        Self {
            context: self.context.clone(),
            trace: Arc::clone(&self.trace),
            check_leaks: self.check_leaks,
            prev: Arc::clone(&self.prev),
        }
    }
}

impl<P: TraceLeakProvider> SetCurrentTraceContextManager<P> {
    pub fn new(context: TracingContext<P>, trace: P::Value, check_leaks: bool) -> Self {
        Self {
            context,
            trace: Arc::new(RwLock::new(Some(Arc::new(trace)))),
            check_leaks,
            prev: Arc::new(RwLock::new(None)),
        }
    }

    pub fn enter(&mut self) -> Result<(), TraceContextError<P::Error>> {
        let current = self.context.trace().map_err(TraceContextError::Config)?;
        let previous = if self.context.provider.is_none(&current) {
            None
        } else {
            Some(current)
        };
        let previous_handle = Arc::new(previous);
        let old_previous = {
            let mut previous_slot = self.prev.write().expect("trace context lock poisoned");
            (*previous_slot).replace(previous_handle)
        };
        drop(old_previous);

        let trace = {
            let trace_slot = self.trace.read().expect("trace context lock poisoned");
            trace_slot
                .as_ref()
                .cloned()
                .ok_or(TraceContextError::MissingTrace)?
        };
        let next = if self.context.provider.is_none(&trace) {
            None
        } else {
            Some((*trace).clone())
        };
        self.context
            .set_trace(next)
            .map_err(TraceContextError::Config)
    }

    pub fn exit(
        &mut self,
        _exc_type: Option<&P::Value>,
        _exc_value: Option<&P::Value>,
        _traceback: Option<&P::Value>,
    ) -> Result<(), TraceContextError<P::Error>> {
        let previous_handle = {
            let previous_slot = self.prev.read().expect("trace context lock poisoned");
            previous_slot
                .as_ref()
                .ok_or(TraceContextError::MissingSetPrevious)?
                .clone()
        };
        let previous = (*previous_handle).clone();
        self.context
            .set_trace(previous)
            .map_err(TraceContextError::Config)?;

        if !self.check_leaks {
            return Ok(());
        }
        let check_enabled = self
            .context
            .provider
            .check_tracer_leaks_enabled()
            .map_err(ConfigError::Provider)
            .map_err(TraceContextError::Config)?;
        if !check_enabled {
            return Ok(());
        }

        {
            let trace_handle = {
                let trace_slot = self.trace.read().expect("trace context lock poisoned");
                trace_slot
                    .as_ref()
                    .cloned()
                    .ok_or(TraceContextError::MissingTrace)?
            };
            let trace = &*trace_handle;
            self.context
                .provider
                .invalidate_trace(trace)
                .map_err(ConfigError::Provider)
                .map_err(TraceContextError::Config)?;
        }
        let weak_trace = {
            let trace_handle = {
                let trace_slot = self.trace.read().expect("trace context lock poisoned");
                trace_slot
                    .as_ref()
                    .cloned()
                    .ok_or(TraceContextError::MissingTrace)?
            };
            let trace = &*trace_handle;
            self.context
                .provider
                .trace_weak_ref(trace)
                .map_err(ConfigError::Provider)
                .map_err(TraceContextError::Config)?
        };
        // Match ``del self.trace`` only after both source operations above
        // succeed, so provider failures preserve the attribute for retry.
        let removed_trace = {
            let mut trace_slot = self.trace.write().expect("trace context lock poisoned");
            trace_slot.take()
        };
        if removed_trace.is_none() {
            return Err(TraceContextError::MissingTrace);
        }
        drop(removed_trace);
        let Some(live_trace) = self
            .context
            .provider
            .dereference_weak(&weak_trace)
            .map_err(ConfigError::Provider)
            .map_err(TraceContextError::Config)?
        else {
            return Ok(());
        };
        let leaked_tracers = self
            .context
            .provider
            .find_leaked_tracers(&live_trace)
            .map_err(ConfigError::Provider)
            .map_err(TraceContextError::Config)?;
        if self
            .context
            .provider
            .value_truthy(&leaked_tracers)
            .map_err(ConfigError::Provider)
            .map_err(TraceContextError::Config)?
        {
            let message = self
                .context
                .provider
                .leaked_tracer_error(&live_trace, &leaked_tracers)
                .map_err(ConfigError::Provider)
                .map_err(TraceContextError::Config)?;
            return Err(TraceContextError::LeakDetected(message));
        }
        Ok(())
    }

    pub fn context(&self) -> &TracingContext<P> {
        &self.context
    }
}

pub fn set_current_trace<P: TraceLeakProvider>(
    context: TracingContext<P>,
    trace: P::Value,
    check_leaks: bool,
) -> SetCurrentTraceContextManager<P> {
    SetCurrentTraceContextManager::new(context, trace, check_leaks)
}

fn save_axis_previous<P: AxisEnvProvider>(
    context: &TracingContext<P>,
    previous: &SharedAxisPrevious<P>,
) -> Result<P::Value, TraceContextError<P::Error>> {
    let current = context.axis_env().map_err(TraceContextError::Config)?;
    let current_for_caller = current.clone();
    let previous_handle = Arc::new(current);
    let old_previous = {
        let mut previous_slot = previous.write().expect("trace context lock poisoned");
        (*previous_slot).replace(previous_handle)
    };
    drop(old_previous);
    Ok(current_for_caller)
}

/// Source `extend_axis_env_nd` context manager.
pub struct ExtendAxisEnvNdContextManager<P: AxisEnvProvider> {
    context: TracingContext<P>,
    prev: SharedAxisPrevious<P>,
    name_size_pairs: Arc<P::NameSizePairs>,
}

impl<P: AxisEnvProvider> Clone for ExtendAxisEnvNdContextManager<P> {
    fn clone(&self) -> Self {
        Self {
            context: self.context.clone(),
            prev: Arc::clone(&self.prev),
            name_size_pairs: Arc::clone(&self.name_size_pairs),
        }
    }
}

impl<P: AxisEnvProvider> ExtendAxisEnvNdContextManager<P> {
    pub fn new(context: TracingContext<P>, name_size_pairs: P::NameSizePairs) -> Self {
        Self {
            context,
            prev: Arc::new(RwLock::new(None)),
            name_size_pairs: Arc::new(name_size_pairs),
        }
    }

    pub fn enter(&mut self) -> Result<(), TraceContextError<P::Error>> {
        let current = save_axis_previous(&self.context, &self.prev)?;
        let next = self
            .context
            .provider
            .extend_pure(&current, &self.name_size_pairs)
            .map_err(ConfigError::Provider)
            .map_err(TraceContextError::Config)?;
        self.context
            .set_axis_env(next)
            .map_err(TraceContextError::Config)
    }

    pub fn exit(&mut self) -> Result<(), TraceContextError<P::Error>> {
        let previous_handle = {
            let previous_slot = self.prev.read().expect("trace context lock poisoned");
            previous_slot
                .as_ref()
                .ok_or(TraceContextError::MissingAxisPrevious(
                    "ExtendAxisEnvNdContextManager",
                ))?
                .clone()
        };
        let previous = (*previous_handle).clone();
        self.context
            .set_axis_env(previous)
            .map_err(TraceContextError::Config)
    }

    pub fn context(&self) -> &TracingContext<P> {
        &self.context
    }
}

/// Source `add_spmd_axis_names` context manager.
pub struct AddSpmdAxisNamesContextManager<P: AxisEnvProvider> {
    context: TracingContext<P>,
    prev: SharedAxisPrevious<P>,
    axis_names: Arc<Option<P::AxisNames>>,
}

impl<P: AxisEnvProvider> Clone for AddSpmdAxisNamesContextManager<P> {
    fn clone(&self) -> Self {
        Self {
            context: self.context.clone(),
            prev: Arc::clone(&self.prev),
            axis_names: Arc::clone(&self.axis_names),
        }
    }
}

impl<P: AxisEnvProvider> AddSpmdAxisNamesContextManager<P> {
    pub fn new(context: TracingContext<P>, axis_names: Option<P::AxisNames>) -> Self {
        Self {
            context,
            prev: Arc::new(RwLock::new(None)),
            axis_names: Arc::new(axis_names),
        }
    }

    pub fn enter(&mut self) -> Result<(), TraceContextError<P::Error>> {
        let current = save_axis_previous(&self.context, &self.prev)?;
        let Some(axis_names) = self.axis_names.as_ref() else {
            return Ok(());
        };
        let next = self
            .context
            .provider
            .add_spmd_axis_names(&current, axis_names)
            .map_err(ConfigError::Provider)
            .map_err(TraceContextError::Config)?;
        self.context
            .set_axis_env(next)
            .map_err(TraceContextError::Config)
    }

    pub fn exit(&mut self) -> Result<(), TraceContextError<P::Error>> {
        let previous_handle = {
            let previous_slot = self.prev.read().expect("trace context lock poisoned");
            previous_slot
                .as_ref()
                .ok_or(TraceContextError::MissingAxisPrevious(
                    "AddSpmdAxisNamesContextManager",
                ))?
                .clone()
        };
        let previous = (*previous_handle).clone();
        self.context
            .set_axis_env(previous)
            .map_err(TraceContextError::Config)
    }

    pub fn context(&self) -> &TracingContext<P> {
        &self.context
    }
}

/// Source `add_explicit_mesh_axis_names` context manager.
pub struct AddExplicitMeshAxisNamesContextManager<P: AxisEnvProvider> {
    context: TracingContext<P>,
    prev: SharedAxisPrevious<P>,
    axis_names: Arc<Option<P::AxisNames>>,
}

impl<P: AxisEnvProvider> Clone for AddExplicitMeshAxisNamesContextManager<P> {
    fn clone(&self) -> Self {
        Self {
            context: self.context.clone(),
            prev: Arc::clone(&self.prev),
            axis_names: Arc::clone(&self.axis_names),
        }
    }
}

impl<P: AxisEnvProvider> AddExplicitMeshAxisNamesContextManager<P> {
    pub fn new(context: TracingContext<P>, axis_names: Option<P::AxisNames>) -> Self {
        Self {
            context,
            prev: Arc::new(RwLock::new(None)),
            axis_names: Arc::new(axis_names),
        }
    }

    pub fn enter(&mut self) -> Result<(), TraceContextError<P::Error>> {
        let current = save_axis_previous(&self.context, &self.prev)?;
        let Some(axis_names) = self.axis_names.as_ref() else {
            return Ok(());
        };
        let next = self
            .context
            .provider
            .add_explicit_mesh_axis_names(&current, axis_names)
            .map_err(ConfigError::Provider)
            .map_err(TraceContextError::Config)?;
        self.context
            .set_axis_env(next)
            .map_err(TraceContextError::Config)
    }

    pub fn exit(&mut self) -> Result<(), TraceContextError<P::Error>> {
        let previous_handle = {
            let previous_slot = self.prev.read().expect("trace context lock poisoned");
            previous_slot
                .as_ref()
                .ok_or(TraceContextError::MissingAxisPrevious(
                    "AddExplicitMeshAxisNamesContextManager",
                ))?
                .clone()
        };
        let previous = (*previous_handle).clone();
        self.context
            .set_axis_env(previous)
            .map_err(TraceContextError::Config)
    }

    pub fn context(&self) -> &TracingContext<P> {
        &self.context
    }
}

/// Source `remove_explicit_mesh_axis_names` context manager.
pub struct RemoveExplicitMeshAxisNamesContextManager<P: AxisEnvProvider> {
    context: TracingContext<P>,
    prev: SharedAxisPrevious<P>,
    axis_names: Arc<Option<P::AxisNames>>,
}

impl<P: AxisEnvProvider> Clone for RemoveExplicitMeshAxisNamesContextManager<P> {
    fn clone(&self) -> Self {
        Self {
            context: self.context.clone(),
            prev: Arc::clone(&self.prev),
            axis_names: Arc::clone(&self.axis_names),
        }
    }
}

impl<P: AxisEnvProvider> RemoveExplicitMeshAxisNamesContextManager<P> {
    pub fn new(context: TracingContext<P>, axis_names: Option<P::AxisNames>) -> Self {
        Self {
            context,
            prev: Arc::new(RwLock::new(None)),
            axis_names: Arc::new(axis_names),
        }
    }

    pub fn enter(&mut self) -> Result<(), TraceContextError<P::Error>> {
        let current = save_axis_previous(&self.context, &self.prev)?;
        let Some(axis_names) = self.axis_names.as_ref() else {
            return Ok(());
        };
        let next = self
            .context
            .provider
            .remove_explicit_mesh_axis_names(&current, axis_names)
            .map_err(ConfigError::Provider)
            .map_err(TraceContextError::Config)?;
        self.context
            .set_axis_env(next)
            .map_err(TraceContextError::Config)
    }

    pub fn exit(&mut self) -> Result<(), TraceContextError<P::Error>> {
        let previous_handle = {
            let previous_slot = self.prev.read().expect("trace context lock poisoned");
            previous_slot
                .as_ref()
                .ok_or(TraceContextError::MissingAxisPrevious(
                    "RemoveExplicitMeshAxisNamesContextManager",
                ))?
                .clone()
        };
        let previous = (*previous_handle).clone();
        self.context
            .set_axis_env(previous)
            .map_err(TraceContextError::Config)
    }

    pub fn context(&self) -> &TracingContext<P> {
        &self.context
    }
}

pub fn extend_axis_env_nd<P: AxisEnvProvider>(
    context: TracingContext<P>,
    name_size_pairs: P::NameSizePairs,
) -> ExtendAxisEnvNdContextManager<P> {
    ExtendAxisEnvNdContextManager::new(context, name_size_pairs)
}

pub fn add_spmd_axis_names<P: AxisEnvProvider>(
    context: TracingContext<P>,
    axis_names: Option<P::AxisNames>,
) -> AddSpmdAxisNamesContextManager<P> {
    AddSpmdAxisNamesContextManager::new(context, axis_names)
}

pub fn add_explicit_mesh_axis_names<P: AxisEnvProvider>(
    context: TracingContext<P>,
    axis_names: Option<P::AxisNames>,
) -> AddExplicitMeshAxisNamesContextManager<P> {
    AddExplicitMeshAxisNamesContextManager::new(context, axis_names)
}

pub fn remove_explicit_mesh_axis_names<P: AxisEnvProvider>(
    context: TracingContext<P>,
    axis_names: Option<P::AxisNames>,
) -> RemoveExplicitMeshAxisNamesContextManager<P> {
    RemoveExplicitMeshAxisNamesContextManager::new(context, axis_names)
}

/// Return the current axis environment from the supplied tracing context.
pub fn get_axis_env<P: TraceStateProvider>(
    context: &TracingContext<P>,
) -> Result<P::Value, ConfigError<P::Error>> {
    context.axis_env()
}

/// Whether the current axis environment has any named axes.
pub fn nonempty_axis_env<P: AxisEnvIntrospectionProvider>(
    context: &TracingContext<P>,
) -> Result<bool, TraceContextError<P::Error>> {
    let axis_sizes = {
        let axis_env = context.axis_env().map_err(TraceContextError::Config)?;
        context
            .provider
            .axis_sizes(&axis_env)
            .map_err(TraceContextError::Source)?
    };
    context
        .provider
        .axis_sizes_truthy(&axis_sizes)
        .map_err(TraceContextError::Source)
}

/// Return axis names in the source mapping's insertion order.
pub fn unsafe_get_axis_names<P: AxisEnvIntrospectionProvider>(
    context: &TracingContext<P>,
) -> Result<Vec<P::Value>, TraceContextError<P::Error>> {
    let axis_sizes = {
        let axis_env = context.axis_env().map_err(TraceContextError::Config)?;
        context
            .provider
            .axis_sizes(&axis_env)
            .map_err(TraceContextError::Source)?
    };
    context
        .provider
        .axis_sizes_keys(&axis_sizes)
        .map_err(TraceContextError::Source)
}

/// Return one axis size through the provider's source `axis_size` operation.
pub fn axis_frame<P: AxisEnvIntrospectionProvider>(
    context: &TracingContext<P>,
    axis_name: &P::Value,
) -> Result<P::Value, TraceContextError<P::Error>> {
    let axis_env = context.axis_env().map_err(TraceContextError::Config)?;
    context
        .provider
        .axis_size(&axis_env, axis_name)
        .map_err(TraceContextError::Source)
}

/// Whether the tracing state is empty or already at the top-level context.
/// The source short-circuits the top-level probe when the state is empty.
pub fn trace_state_clean<P: TraceStateProvider>(
    context: &TracingContext<P>,
) -> Result<bool, ConfigError<P::Error>> {
    if context.is_empty()? {
        return Ok(true);
    }
    context.is_top_level()
}

/// Reset non-top-level tracing state and report whether it was already clean.
pub fn reset_trace_state<P: TraceStateProvider>(
    context: &TracingContext<P>,
) -> Result<bool, ConfigError<P::Error>> {
    if context.is_top_level()? {
        Ok(true)
    } else {
        context.reset()?;
        Ok(false)
    }
}

struct OpaqueTraceStateInner<P: TraceWeakRefProvider> {
    provider: Arc<P>,
    trace_ref: RwLock<Arc<P::Value>>,
}

/// Opaque source comparison token for the current tracing state.
///
/// This intentionally has no infallible `Eq`/`Hash` implementation: the
/// source object is unhashable and provider weak-reference equality can fail.
/// Clones share the mutable trace-reference slot, matching source attribute
/// aliasing without holding a provider value under the lock during callbacks.
pub struct OpaqueTraceState<P: TraceWeakRefProvider> {
    inner: Arc<OpaqueTraceStateInner<P>>,
}

impl<P: TraceWeakRefProvider> Clone for OpaqueTraceState<P> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl<P: TraceWeakRefProvider> OpaqueTraceState<P> {
    pub fn new(provider: Arc<P>, trace_ref: P::Value) -> Self {
        Self {
            inner: Arc::new(OpaqueTraceStateInner {
                provider,
                trace_ref: RwLock::new(Arc::new(trace_ref)),
            }),
        }
    }

    pub fn set_trace_ref(&self, trace_ref: P::Value) {
        let replacement = Arc::new(trace_ref);
        let old = {
            let mut current = self
                .inner
                .trace_ref
                .write()
                .expect("opaque trace state lock poisoned");
            std::mem::replace(&mut *current, replacement)
        };
        drop(old);
    }

    fn trace_ref_handle(&self) -> Arc<P::Value> {
        self.inner
            .trace_ref
            .read()
            .expect("opaque trace state lock poisoned")
            .clone()
    }

    pub fn same(&self, other: &Self) -> Result<bool, ConfigError<P::Error>> {
        let left = self.trace_ref_handle();
        let right = other.trace_ref_handle();
        self.inner
            .provider
            .weak_ref_equal(&left, &right)
            .map_err(ConfigError::Provider)
    }

    /// Shared source identity token used by identity-aware containers.
    pub fn source_identity(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    pub fn trace_ref(&self) -> Arc<P::Value> {
        self.trace_ref_handle()
    }
}

impl<P: TraceWeakRefProvider> super::util::HashProtocol for OpaqueTraceState<P> {
    fn source_hash(&self) -> Result<u64, SourceError> {
        Err(SourceError::new(
            SourceErrorClass::TypeError,
            "unhashable type: 'OpaqueTraceState'",
        ))
    }

    fn source_identity_token(&self) -> u64 {
        Arc::as_ptr(&self.inner) as usize as u64
    }
}

pub fn opaque_trace_state<P: TraceWeakRefProvider>(
    provider: Arc<P>,
    trace_ref: P::Value,
) -> OpaqueTraceState<P> {
    OpaqueTraceState::new(provider, trace_ref)
}

pub fn get_opaque_trace_state<P: TraceWeakRefProvider>(
    context: &TracingContext<P>,
    _convention: Option<&P::Value>,
) -> Result<OpaqueTraceState<P>, TraceContextError<P::Error>> {
    // The source deliberately reads trace twice: the assertion checks the
    // first value, while `_weakref` is fetched from the second value.
    let first = context.trace().map_err(TraceContextError::Config)?;
    if context.provider.is_none(&first) {
        return Err(TraceContextError::OpaqueTraceMissing);
    }
    drop(first);
    let second = context.trace().map_err(TraceContextError::Config)?;
    let trace_ref = context
        .provider
        .trace_weak_ref(&second)
        .map_err(ConfigError::Provider)
        .map_err(TraceContextError::Config)?;
    Ok(OpaqueTraceState::new(
        Arc::clone(&context.provider),
        trace_ref,
    ))
}

pub fn unsafe_get_current_trace<P: TraceStateProvider>(
    context: &TracingContext<P>,
) -> Result<P::Value, ConfigError<P::Error>> {
    context.trace()
}

struct TraceRecursionGuards<G> {
    guards: Vec<G>,
}

impl<G> TraceRecursionGuards<G> {
    fn new() -> Self {
        Self { guards: Vec::new() }
    }

    fn push(&mut self, guard: G) {
        self.guards.push(guard);
    }
}

impl<G> Drop for TraceRecursionGuards<G> {
    fn drop(&mut self) {
        while let Some(guard) = self.guards.pop() {
            drop(guard);
        }
    }
}

/// Return the source trace stack in parent-before-child order.
///
/// Python's implementation performs `hasattr(trace, "parent_trace")` and
/// then reads `trace.parent_trace` again.  The first lookup value is dropped
/// before the second lookup so provider-owned temporary values have the same
/// lifetime boundary.  Each logical recursive frame retains its provider
/// guard until return, so guard drops follow source frame unwinding.
pub fn unsafe_get_trace_stack<P: TraceIntrospectionProvider>(
    context: &TracingContext<P>,
    trace: &P::Value,
) -> Result<Vec<P::Value>, TraceContextError<P::Error>> {
    let mut current = trace.clone();
    let mut child_to_parent = Vec::new();
    let mut recursion_guards = TraceRecursionGuards::new();

    loop {
        recursion_guards.push(
            context
                .provider
                .trace_recursion_enter()
                .map_err(TraceContextError::Source)?,
        );
        let parent_probe = match context.provider.trace_parent_lookup(&current) {
            Ok(parent) => Some(parent),
            Err(error) if error.class == SourceErrorClass::AttributeError => None,
            Err(error) => return Err(TraceContextError::Source(error)),
        };
        let Some(parent_probe) = parent_probe else {
            child_to_parent.push(current);
            break;
        };
        drop(parent_probe);

        let parent = context
            .provider
            .trace_parent_lookup(&current)
            .map_err(TraceContextError::Source)?;
        child_to_parent.push(current);
        current = parent;
    }

    child_to_parent.reverse();
    Ok(child_to_parent)
}

/// Whether the current trace stack string contains the source JIT marker.
pub fn unsafe_am_i_under_a_jit<P: TraceIntrospectionProvider>(
    context: &TracingContext<P>,
) -> Result<bool, TraceContextError<P::Error>> {
    let stack = {
        let trace = context.trace().map_err(TraceContextError::Config)?;
        unsafe_get_trace_stack(context, &trace)?
    };
    let rendered = context
        .provider
        .trace_stack_str(&stack)
        .map_err(TraceContextError::Source)?;
    Ok(rendered.contains("DynamicJaxprTrace"))
}

/// Whether the current trace stack string contains the source vmap marker.
pub fn unsafe_am_i_under_a_vmap<P: TraceIntrospectionProvider>(
    context: &TracingContext<P>,
) -> Result<bool, TraceContextError<P::Error>> {
    let stack = {
        let trace = context.trace().map_err(TraceContextError::Config)?;
        unsafe_get_trace_stack(context, &trace)?
    };
    let rendered = context
        .provider
        .trace_stack_str(&stack)
        .map_err(TraceContextError::Source)?;
    Ok(rendered.contains("BatchTrace"))
}

pub fn find_top_trace<P: TraceStateProvider, T>(
    context: &TracingContext<P>,
    _ignored: T,
) -> Result<P::Value, ConfigError<P::Error>> {
    unsafe_get_current_trace(context)
}

#[derive(Debug)]
struct TraceTagIdentity {
    _marker: u8,
}

/// Identity-bearing tag used by trace metadata and transformation caches.
///
/// Cloning aliases one allocation; construction creates a distinct tag.  The
/// weak handle permits metadata users to observe the source object's lifetime
/// without retaining it.
#[derive(Clone, Debug)]
pub struct TraceTag {
    inner: Arc<TraceTagIdentity>,
}

#[derive(Clone)]
pub struct TraceTagWeak {
    inner: Weak<TraceTagIdentity>,
}

impl TraceTag {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(TraceTagIdentity { _marker: 0 }),
        }
    }

    pub fn weak(&self) -> TraceTagWeak {
        TraceTagWeak {
            inner: Arc::downgrade(&self.inner),
        }
    }

    pub fn same_identity(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    pub fn allocation_id(&self) -> usize {
        Arc::as_ptr(&self.inner) as usize
    }
}

impl Default for TraceTag {
    fn default() -> Self {
        Self::new()
    }
}

impl PartialEq for TraceTag {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl Eq for TraceTag {}

impl std::hash::Hash for TraceTag {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        TypeId::of::<Self>().hash(state);
    }
}

impl TraceTagWeak {
    pub fn upgrade(&self) -> Option<TraceTag> {
        self.inner.upgrade().map(|inner| TraceTag { inner })
    }

    pub fn same_identity(&self, other: &Self) -> bool {
        self.inner.ptr_eq(&other.inner)
    }
}

/// Shared state embedded in one concrete trace owner allocation.
///
/// The weak handle is initialized by [`TraceRef::new_cyclic`] and points at
/// the owner allocation itself, never at a separately allocated base state.
pub struct TraceBase<O: ?Sized + 'static> {
    invalidated: AtomicBool,
    requires_low: AtomicBool,
    weak: Weak<O>,
}

impl<O: TraceOwner> TraceBase<O> {
    pub fn new(weak: Weak<O>) -> Self {
        Self {
            invalidated: AtomicBool::new(false),
            requires_low: AtomicBool::new(true),
            weak,
        }
    }

    pub fn invalidate(&self) {
        self.invalidated.store(true, Ordering::Release);
    }

    pub fn is_valid(&self) -> bool {
        !self.invalidated.load(Ordering::Acquire)
    }

    pub fn requires_low(&self) -> bool {
        self.requires_low.load(Ordering::Acquire)
    }

    pub fn set_requires_low(&self, value: bool) {
        self.requires_low.store(value, Ordering::Release);
    }

    pub fn weak(&self) -> TraceWeak<O> {
        TraceWeak {
            inner: self.weak.clone(),
        }
    }
}

/// Concrete-owner extension point for the bounded Trace base slice.
///
/// Dispatch methods that require the future tracer/Primitive ABI are
/// intentionally not part of this trait yet.  Owners may override
/// `invalidate` just as source derived traces do.
pub trait TraceOwner: Sized + 'static {
    fn trace_base(&self) -> &TraceBase<Self>;

    fn source_name(&self) -> &str {
        "Trace"
    }

    fn source_type_repr(&self) -> String {
        "<class 'jax._src.core.Trace'>".to_owned()
    }

    fn trace_main_tag(&self) -> Result<Option<TraceTagValue>, SourceError> {
        Ok(None)
    }

    fn invalidate(&self) {
        self.trace_base().invalidate();
    }
}

/// Typed dispatch extension for one concrete trace owner.
///
/// The associated value intentionally has no `Send`, `Sync`, or `Clone`
/// bound.  This keeps the provider boundary compatible with source tracer
/// values while leaving erased tracing and cross-thread transport outside the
/// bounded core slice.
pub trait TraceDispatchOwner: TraceOwner {
    type Value;

    fn stage_value(&self, _value: Self::Value) -> Result<Self::Value, SourceError> {
        Err(trace_not_implemented_error())
    }

    fn process_primitive(
        &self,
        _primitive: &Primitive,
        _tracers: &[Self::Value],
        _params: JaxprParams,
    ) -> Result<Self::Value, SourceError> {
        Err(trace_not_implemented_error())
    }

    fn process_custom_jvp_call(
        &self,
        _primitive: &Primitive,
        _fun: Self::Value,
        _jvp: Self::Value,
        _tracers: &[Self::Value],
        _symbolic_zeros: bool,
    ) -> Result<Self::Value, SourceError> {
        Err(trace_custom_call_error(
            &self.source_type_repr(),
            "process_custom_jvp_call",
            "custom_jvp",
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn process_custom_vjp_call(
        &self,
        _primitive: &Primitive,
        _fun: Self::Value,
        _fwd: Self::Value,
        _bwd: Self::Value,
        _tracers: &[Self::Value],
        _out_trees: Self::Value,
        _symbolic_zeros: bool,
    ) -> Result<Self::Value, SourceError> {
        Err(trace_custom_call_error(
            &self.source_type_repr(),
            "process_custom_vjp_call",
            "custom_vjp",
        ))
    }
}

/// Required operations used by the source `EvalTrace` implementation.
///
/// The Python implementation delegates array recognition, lowering, argument
/// checks, key-reuse instrumentation, wrapped-call invocation, and current
/// trace installation to surrounding runtime objects.  These operations are
/// therefore explicit rather than silently becoming eager host execution.
/// A concrete adapter should implement [`Self::with_current_trace`] with the
/// existing `set_current_trace` context machinery.
pub trait EvalTraceProvider: Send + Sync {
    fn is_array(&self, value: &CoreIrValue) -> bool;

    fn full_lower(&self, value: &CoreIrValue) -> Result<CoreIrValue, SourceError>;

    fn check_eval_args(&self, args: &[CoreIrValue]) -> Result<(), SourceError>;

    fn debug_key_reuse(&self) -> bool;

    fn call_impl(
        &self,
        primitive: &Primitive,
        args: &[CoreIrValue],
        params: &JaxprParams,
    ) -> Result<CoreIrValue, SourceError>;

    fn call_impl_with_key_reuse(
        &self,
        primitive: &Primitive,
        args: &[CoreIrValue],
        params: &JaxprParams,
    ) -> Result<CoreIrValue, SourceError>;

    fn call_wrapped(
        &self,
        fun: &CoreIrValue,
        tracers: &[CoreIrValue],
    ) -> Result<CoreIrValue, SourceError>;

    fn with_current_trace(
        &self,
        trace: CoreIrValue,
        operation: &mut dyn FnMut() -> Result<CoreIrValue, SourceError>,
    ) -> Result<CoreIrValue, SourceError>;
}

/// The source evaluation trace.  It performs only the orchestration owned by
/// `core.py`; all Python-array and runtime-specific operations remain on the
/// required provider boundary above.
pub struct EvalTrace<P: EvalTraceProvider + 'static> {
    base: TraceBase<Self>,
    provider: Arc<P>,
}

impl<P: EvalTraceProvider + 'static> EvalTrace<P> {
    pub fn new(provider: Arc<P>) -> TraceRef<Self> {
        TraceRef::new_cyclic(|weak| Self {
            base: TraceBase::new(weak),
            provider: Arc::clone(&provider),
        })
    }

    pub fn provider(&self) -> Arc<P> {
        Arc::clone(&self.provider)
    }

    fn current_trace_value(&self) -> Result<CoreIrValue, SourceError> {
        let trace = self.trace_base().weak().upgrade().ok_or_else(|| {
            SourceError::new(
                SourceErrorClass::RuntimeError,
                "EvalTrace owner is no longer alive",
            )
        })?;
        Ok(Arc::new(trace))
    }
}

impl<P: EvalTraceProvider + 'static> TraceOwner for EvalTrace<P> {
    fn trace_base(&self) -> &TraceBase<Self> {
        &self.base
    }

    fn source_name(&self) -> &str {
        "EvalTrace"
    }

    fn source_type_repr(&self) -> String {
        "<class 'jax._src.core.EvalTrace'>".to_owned()
    }
}

impl<P: EvalTraceProvider + 'static> TraceDispatchOwner for EvalTrace<P> {
    type Value = CoreIrValue;

    fn stage_value(&self, value: Self::Value) -> Result<Self::Value, SourceError> {
        if self.provider.is_array(&value) {
            return Ok(value);
        }
        let primitive = eval_stage_primitive();
        self.process_primitive(&primitive, &[value], empty_jaxpr_params())
    }

    fn process_primitive(
        &self,
        primitive: &Primitive,
        tracers: &[Self::Value],
        params: JaxprParams,
    ) -> Result<Self::Value, SourceError> {
        let trace = self.current_trace_value()?;
        let provider = Arc::clone(&self.provider);
        let mut operation = || {
            if provider.debug_key_reuse() {
                provider.call_impl_with_key_reuse(primitive, tracers, &params)
            } else {
                let lowered = tracers
                    .iter()
                    .map(|value| provider.full_lower(value))
                    .collect::<Result<Vec<_>, _>>()?;
                provider.check_eval_args(&lowered)?;
                provider.call_impl(primitive, &lowered, &params)
            }
        };
        provider.with_current_trace(trace, &mut operation)
    }

    fn process_custom_jvp_call(
        &self,
        _primitive: &Primitive,
        fun: Self::Value,
        _jvp: Self::Value,
        tracers: &[Self::Value],
        _symbolic_zeros: bool,
    ) -> Result<Self::Value, SourceError> {
        let trace = self.current_trace_value()?;
        let provider = Arc::clone(&self.provider);
        let mut operation = || provider.call_wrapped(&fun, tracers);
        provider.with_current_trace(trace, &mut operation)
    }

    fn process_custom_vjp_call(
        &self,
        _primitive: &Primitive,
        fun: Self::Value,
        _fwd: Self::Value,
        _bwd: Self::Value,
        tracers: &[Self::Value],
        _out_trees: Self::Value,
        _symbolic_zeros: bool,
    ) -> Result<Self::Value, SourceError> {
        let trace = self.current_trace_value()?;
        let provider = Arc::clone(&self.provider);
        let mut operation = || provider.call_wrapped(&fun, tracers);
        provider.with_current_trace(trace, &mut operation)
    }
}

fn empty_jaxpr_params() -> JaxprParams {
    Arc::new(RwLock::new(IndexMap::new()))
}

static EVAL_STAGE_PRIMITIVE: OnceLock<Primitive> = OnceLock::new();

pub fn eval_stage_primitive() -> Primitive {
    EVAL_STAGE_PRIMITIVE
        .get_or_init(|| Primitive::new("stage"))
        .clone()
}

pub fn eval_trace<P: EvalTraceProvider + 'static>(provider: Arc<P>) -> TraceRef<EvalTrace<P>> {
    EvalTrace::new(provider)
}

/// Strong identity-bearing handle for one concrete Trace owner.
pub struct TraceRef<O: TraceOwner> {
    inner: Arc<O>,
}

impl<O: TraceOwner> Clone for TraceRef<O> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

/// Weak handle to the same concrete owner allocation as [`TraceRef`].
pub struct TraceWeak<O: TraceOwner> {
    inner: Weak<O>,
}

impl<O: TraceOwner> Clone for TraceWeak<O> {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
        }
    }
}

impl<O: TraceOwner> TraceRef<O> {
    pub fn owner(&self) -> &O {
        &self.inner
    }

    /// Build an owner and initialize its embedded weak handle from the same
    /// allocation.  The owner constructor must store the supplied weak value
    /// in its [`TraceBase`].
    pub fn new_cyclic(build: impl FnOnce(Weak<O>) -> O) -> Self {
        Self {
            inner: Arc::new_cyclic(|weak| build(weak.clone())),
        }
    }

    pub fn weak(&self) -> TraceWeak<O> {
        self.inner.trace_base().weak()
    }

    pub fn same_identity(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    pub fn allocation_id(&self) -> usize {
        Arc::as_ptr(&self.inner) as usize
    }

    pub fn invalidate(&self) {
        self.inner.invalidate();
    }

    pub fn is_valid(&self) -> bool {
        self.inner.trace_base().is_valid()
    }

    pub fn requires_low(&self) -> bool {
        self.inner.trace_base().requires_low()
    }

    pub fn set_requires_low(&self, value: bool) {
        self.inner.trace_base().set_requires_low(value);
    }

    /// Source `full_raise`: return the exact input without dispatch.
    pub fn full_raise<T>(&self, value: T) -> T {
        value
    }

    /// Source `main`: suppress only an AttributeError from tag lookup.
    pub fn main(&self) -> Result<Option<TraceTagValue>, SourceError> {
        match self.inner.trace_main_tag() {
            Err(error) if error.class == SourceErrorClass::AttributeError => Ok(None),
            result => result,
        }
    }

    pub fn source_name(&self) -> String {
        self.inner.source_name().to_owned()
    }

    pub fn source_type_repr(&self) -> String {
        self.inner.source_type_repr()
    }

    pub fn repr(&self) -> String {
        self.source_name()
    }

    pub fn stage_value_error(&self) -> SourceError {
        trace_not_implemented_error()
    }

    pub fn process_primitive_error(&self) -> SourceError {
        trace_not_implemented_error()
    }

    pub fn process_custom_jvp_call_error(&self) -> SourceError {
        trace_custom_call_error(
            &self.source_type_repr(),
            "process_custom_jvp_call",
            "custom_jvp",
        )
    }

    pub fn process_custom_vjp_call_error(&self) -> SourceError {
        trace_custom_call_error(
            &self.source_type_repr(),
            "process_custom_vjp_call",
            "custom_vjp",
        )
    }
}

impl<O: TraceDispatchOwner> TraceRef<O> {
    pub fn stage_value(&self, value: O::Value) -> Result<O::Value, SourceError> {
        self.inner.stage_value(value)
    }

    pub fn process_primitive(
        &self,
        primitive: &Primitive,
        tracers: &[O::Value],
        params: JaxprParams,
    ) -> Result<O::Value, SourceError> {
        self.inner.process_primitive(primitive, tracers, params)
    }

    pub fn process_custom_jvp_call(
        &self,
        primitive: &Primitive,
        fun: O::Value,
        jvp: O::Value,
        tracers: &[O::Value],
        symbolic_zeros: bool,
    ) -> Result<O::Value, SourceError> {
        self.inner
            .process_custom_jvp_call(primitive, fun, jvp, tracers, symbolic_zeros)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn process_custom_vjp_call(
        &self,
        primitive: &Primitive,
        fun: O::Value,
        fwd: O::Value,
        bwd: O::Value,
        tracers: &[O::Value],
        out_trees: O::Value,
        symbolic_zeros: bool,
    ) -> Result<O::Value, SourceError> {
        self.inner.process_custom_vjp_call(
            primitive,
            fun,
            fwd,
            bwd,
            tracers,
            out_trees,
            symbolic_zeros,
        )
    }
}

impl<O: TraceOwner> fmt::Debug for TraceRef<O> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.repr())
    }
}

impl<O: TraceOwner> fmt::Display for TraceRef<O> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.repr())
    }
}

impl<O: TraceOwner> TraceWeak<O> {
    pub fn upgrade(&self) -> Option<TraceRef<O>> {
        self.inner.upgrade().map(|inner| TraceRef { inner })
    }

    pub fn same_identity(&self, other: &Self) -> bool {
        self.inner.ptr_eq(&other.inner)
    }
}

fn trace_not_implemented_error() -> SourceError {
    SourceError::new(SourceErrorClass::NotImplementedError, "must override")
}

fn trace_custom_call_error(source_type: &str, method: &str, primitive_family: &str) -> SourceError {
    SourceError::new(
        SourceErrorClass::NotImplementedError,
        format!("{source_type} must override {method} to handle {primitive_family} primitives"),
    )
}

pub fn trace_new<O: TraceOwner>(build: impl FnOnce(Weak<O>) -> O) -> TraceRef<O> {
    TraceRef::new_cyclic(build)
}

pub fn trace_weak<O: TraceOwner>(trace: &TraceRef<O>) -> TraceWeak<O> {
    trace.weak()
}

pub fn trace_stage_value<O: TraceDispatchOwner>(
    trace: &TraceRef<O>,
    value: O::Value,
) -> Result<O::Value, SourceError> {
    trace.stage_value(value)
}

pub fn trace_process_primitive<O: TraceDispatchOwner>(
    trace: &TraceRef<O>,
    primitive: &Primitive,
    tracers: &[O::Value],
    params: JaxprParams,
) -> Result<O::Value, SourceError> {
    trace.process_primitive(primitive, tracers, params)
}

pub fn trace_process_custom_jvp_call<O: TraceDispatchOwner>(
    trace: &TraceRef<O>,
    primitive: &Primitive,
    fun: O::Value,
    jvp: O::Value,
    tracers: &[O::Value],
    symbolic_zeros: bool,
) -> Result<O::Value, SourceError> {
    trace.process_custom_jvp_call(primitive, fun, jvp, tracers, symbolic_zeros)
}

#[allow(clippy::too_many_arguments)]
pub fn trace_process_custom_vjp_call<O: TraceDispatchOwner>(
    trace: &TraceRef<O>,
    primitive: &Primitive,
    fun: O::Value,
    fwd: O::Value,
    bwd: O::Value,
    tracers: &[O::Value],
    out_trees: O::Value,
    symbolic_zeros: bool,
) -> Result<O::Value, SourceError> {
    trace.process_custom_vjp_call(primitive, fun, fwd, bwd, tracers, out_trees, symbolic_zeros)
}

/// An identity-bearing primitive provider. Core stores it but never evaluates
/// it; primitive semantics belong to the future primitive module/provider.
pub trait PrimitiveProvider: Send + Sync {
    fn name(&self) -> Result<String, SourceError>;

    fn ref_allocating(&self) -> bool {
        false
    }

    fn ref_primitive(&self) -> bool {
        false
    }

    fn multiple_results(&self) -> bool {
        false
    }

    fn is_high(&self, _avals: &[AbstractValueRef], _params: &JaxprParams) -> bool {
        false
    }
}

/// Required source operations used by the outer `Primitive.bind` path.
///
/// Canonicalization and escaped-tracer validation are provider-owned because
/// their Python behavior depends on the runtime value protocol.  There is no
/// identity/full-raise fallback: callers must supply this seam explicitly.
pub trait PrimitiveBindValueProvider: Send + Sync {
    fn canonicalize_value(&self, value: &CoreIrValue) -> Result<CoreIrValue, SourceError>;
    fn source_type_name(&self, value: &CoreIrValue) -> Result<String, SourceError>;
    fn apply_mesh_rules(
        &self,
        primitive: &Primitive,
        value: CoreIrValue,
        aval: AbstractValueRef,
        skip_canonicalization: bool,
    ) -> Result<(CoreIrValue, AbstractValueRef), SourceError>;
    fn validate_canonical_value(&self, value: &CoreIrValue) -> Result<(), SourceError>;
}

#[derive(Clone)]
struct PrimitiveState {
    name: String,
    multiple_results: bool,
    call_primitive: bool,
    ref_primitive: bool,
    skip_canonicalization: bool,
    ref_allocating: bool,
    is_effectful: Option<CoreIrValue>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PrimitiveAbstractEvalPolicy {
    EffectFree,
    DirectEffectful,
    GenericEffectful,
}

#[derive(Default)]
struct PrimitiveCallbacks {
    implementation: Option<PrimitiveCallback>,
    implementation_handle: Option<Arc<PrimitiveCallbackEntry>>,
    abstract_eval: Option<(PrimitiveCallback, PrimitiveAbstractEvalPolicy)>,
    abstract_eval_handle: Option<Arc<PrimitiveCallbackEntry>>,
}

/// One immutable snapshot of a registered primitive callback.
///
/// The entry deliberately does not retain the primitive.  Primitive-owned
/// state may retain this entry for stable getter identity without creating a
/// cycle; the public handle below owns the primitive for the duration of an
/// extracted callable.
struct PrimitiveCallbackEntry {
    callback: PrimitiveCallback,
    policy: Option<PrimitiveAbstractEvalPolicy>,
}

/// The identity-bearing state of a source `Primitive`.
///
/// Python exposes these as mutable instance attributes. Rust keeps the state
/// behind one shared lock so clones and `PrimitiveRef` conversions observe the
/// same updates; the explicit getters/setters are the Rust equivalent of
/// reading or assigning those attributes.
struct PrimitiveInner {
    state: RwLock<PrimitiveState>,
    callbacks: RwLock<PrimitiveCallbacks>,
}

/// A source-shaped primitive metadata handle.
///
/// This slice contains identity, metadata, callback registration and direct
/// callback invocation. Binding, tracing, and eager execution remain active
/// provider frontiers.
#[derive(Clone)]
pub struct Primitive {
    inner: Arc<PrimitiveInner>,
}

/// An extracted primitive callback handle.
///
/// The callback and its abstract-evaluation policy are snapshotted when this
/// handle is obtained.  Replacing a rule therefore cannot retarget an
/// already extracted callable. Generic effectful handles retain the source
/// owner; direct and effect-free stored callbacks retain only their callback
/// allocations, matching the source wrapper/descriptor ownership.
#[derive(Clone)]
pub struct PrimitiveCallbackHandle {
    owner: Option<Primitive>,
    entry: Arc<PrimitiveCallbackEntry>,
}

/// Source-facing alias for an extracted primitive callable.
pub type PrimitiveCallbackGetter = PrimitiveCallbackHandle;

impl PrimitiveCallbackHandle {
    /// Compare the stable callable identity retained by repeated getters.
    pub fn same_identity(&self, other: &Self) -> bool {
        match (self.entry.policy, other.entry.policy) {
            (
                None | Some(PrimitiveAbstractEvalPolicy::DirectEffectful),
                None | Some(PrimitiveAbstractEvalPolicy::DirectEffectful),
            ) => Arc::ptr_eq(&self.entry.callback, &other.entry.callback),
            (
                Some(PrimitiveAbstractEvalPolicy::EffectFree),
                Some(PrimitiveAbstractEvalPolicy::EffectFree),
            )
            | (
                Some(PrimitiveAbstractEvalPolicy::GenericEffectful),
                Some(PrimitiveAbstractEvalPolicy::GenericEffectful),
            ) => Arc::ptr_eq(&self.entry, &other.entry),
            _ => false,
        }
    }

    /// Return the original callback allocation for direct policies.
    ///
    /// Wrapper policies intentionally expose no raw callback escape: callers
    /// must use [`Self::call`] so source effects and owner lifetime apply.
    pub fn callback(&self) -> Option<PrimitiveCallback> {
        match self.entry.policy {
            None | Some(PrimitiveAbstractEvalPolicy::DirectEffectful) => {
                Some(Arc::clone(&self.entry.callback))
            }
            Some(PrimitiveAbstractEvalPolicy::EffectFree)
            | Some(PrimitiveAbstractEvalPolicy::GenericEffectful) => None,
        }
    }

    /// Borrow the owner retained by this extracted callable.
    pub fn primitive(&self) -> Option<&Primitive> {
        self.owner.as_ref()
    }

    /// Invoke the snapshotted callback and apply its source policy.
    pub fn call(
        &self,
        args: &[CoreIrValue],
        params: &JaxprParams,
    ) -> Result<CoreIrValue, CoreIrError> {
        let params = snapshot_jaxpr_params(params);
        let raw = (self.entry.callback)(args, &params)?;
        match self.entry.policy {
            None | Some(PrimitiveAbstractEvalPolicy::DirectEffectful) => Ok(raw),
            Some(PrimitiveAbstractEvalPolicy::EffectFree) => {
                apply_abstract_eval_policy(None, raw, PrimitiveAbstractEvalPolicy::EffectFree)
            }
            Some(PrimitiveAbstractEvalPolicy::GenericEffectful) => {
                let owner = self
                    .owner
                    .as_ref()
                    .expect("generic callback handle must retain its primitive");
                apply_abstract_eval_policy(
                    Some(owner),
                    raw,
                    PrimitiveAbstractEvalPolicy::GenericEffectful,
                )
            }
        }
    }

    /// Explicit invocation spelling for callers that do not use `call`.
    pub fn invoke(
        &self,
        args: &[CoreIrValue],
        params: &JaxprParams,
    ) -> Result<CoreIrValue, CoreIrError> {
        self.call(args, params)
    }
}

impl Primitive {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            inner: Arc::new(PrimitiveInner {
                state: RwLock::new(PrimitiveState {
                    name: name.into(),
                    multiple_results: false,
                    call_primitive: false,
                    ref_primitive: false,
                    skip_canonicalization: false,
                    ref_allocating: false,
                    is_effectful: None,
                }),
                callbacks: RwLock::new(PrimitiveCallbacks::default()),
            }),
        }
    }

    /// Return the source name. This is infallible for the concrete primitive.
    pub fn name(&self) -> Result<String, SourceError> {
        Ok(self
            .inner
            .state
            .read()
            .expect("primitive state lock poisoned")
            .name
            .clone())
    }

    pub fn repr(&self) -> String {
        self.name().expect("concrete primitive name is infallible")
    }

    pub fn try_repr(&self) -> Result<String, SourceError> {
        self.name()
    }

    pub fn set_name(&self, name: impl Into<String>) {
        let replacement = name.into();
        let old = {
            let mut state = self
                .inner
                .state
                .write()
                .expect("primitive state lock poisoned");
            std::mem::replace(&mut state.name, replacement)
        };
        // Keep potentially user-owned values out of the lock's critical path.
        drop(old);
    }

    pub fn multiple_results(&self) -> bool {
        self.flag(|state| state.multiple_results)
    }

    pub fn set_multiple_results(&self, value: bool) {
        self.set_flag(|state| &mut state.multiple_results, value);
    }

    pub fn call_primitive(&self) -> bool {
        self.flag(|state| state.call_primitive)
    }

    pub fn set_call_primitive(&self, value: bool) {
        self.set_flag(|state| &mut state.call_primitive, value);
    }

    pub fn ref_primitive(&self) -> bool {
        self.flag(|state| state.ref_primitive)
    }

    pub fn set_ref_primitive(&self, value: bool) {
        self.set_flag(|state| &mut state.ref_primitive, value);
    }

    pub fn skip_canonicalization(&self) -> bool {
        self.flag(|state| state.skip_canonicalization)
    }

    pub fn set_skip_canonicalization(&self, value: bool) {
        self.set_flag(|state| &mut state.skip_canonicalization, value);
    }

    pub fn ref_allocating(&self) -> bool {
        self.flag(|state| state.ref_allocating)
    }

    pub fn set_ref_allocating(&self, value: bool) {
        self.set_flag(|state| &mut state.ref_allocating, value);
    }

    pub fn is_effectful(&self) -> Option<CoreIrValue> {
        self.inner
            .state
            .read()
            .expect("primitive state lock poisoned")
            .is_effectful
            .clone()
    }

    pub fn set_is_effectful(&self, value: Option<CoreIrValue>) {
        let old = {
            let mut state = self
                .inner
                .state
                .write()
                .expect("primitive state lock poisoned");
            std::mem::replace(&mut state.is_effectful, value)
        };
        // In particular, a re-entrant Drop implementation must not run while
        // the state write guard is held.
        drop(old);
    }

    /// Register the implementation rule and return the exact supplied
    /// callback handle, matching the source decorator return value.
    pub fn def_impl(&self, callback: PrimitiveCallback) -> PrimitiveCallback {
        let old = {
            let mut callbacks = self
                .inner
                .callbacks
                .write()
                .expect("primitive callback lock poisoned");
            let old_callback = callbacks.implementation.replace(Arc::clone(&callback));
            let old_handle =
                callbacks
                    .implementation_handle
                    .replace(Arc::new(PrimitiveCallbackEntry {
                        callback: Arc::clone(&callback),
                        policy: None,
                    }));
            (old_callback, old_handle)
        };
        drop(old);
        callback
    }

    /// Register an effect-free abstract-evaluation rule.
    pub fn def_abstract_eval(&self, callback: PrimitiveCallback) -> PrimitiveCallback {
        self.set_abstract_eval(callback, PrimitiveAbstractEvalPolicy::EffectFree)
    }

    /// Register a callback whose caller supplies its own effects payload.
    pub fn def_effectful_abstract_eval(&self, callback: PrimitiveCallback) -> PrimitiveCallback {
        self.set_abstract_eval(callback, PrimitiveAbstractEvalPolicy::DirectEffectful)
    }

    /// Register a callback that receives one newly-created generic effect set
    /// after the callback succeeds.
    pub fn def_effectful_abstract_eval2(&self, callback: PrimitiveCallback) -> PrimitiveCallback {
        self.set_abstract_eval(callback, PrimitiveAbstractEvalPolicy::GenericEffectful)
    }

    fn set_abstract_eval(
        &self,
        callback: PrimitiveCallback,
        policy: PrimitiveAbstractEvalPolicy,
    ) -> PrimitiveCallback {
        let old = {
            let mut callbacks = self
                .inner
                .callbacks
                .write()
                .expect("primitive callback lock poisoned");
            let old_callback = callbacks
                .abstract_eval
                .replace((Arc::clone(&callback), policy));
            let old_handle =
                callbacks
                    .abstract_eval_handle
                    .replace(Arc::new(PrimitiveCallbackEntry {
                        callback: Arc::clone(&callback),
                        policy: Some(policy),
                    }));
            (old_callback, old_handle)
        };
        drop(old);
        callback
    }

    /// Extract the registered implementation callback.
    ///
    /// The returned handle snapshots the current callback. A later
    /// registration creates a new callable identity and does not retarget this
    /// handle. An unset attribute is represented by a fresh bound default
    /// callback, whose error observes the owner's current name.
    pub fn get_impl(&self) -> PrimitiveCallbackHandle {
        let entry = {
            let callbacks = self
                .inner
                .callbacks
                .read()
                .expect("primitive callback lock poisoned");
            callbacks.implementation_handle.clone()
        };
        let entry = entry.unwrap_or_else(|| {
            Arc::new(PrimitiveCallbackEntry {
                callback: default_impl_callback(self.clone()),
                policy: None,
            })
        });
        PrimitiveCallbackHandle { owner: None, entry }
    }

    /// Extract the registered abstract-evaluation callback and its policy.
    pub fn get_abstract_eval(&self) -> PrimitiveCallbackHandle {
        let entry = {
            let callbacks = self
                .inner
                .callbacks
                .read()
                .expect("primitive callback lock poisoned");
            callbacks.abstract_eval_handle.clone()
        };
        let entry = entry.unwrap_or_else(|| {
            Arc::new(PrimitiveCallbackEntry {
                callback: default_abstract_eval_callback(self.clone()),
                policy: None,
            })
        });
        PrimitiveCallbackHandle {
            owner: (entry.policy == Some(PrimitiveAbstractEvalPolicy::GenericEffectful))
                .then(|| self.clone()),
            entry,
        }
    }

    /// Invoke the registered implementation with a fresh keyword mapping.
    pub fn call_impl(
        &self,
        args: &[CoreIrValue],
        params: &JaxprParams,
    ) -> Result<CoreIrValue, CoreIrError> {
        let callback = {
            self.inner
                .callbacks
                .read()
                .expect("primitive callback lock poisoned")
                .implementation
                .clone()
        };
        let callback = callback.ok_or_else(|| self.missing_impl_error())?;
        let params = snapshot_jaxpr_params(params);
        callback(args, &params)
    }

    /// Invoke the registered abstract-evaluation callback. Effect-free and
    /// generic policies construct their pair only after the raw callback has
    /// succeeded; the direct policy returns that raw handle unchanged.
    pub fn abstract_eval(
        &self,
        args: &[CoreIrValue],
        params: &JaxprParams,
    ) -> Result<CoreIrValue, CoreIrError> {
        let callback = {
            self.inner
                .callbacks
                .read()
                .expect("primitive callback lock poisoned")
                .abstract_eval
                .clone()
        };
        let (callback, policy) = callback.ok_or_else(|| self.missing_abstract_eval_error())?;
        let params = snapshot_jaxpr_params(params);
        let raw = callback(args, &params)?;
        apply_abstract_eval_policy(Some(self), raw, policy)
    }

    /// Source `Primitive.bind_with_trace` for the Rust tracer boundary.
    ///
    /// `bind` performs source-side value canonicalization and discovers the
    /// current trace.  Rust callers already hold canonical `CoreIrValue`s and
    /// an explicit trace, so this method deliberately starts at the
    /// `bind_with_trace` boundary instead of inventing an eager fallback.
    /// High-level primitives run `to_lojax` under the supplied source
    /// current-trace context.  The trace value is derived from `trace` only
    /// on that branch; ordinary traced dispatch does not touch the context.
    pub fn bind_with_trace<P, O>(
        &self,
        trace: &TraceRef<O>,
        context: &TracingContext<P>,
        args: &[CoreIrValue],
        avals: &[AbstractValueRef],
        params: JaxprParams,
    ) -> Result<CoreIrValue, TraceContextError<P::Error>>
    where
        P: TraceLeakProvider<Value = CoreIrValue>,
        P::Error: Error + 'static,
        O: TraceDispatchOwner<Value = CoreIrValue> + Send + Sync,
    {
        if !self.is_high(avals, &params) || !trace.requires_low() {
            return trace
                .process_primitive(self, args, params)
                .map_err(TraceContextError::Source);
        }
        let current_trace: CoreIrValue = Arc::new(trace.clone());
        let mut manager = set_current_trace(context.clone(), current_trace, false);
        manager.enter()?;
        let lowered = self
            .to_lojax(args, &params)
            .map_err(TraceContextError::Core);
        let exit = manager.exit(None, None, None);
        match exit {
            Err(error) => Err(error),
            Ok(()) => lowered,
        }
    }

    fn missing_impl_error(&self) -> CoreIrError {
        CoreIrError::Source(SourceError::new(
            SourceErrorClass::NotImplementedError,
            format!("Evaluation rule for '{}' not implemented", self.repr()),
        ))
    }

    fn missing_abstract_eval_error(&self) -> CoreIrError {
        CoreIrError::Source(SourceError::new(
            SourceErrorClass::NotImplementedError,
            format!("Abstract evaluation for '{}' not implemented", self.repr()),
        ))
    }

    fn flag(&self, read: impl FnOnce(&PrimitiveState) -> bool) -> bool {
        let state = self
            .inner
            .state
            .read()
            .expect("primitive state lock poisoned");
        read(&state)
    }

    fn set_flag(&self, write: impl FnOnce(&mut PrimitiveState) -> &mut bool, value: bool) {
        let mut state = self
            .inner
            .state
            .write()
            .expect("primitive state lock poisoned");
        *write(&mut state) = value;
    }

    /// Convert to the same identity-bearing provider allocation.
    pub fn as_primitive_ref(&self) -> PrimitiveRef {
        PrimitiveRef(PrimitiveRefInner::Primitive(Arc::clone(&self.inner)))
    }

    /// Recover a concrete primitive when the reference came from this type.
    pub fn from_primitive_ref(reference: &PrimitiveRef) -> Option<Self> {
        match &reference.0 {
            PrimitiveRefInner::Primitive(inner) => Some(Self {
                inner: Arc::clone(inner),
            }),
            PrimitiveRefInner::Provider(_) => None,
        }
    }

    /// The parameter mapping is already shared and insertion ordered.
    pub fn get_bind_params(&self, params: JaxprParams) -> JaxprParams {
        params
    }

    /// Source `Primitive.bind`: canonicalize and type every argument, discover
    /// the current trace from the supplied tracing context, clear that trace
    /// while dispatching, and restore it on every completed path.
    ///
    /// The native provider owns the current-trace slot.  This bounded Rust
    /// adapter requires that slot to contain the requested concrete
    /// `TraceRef<O>`; it does not invent a host execution fallback.
    pub fn bind<P, O, V>(
        &self,
        context: &TracingContext<P>,
        value_provider: &V,
        args: &[CoreIrValue],
        params: JaxprParams,
    ) -> Result<CoreIrValue, TraceContextError<P::Error>>
    where
        P: TraceLeakProvider<Value = CoreIrValue>,
        P::Error: Error + 'static,
        O: TraceDispatchOwner<Value = CoreIrValue> + Send + Sync,
        V: PrimitiveBindValueProvider,
    {
        let argument_error = |index: usize, arg: &CoreIrValue, error: SourceError| {
            let error = if error.class == SourceErrorClass::TypeError {
                match value_provider.source_type_name(arg) {
                    Ok(type_name) => SourceError::with_cause(
                        SourceErrorClass::TypeError,
                        format!(
                            "Error interpreting argument to {} as a JAX value. The problematic value is of type {} and was passed to {} at position {}.\n",
                            self.repr(),
                            type_name,
                            self.repr(),
                            index,
                        ),
                        error,
                    ),
                    Err(error) => error,
                }
            } else {
                error
            };
            TraceContextError::Source(error)
        };
        let mut canonical_args = Vec::with_capacity(args.len());
        let mut avals = Vec::with_capacity(args.len());
        for (index, arg) in args.iter().enumerate() {
            let canonical = value_provider
                .canonicalize_value(arg)
                .map_err(|error| argument_error(index, arg, error))?;
            let aval =
                typeof_value(&canonical).map_err(|error| argument_error(index, arg, error))?;
            let (canonical, aval) = value_provider
                .apply_mesh_rules(self, canonical, aval, self.skip_canonicalization())
                .map_err(TraceContextError::Source)?;
            value_provider
                .validate_canonical_value(&canonical)
                .map_err(TraceContextError::Source)?;
            canonical_args.push(canonical);
            avals.push(aval);
        }

        let current = find_top_trace(context, ()).map_err(TraceContextError::Config)?;
        let empty_trace = context.is_none_value(&current);
        let trace = if empty_trace {
            None
        } else {
            Some(
                current
                    .downcast_ref::<TraceRef<O>>()
                    .cloned()
                    .ok_or_else(|| {
                        TraceContextError::Source(SourceError::new(
                            SourceErrorClass::TypeError,
                            "current trace has an incompatible concrete type",
                        ))
                    })?,
            )
        };
        let previous = Arc::clone(&current);
        context.set_trace(None).map_err(TraceContextError::Config)?;
        let result = if let Some(trace) = trace {
            self.bind_with_trace(&trace, context, &canonical_args, &avals, params)
        } else if self.is_high(&avals, &params) {
            Err(TraceContextError::Source(SourceError::new(
                SourceErrorClass::AttributeError,
                "'NoneType' object has no attribute 'requires_low'",
            )))
        } else {
            Err(TraceContextError::Source(SourceError::new(
                SourceErrorClass::AttributeError,
                "'NoneType' object has no attribute 'process_primitive'",
            )))
        };
        let restored = if empty_trace {
            context.set_trace(None)
        } else {
            context.set_trace(Some(previous))
        };
        restored.map_err(TraceContextError::Config)?;
        result
    }

    /// Source `is_high`: input avals are intentionally ignored; only direct
    /// Jaxpr parameter values participate, without recursive tuple traversal.
    pub fn is_high(&self, _avals: &[AbstractValueRef], params: &JaxprParams) -> bool {
        {
            let values = params
                .read()
                .expect("primitive bind-parameter lock poisoned");
            values
                .values()
                .any(|value| value.downcast_ref::<Jaxpr>().is_some_and(Jaxpr::is_high))
        }
    }

    /// Source base lowering hook. The default always fails and does not
    /// inspect `is_high`, positional values, or keyword parameters.
    pub fn to_lojax(
        &self,
        _args: &[CoreIrValue],
        _params: &JaxprParams,
    ) -> Result<CoreIrValue, CoreIrError> {
        Err(self.missing_to_lojax_error())
    }

    fn missing_to_lojax_error(&self) -> CoreIrError {
        CoreIrError::Source(SourceError::new(
            SourceErrorClass::NotImplementedError,
            format!(
                "Primitive '{}' has is_high=True but no to_lojax lowering rule.",
                self.repr()
            ),
        ))
    }

    pub fn same_identity(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    pub fn allocation_id(&self) -> usize {
        Arc::as_ptr(&self.inner) as usize
    }
}

fn snapshot_jaxpr_params(params: &JaxprParams) -> JaxprParams {
    let values = params
        .read()
        .expect("primitive bind-parameter lock poisoned")
        .clone();
    Arc::new(RwLock::new(values))
}

fn default_impl_callback(primitive: Primitive) -> PrimitiveCallback {
    Arc::new(move |_, _| Err(primitive.missing_impl_error()))
}

fn default_abstract_eval_callback(primitive: Primitive) -> PrimitiveCallback {
    Arc::new(move |_, _| Err(primitive.missing_abstract_eval_error()))
}

fn canonical_no_effects_value() -> CoreIrValue {
    static VALUE: OnceLock<CoreIrValue> = OnceLock::new();
    Arc::clone(VALUE.get_or_init(|| {
        let effects: &'static Effects = std::sync::LazyLock::force(&super::effects::no_effects);
        let value: CoreIrValue = Arc::new(effects);
        value
    }))
}

fn pair_raw_with_effects(raw: CoreIrValue, effects: CoreIrValue) -> CoreIrValue {
    Arc::new(JaxprTuple::new(vec![raw, effects]))
}

fn apply_abstract_eval_policy(
    primitive: Option<&Primitive>,
    raw: CoreIrValue,
    policy: PrimitiveAbstractEvalPolicy,
) -> Result<CoreIrValue, CoreIrError> {
    match policy {
        PrimitiveAbstractEvalPolicy::DirectEffectful => Ok(raw),
        PrimitiveAbstractEvalPolicy::EffectFree => {
            Ok(pair_raw_with_effects(raw, canonical_no_effects_value()))
        }
        PrimitiveAbstractEvalPolicy::GenericEffectful => {
            let mut effects = Effects::new();
            effects.insert(GenericEffect::new(
                primitive
                    .expect("generic abstract evaluation requires a primitive")
                    .clone(),
            ));
            Ok(pair_raw_with_effects(raw, Arc::new(effects)))
        }
    }
}

/// The source `GenericEffect` value attached by generic effectful abstract
/// evaluation.  The primitive handle is intentionally private: effect
/// identity is the shared [`Primitive`] allocation, not mutable metadata.
#[derive(Clone)]
#[dataclass(frozen, slots, init = preserve, eq = preserve, hash = preserve, repr = preserve)]
pub struct GenericEffect {
    prim: Primitive,
}

impl GenericEffect {
    pub fn new(prim: Primitive) -> Self {
        Self { prim }
    }

    /// Borrow the primitive identity carried by this effect.
    pub fn primitive(&self) -> &Primitive {
        &self.prim
    }
}

impl PartialEq for GenericEffect {
    fn eq(&self, other: &Self) -> bool {
        self.prim.same_identity(&other.prim)
    }
}

impl Eq for GenericEffect {}

impl Hash for GenericEffect {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.prim.hash(state);
    }
}

impl fmt::Debug for GenericEffect {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GenericEffect")
            .field("prim", &self.prim)
            .finish()
    }
}

impl fmt::Display for GenericEffect {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "GenericEffect(prim={})", self.prim.repr())
    }
}

impl Effect for GenericEffect {
    fn value_eq(&self, other: &dyn Effect) -> bool {
        (other as &dyn Any)
            .downcast_ref::<Self>()
            .is_some_and(|other| self == other)
    }

    fn value_hash(&self) -> Option<u64> {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        self.hash(&mut hasher);
        Some(hasher.finish())
    }

    fn is_instance_of(&self, effect_type: TypeId) -> bool {
        TypeId::of::<Self>() == effect_type
    }
}

/// Wrap an abstract-evaluation rule without invoking it during construction.
/// The payload type is generic because the source helper accepts arbitrary
/// positional arguments; `&[AbstractValueRef]` is one adapter used by core.
pub fn _effect_free_abstract_eval<Args: ?Sized, F, Output, Error>(
    mut rule: F,
) -> impl FnMut(&Args, &JaxprParams) -> Result<(Output, &'static Effects), Error>
where
    F: FnMut(&Args, &JaxprParams) -> Result<Output, Error>,
{
    move |args, params| {
        let output = rule(args, params)?;
        Ok((output, &super::effects::no_effects))
    }
}

/// Wrap an abstract-evaluation rule and attach one identity-bearing generic
/// effect after the rule succeeds.
pub fn _generic_effectful_abstract_eval<Args: ?Sized, F, Output, Error>(
    mut rule: F,
    prim: Primitive,
) -> impl FnMut(&Args, &JaxprParams) -> Result<(Output, Effects), Error>
where
    F: FnMut(&Args, &JaxprParams) -> Result<Output, Error>,
{
    move |args, params| {
        let output = rule(args, params)?;
        let mut effects = Effects::new();
        effects.insert(GenericEffect::new(prim.clone()));
        Ok((output, effects))
    }
}

impl PrimitiveProvider for PrimitiveInner {
    fn name(&self) -> Result<String, SourceError> {
        Ok(self
            .state
            .read()
            .expect("primitive state lock poisoned")
            .name
            .clone())
    }
}

impl PartialEq for Primitive {
    fn eq(&self, other: &Self) -> bool {
        self.same_identity(other)
    }
}

impl Eq for Primitive {}

impl Hash for Primitive {
    fn hash<H: Hasher>(&self, state: &mut H) {
        (Arc::as_ptr(&self.inner) as usize).hash(state);
    }
}

impl fmt::Debug for Primitive {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.repr())
    }
}

impl fmt::Display for Primitive {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.repr())
    }
}

/// An opaque primitive provider used by existing Jaxpr callers.
#[derive(Clone)]
enum PrimitiveRefInner {
    Primitive(Arc<PrimitiveInner>),
    Provider(Arc<dyn PrimitiveProvider>),
}

#[derive(Clone)]
pub struct PrimitiveRef(PrimitiveRefInner);

/// Inputs accepted by [`PrimitiveRef::new`]. The concrete `Primitive` path
/// retains its allocation; existing custom providers retain their old opaque
/// provider allocation.
pub trait IntoPrimitiveRef {
    fn into_primitive_ref(self) -> PrimitiveRef;
}

impl IntoPrimitiveRef for Primitive {
    fn into_primitive_ref(self) -> PrimitiveRef {
        self.into()
    }
}

impl<P> IntoPrimitiveRef for P
where
    P: PrimitiveProvider + 'static,
{
    fn into_primitive_ref(self) -> PrimitiveRef {
        PrimitiveRef(PrimitiveRefInner::Provider(Arc::new(self)))
    }
}

impl PrimitiveRef {
    pub fn new<P>(provider: P) -> Self
    where
        P: IntoPrimitiveRef,
    {
        provider.into_primitive_ref()
    }

    pub fn name(&self) -> Result<String, SourceError> {
        match &self.0 {
            PrimitiveRefInner::Primitive(inner) => inner.name(),
            PrimitiveRefInner::Provider(provider) => provider.name(),
        }
    }

    pub fn same_identity(&self, other: &Self) -> bool {
        match (&self.0, &other.0) {
            (PrimitiveRefInner::Primitive(left), PrimitiveRefInner::Primitive(right)) => {
                Arc::ptr_eq(left, right)
            }
            (PrimitiveRefInner::Provider(left), PrimitiveRefInner::Provider(right)) => {
                Arc::ptr_eq(left, right)
            }
            _ => false,
        }
    }

    pub fn as_primitive(&self) -> Option<Primitive> {
        Primitive::from_primitive_ref(self)
    }

    pub fn ref_allocating(&self) -> bool {
        match &self.0 {
            PrimitiveRefInner::Primitive(inner) => {
                inner
                    .state
                    .read()
                    .expect("primitive state lock poisoned")
                    .ref_allocating
            }
            PrimitiveRefInner::Provider(provider) => provider.ref_allocating(),
        }
    }

    pub fn ref_primitive(&self) -> bool {
        match &self.0 {
            PrimitiveRefInner::Primitive(inner) => {
                inner
                    .state
                    .read()
                    .expect("primitive state lock poisoned")
                    .ref_primitive
            }
            PrimitiveRefInner::Provider(provider) => provider.ref_primitive(),
        }
    }

    pub fn allocation_id(&self) -> usize {
        match &self.0 {
            PrimitiveRefInner::Primitive(inner) => Arc::as_ptr(inner) as usize,
            PrimitiveRefInner::Provider(provider) => Arc::as_ptr(provider) as *const () as usize,
        }
    }

    pub fn multiple_results(&self) -> bool {
        match &self.0 {
            PrimitiveRefInner::Primitive(inner) => {
                inner
                    .state
                    .read()
                    .expect("primitive state lock poisoned")
                    .multiple_results
            }
            PrimitiveRefInner::Provider(provider) => provider.multiple_results(),
        }
    }

    pub fn is_high(&self, avals: &[AbstractValueRef], params: &JaxprParams) -> bool {
        match &self.0 {
            PrimitiveRefInner::Primitive(inner) => {
                let primitive = Primitive {
                    inner: Arc::clone(inner),
                };
                primitive.is_high(avals, params)
            }
            PrimitiveRefInner::Provider(provider) => provider.is_high(avals, params),
        }
    }

    /// Source-shaped binding for a primitive reference. Provider-backed
    /// references are not concrete source `Primitive` instances and therefore
    /// report the same typed failure as the other concrete-only operations.
    pub fn bind<P, O, V>(
        &self,
        context: &TracingContext<P>,
        value_provider: &V,
        args: &[CoreIrValue],
        params: JaxprParams,
    ) -> Result<CoreIrValue, TraceContextError<P::Error>>
    where
        P: TraceLeakProvider<Value = CoreIrValue>,
        P::Error: Error + 'static,
        O: TraceDispatchOwner<Value = CoreIrValue> + Send + Sync,
        V: PrimitiveBindValueProvider,
    {
        self.as_primitive()
            .ok_or_else(|| {
                TraceContextError::Core(CoreIrError::Source(SourceError::new(
                    SourceErrorClass::TypeError,
                    "PrimitiveRef provider cannot bind without a concrete Primitive",
                )))
            })?
            .bind::<P, O, V>(context, value_provider, args, params)
    }

    pub fn bind_with_trace<P, O>(
        &self,
        trace: &TraceRef<O>,
        context: &TracingContext<P>,
        args: &[CoreIrValue],
        avals: &[AbstractValueRef],
        params: JaxprParams,
    ) -> Result<CoreIrValue, TraceContextError<P::Error>>
    where
        P: TraceLeakProvider<Value = CoreIrValue>,
        P::Error: Error + 'static,
        O: TraceDispatchOwner<Value = CoreIrValue> + Send + Sync,
    {
        self.as_primitive()
            .ok_or_else(|| {
                TraceContextError::Core(CoreIrError::Source(SourceError::new(
                    SourceErrorClass::TypeError,
                    "PrimitiveRef provider cannot bind_with_trace without a concrete Primitive",
                )))
            })?
            .bind_with_trace(trace, context, args, avals, params)
    }
}

impl From<Primitive> for PrimitiveRef {
    fn from(primitive: Primitive) -> Self {
        Self(PrimitiveRefInner::Primitive(primitive.inner))
    }
}

impl From<&Primitive> for PrimitiveRef {
    fn from(primitive: &Primitive) -> Self {
        primitive.as_primitive_ref()
    }
}

impl TryFrom<PrimitiveRef> for Primitive {
    type Error = PrimitiveRef;

    fn try_from(reference: PrimitiveRef) -> Result<Self, Self::Error> {
        match reference.0 {
            PrimitiveRefInner::Primitive(inner) => Ok(Self { inner }),
            other => Err(PrimitiveRef(other)),
        }
    }
}

impl PartialEq for PrimitiveRef {
    fn eq(&self, other: &Self) -> bool {
        self.same_identity(other)
    }
}

impl Eq for PrimitiveRef {}

impl Hash for PrimitiveRef {
    fn hash<H: Hasher>(&self, state: &mut H) {
        match &self.0 {
            PrimitiveRefInner::Primitive(inner) => (Arc::as_ptr(inner) as usize).hash(state),
            PrimitiveRefInner::Provider(provider) => {
                (Arc::as_ptr(provider) as *const () as usize).hash(state)
            }
        }
    }
}

impl fmt::Debug for PrimitiveRef {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_tuple("PrimitiveRef")
            .field(&self.name())
            .finish()
    }
}

/// Source-shaped constructor shared by the function and bang forms.
pub fn primitive(name: impl Into<String>) -> Primitive {
    Primitive::new(name)
}

/// Source-shaped helper for preserving primitive identity through a provider
/// reference conversion.
pub fn primitive_ref(primitive: &Primitive) -> PrimitiveRef {
    primitive.as_primitive_ref()
}

/// Source-shaped helper for the identity-preserving parameter pass-through.
pub fn primitive_get_bind_params(primitive: &Primitive, params: JaxprParams) -> JaxprParams {
    primitive.get_bind_params(params)
}

/// Invoke source-shaped `Primitive.bind` through the shared implementation.
pub fn primitive_bind<P, O, V>(
    primitive: &Primitive,
    context: &TracingContext<P>,
    value_provider: &V,
    args: &[CoreIrValue],
    params: JaxprParams,
) -> Result<CoreIrValue, TraceContextError<P::Error>>
where
    P: TraceLeakProvider<Value = CoreIrValue>,
    P::Error: Error + 'static,
    O: TraceDispatchOwner<Value = CoreIrValue> + Send + Sync,
    V: PrimitiveBindValueProvider,
{
    primitive.bind::<P, O, V>(context, value_provider, args, params)
}

/// Source-shaped helper for the direct Jaxpr parameter scan.
pub fn primitive_is_high(
    primitive: &Primitive,
    avals: &[AbstractValueRef],
    params: &JaxprParams,
) -> bool {
    primitive.is_high(avals, params)
}

/// Invoke the source default lowering hook.
pub fn primitive_to_lojax(
    primitive: &Primitive,
    args: &[CoreIrValue],
    params: &JaxprParams,
) -> Result<CoreIrValue, CoreIrError> {
    primitive.to_lojax(args, params)
}

/// Construct one identity-bearing trace tag.
pub fn trace_tag() -> TraceTag {
    TraceTag::new()
}

/// Register an implementation callback and return the original handle.
pub fn primitive_def_impl(primitive: &Primitive, callback: PrimitiveCallback) -> PrimitiveCallback {
    primitive.def_impl(callback)
}

/// Register an effect-free abstract-evaluation callback and return its handle.
pub fn primitive_def_abstract_eval(
    primitive: &Primitive,
    callback: PrimitiveCallback,
) -> PrimitiveCallback {
    primitive.def_abstract_eval(callback)
}

/// Register a direct effectful abstract-evaluation callback and return its
/// handle unchanged.
pub fn primitive_def_effectful_abstract_eval(
    primitive: &Primitive,
    callback: PrimitiveCallback,
) -> PrimitiveCallback {
    primitive.def_effectful_abstract_eval(callback)
}

/// Register a generic-effectful abstract-evaluation callback and return its
/// original handle.
pub fn primitive_def_effectful_abstract_eval2(
    primitive: &Primitive,
    callback: PrimitiveCallback,
) -> PrimitiveCallback {
    primitive.def_effectful_abstract_eval2(callback)
}

/// Extract a registered implementation callback with source callback identity.
pub fn primitive_get_impl(primitive: &Primitive) -> PrimitiveCallbackHandle {
    primitive.get_impl()
}

/// Extract a registered abstract-evaluation callback and apply its source
/// effect policy on invocation.
pub fn primitive_get_abstract_eval(primitive: &Primitive) -> PrimitiveCallbackHandle {
    primitive.get_abstract_eval()
}

/// Invoke a primitive implementation callback.
pub fn primitive_call_impl(
    primitive: &Primitive,
    args: &[CoreIrValue],
    params: &JaxprParams,
) -> Result<CoreIrValue, CoreIrError> {
    primitive.call_impl(args, params)
}

/// Invoke a primitive abstract-evaluation callback and apply its registered
/// effects policy.
pub fn primitive_abstract_eval(
    primitive: &Primitive,
    args: &[CoreIrValue],
    params: &JaxprParams,
) -> Result<CoreIrValue, CoreIrError> {
    primitive.abstract_eval(args, params)
}

pub type OpaqueCoreRef = CoreIrValue;
/// The insertion-ordered, shared parameter mapping stored by a Jaxpr equation.
/// Canonical error constructors shared by every module.
///
/// Python JAX raises `ValueError`/`TypeError`/`ShapeError` with a specific message; one
/// constructor per class keeps those classes identical across the port.
pub fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

pub fn type_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::TypeError, message))
}

pub fn shape_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

pub fn runtime_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::RuntimeError, message))
}

pub fn source_value_error(message: impl Into<String>) -> SourceError {
    SourceError::new(SourceErrorClass::ValueError, message)
}

pub fn source_type_error(message: impl Into<String>) -> SourceError {
    SourceError::new(SourceErrorClass::TypeError, message)
}

pub type JaxprParams = Arc<RwLock<IndexMap<String, CoreIrValue>>>;
pub type JaxprValueIterator = Box<dyn Iterator<Item = Result<CoreIrValue, SourceError>>>;

/// The narrow fallible protocol used by the source-like traversal helpers.
/// Iterators own their state, so no lock or provider borrow survives a yield.
pub trait JaxprTraversalProvider {
    fn values_iter(&self) -> Result<JaxprValueIterator, SourceError>;

    fn tuple_iter(&self, value: &CoreIrValue) -> Result<Option<JaxprValueIterator>, SourceError>;

    fn as_jaxpr(&self, value: &CoreIrValue) -> Result<Option<Jaxpr>, SourceError>;
}

/// The explicit tuple adapter used by [`jaxprs_in_params`].
struct JaxprTupleItems {
    items: Arc<[CoreIrValue]>,
    index: usize,
}

impl Iterator for JaxprTupleItems {
    type Item = Result<CoreIrValue, SourceError>;

    fn next(&mut self) -> Option<Self::Item> {
        let item = self.items.get(self.index)?;
        self.index += 1;
        Some(Ok(item.clone()))
    }
}

struct JaxprParamsValues {
    params: JaxprParams,
    keys: Option<Vec<String>>,
    index: usize,
}

impl Iterator for JaxprParamsValues {
    type Item = Result<CoreIrValue, SourceError>;

    fn next(&mut self) -> Option<Self::Item> {
        let values = self.params.read().map_err(|_| {
            SourceError::new(SourceErrorClass::RuntimeError, "Jaxpr params lock poisoned")
        });
        let Ok(values) = values else {
            return Some(Err(values.unwrap_err()));
        };
        let current_keys: Vec<String> = values.keys().cloned().collect();
        if let Some(expected) = &self.keys {
            if *expected != current_keys {
                return Some(Err(SourceError::new(
                    SourceErrorClass::RuntimeError,
                    "dictionary changed size during iteration",
                )));
            }
        } else {
            self.keys = Some(current_keys);
        }
        let keys = self.keys.as_ref().expect("keys initialized above");
        let key = keys.get(self.index)?;
        self.index += 1;
        Some(values.get(key).cloned().ok_or_else(|| {
            SourceError::new(
                SourceErrorClass::RuntimeError,
                "dictionary changed size during iteration",
            )
        }))
    }
}

struct JaxprParamsProvider {
    params: JaxprParams,
}

impl JaxprTraversalProvider for JaxprParamsProvider {
    fn values_iter(&self) -> Result<JaxprValueIterator, SourceError> {
        Ok(Box::new(JaxprParamsValues {
            params: self.params.clone(),
            keys: None,
            index: 0,
        }))
    }

    fn tuple_iter(&self, value: &CoreIrValue) -> Result<Option<JaxprValueIterator>, SourceError> {
        Ok(value.downcast_ref::<JaxprTuple>().map(|tuple| {
            Box::new(JaxprTupleItems {
                items: tuple.items(),
                index: 0,
            }) as JaxprValueIterator
        }))
    }

    fn as_jaxpr(&self, value: &CoreIrValue) -> Result<Option<Jaxpr>, SourceError> {
        Ok(value.downcast_ref::<Jaxpr>().cloned())
    }
}

/// A lazy, one-level iterator over Jaxprs stored in source-shaped params.
pub struct JaxprTraversalIter {
    provider: Arc<dyn JaxprTraversalProvider>,
    values: Option<JaxprValueIterator>,
    tuple_items: Option<JaxprValueIterator>,
    done: bool,
}

impl Iterator for JaxprTraversalIter {
    type Item = Result<Jaxpr, SourceError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        loop {
            if let Some(items) = &mut self.tuple_items {
                match items.next() {
                    Some(Ok(item)) => match self.provider.as_jaxpr(&item) {
                        Ok(Some(jaxpr)) => return Some(Ok(jaxpr)),
                        Ok(None) => continue,
                        Err(error) => {
                            self.done = true;
                            return Some(Err(error));
                        }
                    },
                    Some(Err(error)) => {
                        self.done = true;
                        return Some(Err(error));
                    }
                    None => self.tuple_items = None,
                }
            }

            if self.values.is_none() {
                match self.provider.values_iter() {
                    Ok(values) => self.values = Some(values),
                    Err(error) => {
                        self.done = true;
                        return Some(Err(error));
                    }
                }
            }
            let values = self.values.as_mut().expect("values initialized above");
            let value = match values.next() {
                Some(Ok(value)) => value,
                None => {
                    self.done = true;
                    return None;
                }
                Some(Err(error)) => {
                    self.done = true;
                    return Some(Err(error));
                }
            };
            match self.provider.tuple_iter(&value) {
                Ok(Some(items)) => self.tuple_items = Some(items),
                Ok(None) => match self.provider.as_jaxpr(&value) {
                    Ok(Some(jaxpr)) => return Some(Ok(jaxpr)),
                    Ok(None) => {}
                    Err(error) => {
                        self.done = true;
                        return Some(Err(error));
                    }
                },
                Err(error) => {
                    self.done = true;
                    return Some(Err(error));
                }
            }
        }
    }
}

/// Build a lazy traversal over one level of a parameter mapping.
pub fn jaxprs_in_params(params: &JaxprParams) -> JaxprTraversalIter {
    jaxprs_in_params_with_provider(Arc::new(JaxprParamsProvider {
        params: params.clone(),
    }))
}

/// Build the same traversal from a source-like fallible provider.
pub fn jaxprs_in_params_with_provider(
    provider: Arc<dyn JaxprTraversalProvider>,
) -> JaxprTraversalIter {
    JaxprTraversalIter {
        provider,
        values: None,
        tuple_items: None,
        done: false,
    }
}

/// Alias with an explicit provider-oriented name for adapter callers.
pub fn jaxprs_in_params_provider(provider: Arc<dyn JaxprTraversalProvider>) -> JaxprTraversalIter {
    jaxprs_in_params_with_provider(provider)
}

/// Build a traversal from an owned provider without requiring callers to
/// spell out the erased `Arc` adapter.
pub fn jaxprs_in_params_from_provider<P>(provider: P) -> JaxprTraversalIter
where
    P: JaxprTraversalProvider + 'static,
{
    jaxprs_in_params_with_provider(Arc::new(provider))
}

/// Convert accepted Rust parameter inputs to the canonical shared mapping.
///
/// Existing callers may continue passing a `BTreeMap`; its own iteration order
/// is preserved during conversion. Owned `IndexMap` values move directly into
/// a fresh shared mapping, while an existing `JaxprParams` handle is retained
/// by identity.
pub trait IntoJaxprParams {
    fn into_jaxpr_params(self) -> JaxprParams;
}

impl IntoJaxprParams for BTreeMap<String, CoreIrValue> {
    fn into_jaxpr_params(self) -> JaxprParams {
        Arc::new(RwLock::new(self.into_iter().collect()))
    }
}

impl IntoJaxprParams for IndexMap<String, CoreIrValue> {
    fn into_jaxpr_params(self) -> JaxprParams {
        Arc::new(RwLock::new(self))
    }
}

impl IntoJaxprParams for JaxprParams {
    fn into_jaxpr_params(self) -> JaxprParams {
        self
    }
}

/// Source `JaxprEqnContext`: the configuration and XLA metadata snapshot an
/// equation was created under.
///
/// The source interns these objects by value so equal snapshots are the same
/// object. The interning ABI is undecided, so this type keeps the snapshot and
/// leaves identity to the caller/provider (`Arc` sharing).
#[derive(Clone, Debug)]
pub struct JaxprEqnContext {
    xla_metadata: Option<Vec<(String, CoreIrValue)>>,
    configs: Vec<CoreIrValue>,
}

/// Provider seam for the state a [`JaxprEqnContext`] snapshots.
///
/// The source reads it from `current_xla_metadata()` and
/// `config.jaxpr_eqn_ctx_vals()`; those are provider- or config-owned and are
/// not reimplemented here.
pub trait JaxprEqnContextProvider {
    /// XLA metadata in the current scope, unsorted.
    fn current_xla_metadata(&self) -> Result<Option<Vec<(String, CoreIrValue)>>, SourceError>;

    /// The JAXPR-eqn-context configuration values, in registration order.
    fn jaxpr_eqn_ctx_values(&self) -> Result<Vec<CoreIrValue>, SourceError>;
}

impl JaxprEqnContext {
    /// Source `JaxprEqnContext.__new__`: sorts metadata by key and copies both
    /// fields out of the provider.
    pub fn new(provider: &dyn JaxprEqnContextProvider) -> Result<Self, SourceError> {
        let mut xla_metadata = provider.current_xla_metadata()?;
        if let Some(metadata) = &mut xla_metadata {
            metadata.sort_by(|left, right| left.0.cmp(&right.0));
        }
        Ok(Self {
            xla_metadata,
            configs: provider.jaxpr_eqn_ctx_values()?,
        })
    }

    /// Snapshot of the XLA metadata, sorted by key.
    pub fn xla_metadata(&self) -> Option<&[(String, CoreIrValue)]> {
        self.xla_metadata.as_deref()
    }

    /// Snapshot of the equation-context configuration values.
    pub fn configs(&self) -> &[CoreIrValue] {
        &self.configs
    }
}

/// Source `update_metadata`: merges `incoming` over `previous`, dropping
/// entries whose value the provider treats as Python `None`.
///
/// Reimplemented here because the manager needs it; the owning module
/// (`xla_metadata_lib.py`) is a later translation target.
pub fn update_xla_metadata_with(
    previous: Option<&[(String, CoreIrValue)]>,
    incoming: &[(String, CoreIrValue)],
    is_none: &dyn Fn(&CoreIrValue) -> bool,
) -> Vec<(String, CoreIrValue)> {
    let mut merged: Vec<(String, CoreIrValue)> =
        previous.map(|entries| entries.to_vec()).unwrap_or_default();
    for (key, value) in incoming {
        if let Some(existing) = merged.iter_mut().find(|(name, _)| name == key) {
            existing.1 = Arc::clone(value);
        } else {
            merged.push((key.clone(), Arc::clone(value)));
        }
    }
    merged.retain(|(_, value)| !is_none(value));
    merged
}

/// Value comparison for the manager's "metadata already current" check.
///
/// Source compares the metadata dictionaries by value; values are opaque here,
/// so equality is key equality plus value identity. A value-equality provider
/// belongs with the XLA-metadata state contract.
fn same_xla_metadata(
    current: &[(String, CoreIrValue)],
    incoming: &[(String, CoreIrValue)],
) -> bool {
    current.len() == incoming.len()
        && current
            .iter()
            .zip(incoming.iter())
            .all(|((left_key, left), (right_key, right))| {
                left_key == right_key && Arc::ptr_eq(left, right)
            })
}

/// Provider state the [`JaxprEqnContextManager`] saves and restores.
///
/// The source reads `config.xla_metadata_context_manager` and the
/// JAXPR-eqn-context config state directly; both are provider-owned here.
pub trait JaxprEqnContextStateProvider {
    /// Current thread-local XLA metadata, `None` when unset.
    fn xla_metadata_local(&self) -> Result<Option<Vec<(String, CoreIrValue)>>, SourceError>;

    /// Installs thread-local XLA metadata; `None` clears it.
    fn set_xla_metadata_local(
        &self,
        value: Option<Vec<(String, CoreIrValue)>>,
    ) -> Result<(), SourceError>;

    /// Swaps the thread-local equation-context configuration values and returns
    /// the previous ones.
    fn swap_local_jaxpr_eqn_ctx(
        &self,
        values: Vec<CoreIrValue>,
    ) -> Result<Vec<CoreIrValue>, SourceError>;

    /// Installs the thread-local equation-context configuration values.
    fn set_local_jaxpr_eqn_ctx(&self, values: Vec<CoreIrValue>) -> Result<(), SourceError>;

    /// Whether a value is Python `None`; used by `update_metadata` filtering.
    fn is_none(&self, value: &CoreIrValue) -> bool;
}

/// Source `JaxprEqnContextManager`: scopes a context snapshot over the current
/// thread and restores the previous metadata and configuration values.
pub struct JaxprEqnContextManager<'a> {
    context: JaxprEqnContext,
    provider: &'a dyn JaxprEqnContextStateProvider,
    previous_xla_metadata: Option<Option<Vec<(String, CoreIrValue)>>>,
    previous_configs: Option<Vec<CoreIrValue>>,
    active: bool,
}

impl<'a> JaxprEqnContextManager<'a> {
    pub fn new(context: JaxprEqnContext, provider: &'a dyn JaxprEqnContextStateProvider) -> Self {
        Self {
            context,
            provider,
            previous_xla_metadata: None,
            previous_configs: None,
            active: false,
        }
    }

    /// Source `__enter__`: installs the context's metadata when it adds
    /// information, then swaps the configuration values.
    pub fn enter(&mut self) -> Result<(), SourceError> {
        let previous = self.provider.xla_metadata_local()?;
        if let Some(incoming) = self.context.xla_metadata() {
            let unchanged = previous
                .as_deref()
                .is_some_and(|current| same_xla_metadata(current, incoming));
            if !unchanged {
                let merged = update_xla_metadata_with(previous.as_deref(), incoming, &|value| {
                    self.provider.is_none(value)
                });
                self.provider.set_xla_metadata_local(Some(merged))?;
            }
        }
        self.previous_xla_metadata = Some(previous);
        self.previous_configs = Some(
            self.provider
                .swap_local_jaxpr_eqn_ctx(self.context.configs().to_vec())?,
        );
        self.active = true;
        Ok(())
    }

    /// Source `__exit__`: restores both saved states.
    pub fn exit(&mut self) -> Result<(), SourceError> {
        if !self.active {
            return Ok(());
        }
        self.active = false;
        if let Some(previous) = self.previous_xla_metadata.take() {
            self.provider.set_xla_metadata_local(previous)?;
        }
        if let Some(previous) = self.previous_configs.take() {
            self.provider.set_local_jaxpr_eqn_ctx(previous)?;
        }
        Ok(())
    }
}

impl Drop for JaxprEqnContextManager<'_> {
    fn drop(&mut self) {
        // Source restores in `__exit__`; dropping is the Rust equivalent for
        // unwinding paths. Restoration failures are reported by `exit`, which
        // callers use when the result matters.
        let _ = self.exit();
    }
}

/// Source `resolve_input_effects`: resolves integer-indexed
/// `JaxprInputEffect`s to the equation inputs and drops them when the input is a
/// literal.
///
/// The common case returns the input set unchanged, mirroring the source's
/// early `return effs` when no effect is an integer-indexed input effect.
pub fn resolve_input_effects(effects: &Effects, invars: &[Atom]) -> Effects {
    let needs_resolution = effects
        .iter()
        .any(|value| value.as_effect().jaxpr_input_atom_effect().is_some());
    if !needs_resolution {
        return effects.clone();
    }
    let mut resolved = Effects::new();
    for value in effects.iter() {
        match value.as_effect().jaxpr_input_atom_effect() {
            Some(indexed) => {
                let index = *indexed.input();
                let invar = invars.get(index).unwrap_or_else(|| {
                    panic!(
                        "input effect index {index} is outside {} invars",
                        invars.len()
                    )
                });
                let Atom::Var(variable) = invar else {
                    // Source drops effects bound to literal inputs.
                    continue;
                };
                let replaced = indexed.with_input_var(variable).unwrap_or_else(|| {
                    panic!(
                        "input effect class {:?} cannot represent a variable input",
                        indexed.source_class_id()
                    )
                });
                resolved.insert(replaced);
            }
            None => {
                resolved.insert(value.clone());
            }
        }
    }
    resolved
}

/// Storage-only Jaxpr equation. SourceInfo and context are injected opaque
/// handles owned by their future source-shaped modules.
#[derive(Clone)]
pub struct JaxprEqn {
    identity: Arc<()>,
    invars: SharedList<Atom>,
    outvars: SharedList<Var>,
    primitive: PrimitiveRef,
    params: JaxprParams,
    effects: Arc<Effects>,
    source_info: OpaqueCoreRef,
    ctx: OpaqueCoreRef,
}

#[derive(Default)]
pub struct JaxprEqnReplacement {
    pub invars: Option<Vec<Atom>>,
    pub outvars: Option<Vec<Var>>,
    pub primitive: Option<PrimitiveRef>,
    pub params: Option<JaxprParams>,
    pub effects: Option<Effects>,
    pub source_info: Option<OpaqueCoreRef>,
    pub ctx: Option<OpaqueCoreRef>,
}

/// Source `_shift_arg_names`: keeps debug argument names aligned with `invars`
/// as the const/invar boundary moves.
///
/// `delta > 0` exposes that many constvars as invars, padded with unnamed
/// entries; `delta < 0` turns that many leading invars into constvars.
pub fn shift_arg_names(
    debug_info: &super::linear_util::DebugInfo,
    delta: isize,
) -> super::linear_util::DebugInfo {
    use super::linear_util::DebugInfoReplacement;
    if delta == 0 {
        return debug_info.clone();
    }
    let Some(names) = debug_info.arg_names() else {
        return debug_info.clone();
    };
    let shifted: Vec<String> = if delta > 0 {
        let padding = usize::try_from(delta).expect("positive shift fits usize");
        std::iter::repeat_n(String::new(), padding)
            .chain(names.iter().cloned())
            .collect()
    } else {
        let start = delta.unsigned_abs().min(names.len());
        names[start..].to_vec()
    };
    debug_info.replace(DebugInfoReplacement {
        arg_names: Some(Some(shifted)),
        ..DebugInfoReplacement::default()
    })
}

/// One source `(const, aval)` pair produced by `jaxpr_const_args`.
#[derive(Clone, Debug)]
pub struct JaxprConstArg {
    pub value: CoreIrValue,
    pub aval: AbstractValueRef,
}

/// Provider seam for the const-argument scan.
///
/// The source reads two config values (`use_simplified_jaxpr_constants`,
/// `embedded_constants_max_bytes`) and asks `is_hoistable`, whose array-shape
/// and `nbytes` behaviour is an open host-value frontier. Those stay with the
/// provider; the scan itself is translated.
pub trait JaxprConstArgsProvider {
    /// Source `config.use_simplified_jaxpr_constants.value`.
    fn use_simplified_jaxpr_constants(&self) -> bool;

    /// Source `is_hoistable`, including its tracer exclusion.
    fn is_hoistable(&self, value: &CoreIrValue) -> Result<bool, SourceError>;
}

fn const_arg_key(value: &CoreIrValue) -> usize {
    // Source keys the dedup map by `id(value)`.
    Arc::as_ptr(value) as *const () as usize
}

fn upsert_const_arg(entries: &mut Vec<(usize, JaxprConstArg)>, key: usize, arg: JaxprConstArg) {
    match entries.iter_mut().find(|(existing, _)| *existing == key) {
        Some((_, existing)) => *existing = arg,
        None => entries.push((key, arg)),
    }
}

/// Source `jaxpr_const_args`: hoistable constants of this jaxpr and its
/// parameter subjaxprs, deduplicated by object identity.
pub fn jaxpr_const_args(
    jaxpr: &Jaxpr,
    provider: &dyn JaxprConstArgsProvider,
) -> Result<Vec<JaxprConstArg>, SourceError> {
    if !provider.use_simplified_jaxpr_constants() {
        return Ok(Vec::new());
    }
    let consts: Vec<CoreIrValue> = jaxpr.consts().read().expect("jaxpr consts lock").clone();
    let constvars: Vec<Var> = jaxpr
        .constvars()
        .read()
        .expect("jaxpr constvars lock")
        .clone();
    let mut by_id: Vec<(usize, JaxprConstArg)> = Vec::new();
    for (value, var) in consts.iter().zip(constvars.iter()) {
        if provider.is_hoistable(value)? {
            upsert_const_arg(
                &mut by_id,
                const_arg_key(value),
                JaxprConstArg {
                    value: value.clone(),
                    aval: var.aval(),
                },
            );
        }
    }
    let eqns: Vec<JaxprEqn> = jaxpr.eqns().read().expect("jaxpr eqns lock").clone();
    for eqn in &eqns {
        for arg in eqn_params_const_args(&eqn.params(), provider)? {
            upsert_const_arg(&mut by_id, const_arg_key(&arg.value), arg);
        }
    }
    Ok(by_id.into_iter().map(|(_, arg)| arg).collect())
}

/// Source `eqn_params_const_args`: const arguments of the parameter subjaxprs.
pub fn eqn_params_const_args(
    params: &JaxprParams,
    provider: &dyn JaxprConstArgsProvider,
) -> Result<Vec<JaxprConstArg>, SourceError> {
    let mut by_id: Vec<(usize, JaxprConstArg)> = Vec::new();
    for jaxpr in jaxprs_in_params(params) {
        let jaxpr = jaxpr?;
        for arg in jaxpr_const_args(&jaxpr, provider)? {
            upsert_const_arg(&mut by_id, const_arg_key(&arg.value), arg);
        }
    }
    Ok(by_id.into_iter().map(|(_, arg)| arg).collect())
}

/// Source `join_effects`: the union of the given effect sets.
///
/// Source equality decides membership, matching the `set` union of
/// heterogeneous `Effect` values.
pub fn join_effects(effects: &[&Effects]) -> Effects {
    let mut joined = Effects::new();
    for set in effects {
        for value in set.iter() {
            joined.insert(value.clone());
        }
    }
    joined
}

/// Source `Inline`: the inlining policy attached to a nested jitted function.
///
/// The source is an `enum.Enum` whose values are the lower-case strings below;
/// `FromStr` accepts exactly those values, and `as_str` returns them, so the
/// Rust form can be parsed from and printed as the source value.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum Inline {
    /// Inlined during JAX tracing into enclosing Jaxprs.
    JaxEarly,
    /// Inlined during JAX-to-MLIR lowering.
    JaxLate,
    /// Preserved in MLIR and marked for early inlining by XLA.
    XlaEarly,
    /// Preserved in MLIR and marked for late inlining by XLA.
    XlaLate,
    /// Automatic policy chosen by JAX and XLA.
    Auto,
}

impl Inline {
    /// Source enum value string.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::JaxEarly => "jax_early",
            Self::JaxLate => "jax_late",
            Self::XlaEarly => "xla_early",
            Self::XlaLate => "xla_late",
            Self::Auto => "auto",
        }
    }
}

/// Source enum lookup failure: `ValueError: 'x' is not a valid Inline`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct InvalidInline(pub String);

impl fmt::Display for InvalidInline {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "'{}' is not a valid Inline", self.0)
    }
}

impl std::error::Error for InvalidInline {}

impl std::str::FromStr for Inline {
    type Err = InvalidInline;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "jax_early" => Ok(Self::JaxEarly),
            "jax_late" => Ok(Self::JaxLate),
            "xla_early" => Ok(Self::XlaEarly),
            "xla_late" => Ok(Self::XlaLate),
            "auto" => Ok(Self::Auto),
            other => Err(InvalidInline(other.to_owned())),
        }
    }
}

impl fmt::Display for Inline {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Python `str(Inline.JAX_EARLY)` prints `Inline.JAX_EARLY`.
        let name = match self {
            Self::JaxEarly => "JAX_EARLY",
            Self::JaxLate => "JAX_LATE",
            Self::XlaEarly => "XLA_EARLY",
            Self::XlaLate => "XLA_LATE",
            Self::Auto => "AUTO",
        };
        write!(formatter, "Inline.{name}")
    }
}

/// Source `positional_effects`: rewrites variable inputs to their invar
/// position.
///
/// The source's fast path returns the effect set unchanged when no effect is a
/// `JaxprInputEffect`; effects whose input is not an invar are dropped.
pub fn positional_effects(jaxpr: &Jaxpr) -> Effects {
    let effects = jaxpr.effects();
    let needs_rewrite = effects
        .iter()
        .any(|value| value.as_effect().jaxpr_input_effect_var().is_some());
    if !needs_rewrite {
        return (*effects).clone();
    }
    let invars = jaxpr.invars().read().expect("jaxpr invars lock").clone();
    let mut rewritten = Effects::new();
    for value in effects.iter() {
        match value.as_effect().jaxpr_input_effect_var() {
            Some(typed) => {
                let Some(position) = invars.iter().position(|invar| invar == typed.input()) else {
                    // Source drops effects whose input is not an invar.
                    continue;
                };
                let replaced = typed.with_input_index(position).unwrap_or_else(|| {
                    panic!(
                        "input effect class {:?} cannot represent an index input",
                        typed.source_class_id()
                    )
                });
                rewritten.insert(replaced);
            }
            None => {
                rewritten.insert(value.clone());
            }
        }
    }
    rewritten
}

/// Source `subst_input_effects`: substitutes variable inputs through `env`.
pub fn subst_input_effects(effects: &Effects, env: &dyn Fn(&Var) -> Option<Var>) -> Effects {
    let mut substituted = Effects::new();
    for value in effects.iter() {
        match value.as_effect().jaxpr_input_effect_var() {
            Some(typed) => {
                let replacement = env(typed.input()).unwrap_or_else(|| typed.input().clone());
                let rebuilt = typed.with_input_var(&replacement).unwrap_or_else(|| {
                    panic!(
                        "input effect class {:?} cannot represent a variable input",
                        typed.source_class_id()
                    )
                });
                substituted.insert(rebuilt);
            }
            None => {
                substituted.insert(value.clone());
            }
        }
    }
    substituted
}

/// Source `eqn_effects`: positional effect set resolved against equation inputs.
pub fn eqn_effects(jaxpr: &Jaxpr, invars: &[Atom]) -> Effects {
    resolve_input_effects(&positional_effects(jaxpr), invars)
}

/// Source `new_jaxpr_eqn`: the single entry point every equation goes through.
///
/// Defaults mirror the source: `source_info` falls back to `new_source_info()`
/// and `ctx` to the caller-supplied context snapshot, effects are resolved
/// against the inputs first. The source's `enable_checks` assertions are
/// guaranteed by construction here: `Atom` is exactly `Var | Literal`, and
/// `outvars` is `Vec<Var>`.
pub fn new_jaxpr_eqn(
    invars: Vec<Atom>,
    outvars: Vec<Var>,
    primitive: PrimitiveRef,
    params: impl IntoJaxprParams,
    effects: Effects,
    source_info: Option<crate::_src::source_info_util::SourceInfo>,
    ctx: JaxprEqnContext,
) -> JaxprEqn {
    let source_info = source_info.unwrap_or_else(crate::_src::source_info_util::new_source_info);
    let effects = resolve_input_effects(&effects, &invars);
    JaxprEqn::new(
        invars,
        outvars,
        primitive,
        params,
        effects,
        Arc::new(source_info),
        Arc::new(ctx),
    )
}

impl JaxprEqn {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        invars: Vec<Atom>,
        outvars: Vec<Var>,
        primitive: PrimitiveRef,
        params: impl IntoJaxprParams,
        effects: Effects,
        source_info: OpaqueCoreRef,
        ctx: OpaqueCoreRef,
    ) -> Self {
        Self {
            identity: Arc::new(()),
            invars: Arc::new(RwLock::new(invars)),
            outvars: Arc::new(RwLock::new(outvars)),
            primitive,
            params: params.into_jaxpr_params(),
            effects: Arc::new(effects),
            source_info,
            ctx,
        }
    }

    pub fn invars(&self) -> SharedList<Atom> {
        self.invars.clone()
    }

    pub fn outvars(&self) -> SharedList<Var> {
        self.outvars.clone()
    }

    pub fn primitive(&self) -> PrimitiveRef {
        self.primitive.clone()
    }

    pub fn params(&self) -> JaxprParams {
        self.params.clone()
    }

    pub fn effects(&self) -> Arc<Effects> {
        self.effects.clone()
    }

    pub fn source_info(&self) -> OpaqueCoreRef {
        self.source_info.clone()
    }

    pub fn ctx(&self) -> OpaqueCoreRef {
        self.ctx.clone()
    }

    /// Test source object identity (`eqn_a is eqn_b`). Cloning aliases this
    /// equation identity; construction and replacement create fresh objects.
    pub fn is_same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.identity, &other.identity)
    }

    pub fn replace(&self, replacement: JaxprEqnReplacement) -> Self {
        Self {
            identity: Arc::new(()),
            invars: replacement
                .invars
                .map(|value| Arc::new(RwLock::new(value)))
                .unwrap_or_else(|| self.invars.clone()),
            outvars: replacement
                .outvars
                .map(|value| Arc::new(RwLock::new(value)))
                .unwrap_or_else(|| self.outvars.clone()),
            primitive: replacement
                .primitive
                .unwrap_or_else(|| self.primitive.clone()),
            params: replacement.params.unwrap_or_else(|| self.params.clone()),
            effects: replacement
                .effects
                .map(Arc::new)
                .unwrap_or_else(|| self.effects.clone()),
            source_info: replacement
                .source_info
                .unwrap_or_else(|| self.source_info.clone()),
            ctx: replacement.ctx.unwrap_or_else(|| self.ctx.clone()),
        }
    }
}

/// Return the equation that last consumes each non-literal Jaxpr variable.
///
/// Output variables are seeded first with `None`, then equations are visited
/// from last to first and each equation's inputs from first to last. An
/// insertion-ordered map preserves the source dictionary order; `entry` keeps
/// the first insertion position and protects output variables from later
/// equation uses.
pub fn last_used(jaxpr: &Jaxpr) -> IndexMap<Var, Option<JaxprEqn>> {
    let mut last_used = IndexMap::new();
    let outvars_handle = jaxpr.outvars();
    let outvars = outvars_handle.read().expect("Jaxpr outvars lock poisoned");
    for atom in outvars.iter() {
        if let Atom::Var(var) = atom {
            last_used.entry(var.clone()).or_insert(None);
        }
    }
    drop(outvars);

    let eqns_handle = jaxpr.eqns();
    let eqns = eqns_handle.read().expect("Jaxpr eqns lock poisoned");
    for eqn in eqns.iter().rev() {
        let invars_handle = eqn.invars();
        let invars = invars_handle
            .read()
            .expect("Jaxpr eqn invars lock poisoned");
        for atom in invars.iter() {
            if let Atom::Var(var) = atom {
                last_used
                    .entry(var.clone())
                    .or_insert_with(|| Some(eqn.clone()));
            }
        }
    }
    last_used
}

/// Remove variables whose final use is the supplied equation.
///
/// Input atoms are snapshotted while the equation lock is held, then all
/// equation guards are released before environment values are removed. The
/// source set iteration order is intentionally unspecified; no sorting is
/// imposed here. Earlier deletions remain if a later lookup or deletion fails.
#[allow(clippy::mutable_key_type)]
pub fn clean_up_dead_vars<V>(
    eqn: &JaxprEqn,
    env: &mut IndexMap<Var, V>,
    last_used: &IndexMap<Var, Option<JaxprEqn>>,
) -> Result<(), CoreIrError> {
    let invars_handle = eqn.invars();
    let invars = invars_handle
        .read()
        .expect("Jaxpr eqn invars lock poisoned");
    let vars: HashSet<Var> = invars
        .iter()
        .filter_map(|atom| match atom {
            Atom::Var(var) => Some(var.clone()),
            Atom::Literal(_) => None,
        })
        .collect();
    drop(invars);

    for var in vars {
        let Some(last_eqn) = last_used.get(&var) else {
            return Err(CoreIrError::KeyError { key: var });
        };
        if last_eqn
            .as_ref()
            .is_some_and(|last_eqn| last_eqn.is_same(eqn))
            && env.shift_remove(&var).is_none()
        {
            return Err(CoreIrError::KeyError { key: var });
        }
    }
    Ok(())
}

/// Output produced by binding one primitive during [`eval_jaxpr`].
#[derive(Clone)]
pub enum EvalOutput {
    Single(CoreIrValue),
    Multiple(Vec<CoreIrValue>),
}

/// Provider seam for primitive dispatch, type checking, and context scoping
/// during [`eval_jaxpr`] and [`jaxpr_as_fun`].
pub trait JaxprEvalProvider {
    fn enable_checks(&self) -> bool {
        false
    }

    fn typecheck(&self, _aval: &AbstractValueRef, _val: &CoreIrValue) -> Result<bool, CoreIrError> {
        Ok(true)
    }

    fn current_name_stack(&self) -> crate::_src::source_info_util::NameStack {
        crate::_src::source_info_util::NameStack::new()
    }

    fn enter_eqn_context(
        &mut self,
        _eqn: &JaxprEqn,
        _source_info: &crate::_src::source_info_util::SourceInfo,
    ) -> Result<(), SourceError> {
        Ok(())
    }

    fn exit_eqn_context(&mut self, _eqn: &JaxprEqn) -> Result<(), SourceError> {
        Ok(())
    }

    fn bind_primitive(
        &mut self,
        eqn: &JaxprEqn,
        args: &[CoreIrValue],
        bind_params: JaxprParams,
        source_info: &crate::_src::source_info_util::SourceInfo,
    ) -> Result<EvalOutput, CoreIrError>;
}

/// Source `eval_jaxpr`: evaluate `jaxpr` sequentially over equations with
/// dead-variable cleanup and provider-scoped source/context handling.
#[allow(clippy::mutable_key_type)]
pub fn eval_jaxpr(
    jaxpr: &Jaxpr,
    consts: &[CoreIrValue],
    args: &[CoreIrValue],
    propagate_source_info: bool,
    provider: &mut dyn JaxprEvalProvider,
) -> Result<Vec<CoreIrValue>, JaxprError> {
    let mut env: IndexMap<Var, CoreIrValue> = IndexMap::new();

    let read = |atom: &Atom, env: &IndexMap<Var, CoreIrValue>| -> Result<CoreIrValue, JaxprError> {
        match atom {
            Atom::Literal(literal) => Ok(literal.val()),
            Atom::Var(var) => env
                .get(var)
                .cloned()
                .ok_or_else(|| JaxprError::Core(CoreIrError::KeyError { key: var.clone() })),
        }
    };

    let write = |var: &Var,
                 val: CoreIrValue,
                 env: &mut IndexMap<Var, CoreIrValue>,
                 provider: &dyn JaxprEvalProvider|
     -> Result<(), JaxprError> {
        if provider.enable_checks() {
            let ok = provider
                .typecheck(&var.aval(), &val)
                .map_err(JaxprError::Core)?;
            if !ok {
                return Err(JaxprError::Assertion {
                    message: "eval_jaxpr typecheck failed".to_owned(),
                });
            }
        }
        if !var.is_drop_var() {
            env.insert(var.clone(), val);
        }
        Ok(())
    };

    let all_invars = jaxpr
        .all_invars()
        .read()
        .expect("Jaxpr all_invars lock poisoned")
        .clone();
    let expected_inputs = consts.len() + args.len();
    if all_invars.len() != expected_inputs {
        return Err(JaxprError::Assertion {
            message: format!(
                "eval_jaxpr expected {} inputs (consts + args), got {}",
                all_invars.len(),
                expected_inputs
            ),
        });
    }
    for (var, val) in all_invars
        .iter()
        .zip(consts.iter().chain(args.iter()).cloned())
    {
        write(var, val, &mut env, provider)?;
    }

    let lu = last_used(jaxpr);
    let eqns = jaxpr
        .eqns()
        .read()
        .expect("Jaxpr eqns lock poisoned")
        .clone();
    for eqn in eqns {
        let bind_params = eqn
            .primitive()
            .as_primitive()
            .map(|prim| prim.get_bind_params(eqn.params()))
            .unwrap_or_else(|| eqn.params());
        let eqn_source_ref = eqn.source_info();
        let eqn_si = (&*eqn_source_ref as &dyn Any)
            .downcast_ref::<crate::_src::source_info_util::SourceInfo>()
            .cloned()
            .unwrap_or_else(crate::_src::source_info_util::new_source_info);
        let name_stack = provider.current_name_stack() + eqn_si.name_stack().clone();
        let traceback = if propagate_source_info {
            eqn_si.traceback().cloned()
        } else {
            None
        };
        let scoped_source_info =
            crate::_src::source_info_util::SourceInfo::new(traceback, name_stack);

        let invars = eqn
            .invars()
            .read()
            .expect("JaxprEqn invars lock poisoned")
            .clone();
        let mut in_vals = Vec::with_capacity(invars.len());
        for invar in &invars {
            in_vals.push(read(invar, &env)?);
        }

        provider
            .enter_eqn_context(&eqn, &scoped_source_info)
            .map_err(JaxprError::Source)?;
        let bind_result = provider.bind_primitive(&eqn, &in_vals, bind_params, &scoped_source_info);
        let exit_result = provider.exit_eqn_context(&eqn);
        let ans = match bind_result {
            Ok(ans) => {
                exit_result.map_err(JaxprError::Source)?;
                ans
            }
            Err(error) => {
                if let Err(exit_error) = exit_result {
                    return Err(JaxprError::Source(exit_error));
                }
                return Err(JaxprError::Core(error));
            }
        };

        let outvars = eqn
            .outvars()
            .read()
            .expect("JaxprEqn outvars lock poisoned")
            .clone();
        if eqn.primitive().multiple_results() {
            let EvalOutput::Multiple(vals) = ans else {
                return Err(JaxprError::Assertion {
                    message: "multiple_results primitive must return EvalOutput::Multiple"
                        .to_owned(),
                });
            };
            if vals.len() != outvars.len() {
                return Err(JaxprError::Assertion {
                    message: format!(
                        "multiple_results primitive returned {} values for {} outvars",
                        vals.len(),
                        outvars.len()
                    ),
                });
            }
            for (outvar, val) in outvars.iter().zip(vals) {
                write(outvar, val, &mut env, provider)?;
            }
        } else {
            let EvalOutput::Single(val) = ans else {
                return Err(JaxprError::Assertion {
                    message: "single-result primitive must return EvalOutput::Single".to_owned(),
                });
            };
            if outvars.len() != 1 {
                return Err(JaxprError::Assertion {
                    message: format!(
                        "single-result primitive expected 1 outvar, got {}",
                        outvars.len()
                    ),
                });
            }
            write(&outvars[0], val, &mut env, provider)?;
        }

        clean_up_dead_vars(&eqn, &mut env, &lu).map_err(JaxprError::Core)?;
    }

    let outvars = jaxpr
        .outvars()
        .read()
        .expect("Jaxpr outvars lock poisoned")
        .clone();
    let mut outputs = Vec::with_capacity(outvars.len());
    for outvar in &outvars {
        outputs.push(read(outvar, &env)?);
    }
    Ok(outputs)
}

/// Source `jaxpr_as_fun`: evaluate a closed `Jaxpr` with its attached constants.
pub fn jaxpr_as_fun(
    closed_jaxpr: &Jaxpr,
    args: &[CoreIrValue],
    provider: &mut dyn JaxprEvalProvider,
) -> Result<Vec<CoreIrValue>, JaxprError> {
    let consts = closed_jaxpr
        .consts()
        .read()
        .expect("Jaxpr consts lock poisoned")
        .clone();
    eval_jaxpr(closed_jaxpr, &consts, args, true, provider)
}

#[derive(Clone)]
struct JaxprInner {
    all_invars: SharedList<Var>,
    outvars: SharedList<Atom>,
    eqns: SharedList<JaxprEqn>,
    effects: Arc<Effects>,
    debug_info: Arc<DebugInfo>,
    is_high: bool,
    consts: SharedList<CoreIrValue>,
}

/// A single Jaxpr representation. The legacy ClosedJaxpr layout is not
/// recreated; legacy construction returns another handle to this layout.
#[derive(Clone)]
pub struct Jaxpr {
    inner: Arc<JaxprInner>,
}

/// Lazy equation cursor used by [`subjaxprs`]. Equation storage is read only
/// for the current index, so appends/removals remain visible between yields.
pub struct SubJaxprsIter {
    jaxpr: Jaxpr,
    eqn_index: usize,
    params: Option<JaxprTraversalIter>,
    done: bool,
}

impl Iterator for SubJaxprsIter {
    type Item = Result<Jaxpr, SourceError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        loop {
            if let Some(params) = &mut self.params {
                match params.next() {
                    Some(result) => return Some(result),
                    None => self.params = None,
                }
            }

            let eqns = self.jaxpr.eqns();
            let eqn = match eqns.read() {
                Ok(eqns) => eqns.get(self.eqn_index).cloned(),
                Err(_) => {
                    self.done = true;
                    return Some(Err(SourceError::new(
                        SourceErrorClass::RuntimeError,
                        "Jaxpr equations lock poisoned",
                    )));
                }
            };
            let Some(eqn) = eqn else {
                self.done = true;
                return None;
            };
            self.eqn_index += 1;
            self.params = Some(jaxprs_in_params(&eqn.params()));
        }
    }
}

/// Lazily yield direct one-level sub-Jaxprs in equation and parameter order.
pub fn subjaxprs(jaxpr: &Jaxpr) -> SubJaxprsIter {
    SubJaxprsIter {
        jaxpr: jaxpr.clone(),
        eqn_index: 0,
        params: None,
        done: false,
    }
}

impl fmt::Debug for Jaxpr {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Jaxpr")
            .field("identity", &(Arc::as_ptr(&self.inner) as usize))
            .finish()
    }
}

impl PartialEq for Jaxpr {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }
}

impl Eq for Jaxpr {}

impl Hash for Jaxpr {
    fn hash<H: Hasher>(&self, state: &mut H) {
        (Arc::as_ptr(&self.inner) as usize).hash(state);
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum JaxprFieldName {
    Constvars,
    Invars,
    Outvars,
    Eqns,
    Effects,
    DebugInfo,
    IsHigh,
    Consts,
}

pub enum JaxprField {
    Constvars(Option<Vec<Var>>),
    Invars(Option<Vec<Var>>),
    Outvars(Option<Vec<Atom>>),
    Eqns(Option<Vec<JaxprEqn>>),
    Effects(Effects),
    DebugInfo(DebugInfo),
    IsHigh(bool),
    Consts(Option<Vec<CoreIrValue>>),
    Jaxpr(Option<Jaxpr>),
    SourceRepr(Arc<dyn Fn() -> Result<String, SourceError> + Send + Sync>),
}

impl JaxprField {
    /// Build an opaque dynamic value with an explicit, fallible source
    /// representation provider. Provider errors retain their class and cause.
    pub fn with_source_repr<F>(provider: F) -> Self
    where
        F: Fn() -> Result<String, SourceError> + Send + Sync + 'static,
    {
        Self::SourceRepr(Arc::new(provider))
    }

    /// The fallible source-facing representation used when this typed value
    /// is carried by an unknown keyword. Opaque values require a provider;
    /// this boundary never guesses from Rust's type/debug representation.
    pub fn try_source_repr(&self) -> Result<String, SourceError> {
        match self {
            Self::Constvars(None)
            | Self::Invars(None)
            | Self::Outvars(None)
            | Self::Eqns(None)
            | Self::Consts(None)
            | Self::Jaxpr(None) => Ok("None".to_owned()),
            Self::Constvars(Some(_))
            | Self::Invars(Some(_))
            | Self::Outvars(Some(_))
            | Self::Eqns(Some(_))
            | Self::Consts(Some(_))
            | Self::Effects(_)
            | Self::DebugInfo(_)
            | Self::Jaxpr(Some(_)) => Err(SourceError::new(
                SourceErrorClass::ProviderError,
                "JaxprField value requires a source representation provider",
            )),
            Self::IsHigh(value) => Ok(if *value { "True" } else { "False" }.to_owned()),
            Self::SourceRepr(provider) => provider(),
        }
    }
}

#[derive(Default)]
pub struct JaxprReplacement {
    pub constvars: Option<Option<Vec<Var>>>,
    pub invars: Option<Option<Vec<Var>>>,
    pub outvars: Option<Option<Vec<Atom>>>,
    pub eqns: Option<Option<Vec<JaxprEqn>>>,
    pub effects: Option<Effects>,
    pub debug_info: Option<DebugInfo>,
    pub is_high: Option<bool>,
    pub consts: Option<Option<Vec<CoreIrValue>>>,
}

impl Jaxpr {
    #[allow(clippy::too_many_arguments)]
    pub fn new_normal(
        runtime: &dyn JaxprConstructionRuntime,
        constvars: Vec<Var>,
        invars: Vec<Var>,
        outvars: Vec<Atom>,
        eqns: Vec<JaxprEqn>,
        effects: Effects,
        debug_info: Option<DebugInfo>,
        is_high: bool,
        consts: Option<Vec<CoreIrValue>>,
    ) -> Result<Self, JaxprError> {
        let consts = consts.unwrap_or_default();
        if !consts.is_empty() && consts.len() != constvars.len() {
            return Err(JaxprError::Assertion {
                message: "consts, when attached, must pair with constvars".to_owned(),
            });
        }
        let mut all_invars = constvars.clone();
        all_invars.extend(invars);
        let mut debug_info = match debug_info {
            Some(value) => value,
            None => super::linear_util::_missing_debug_info("core.Jaxpr")
                .map_err(JaxprError::Deprecation)?,
        };
        debug_info = debug_info
            .resolve_result_paths()
            .map_err(JaxprError::Source)?;
        if !constvars.is_empty() && consts.is_empty() {
            debug_info = shift_jaxpr_arg_names(&debug_info, constvars.len() as isize);
        }
        if runtime.enable_checks() {
            debug_info
                .try_assert_arg_names(all_invars.len() - consts.len())
                .map_err(JaxprError::Source)?;
        }
        if runtime.enable_checks() {
            debug_info
                .try_assert_result_paths(outvars.len())
                .map_err(JaxprError::Source)?;
        }
        Ok(Self {
            inner: Arc::new(JaxprInner {
                all_invars: Arc::new(RwLock::new(all_invars)),
                outvars: Arc::new(RwLock::new(outvars)),
                eqns: Arc::new(RwLock::new(eqns)),
                effects: Arc::new(effects),
                debug_info: Arc::new(debug_info),
                is_high,
                consts: Arc::new(RwLock::new(consts)),
            }),
        })
    }

    pub fn from_legacy(jaxpr: &Self, consts: Vec<CoreIrValue>) -> Result<Self, JaxprError> {
        let all_len = jaxpr
            .inner
            .all_invars
            .read()
            .map_err(|_| JaxprError::Assertion {
                message: "all_invars lock poisoned".to_owned(),
            })?
            .len();
        if consts.len() > all_len {
            return Err(JaxprError::Assertion {
                message: "consts cannot exceed all_invars".to_owned(),
            });
        }
        let old_len = jaxpr.num_consts();
        let delta = old_len as isize - consts.len() as isize;
        let debug_info = if delta == 0 {
            jaxpr.inner.debug_info.clone()
        } else {
            Arc::new(shift_jaxpr_arg_names(&jaxpr.inner.debug_info, delta))
        };
        Ok(Self {
            inner: Arc::new(JaxprInner {
                all_invars: jaxpr.inner.all_invars.clone(),
                outvars: jaxpr.inner.outvars.clone(),
                eqns: jaxpr.inner.eqns.clone(),
                effects: jaxpr.inner.effects.clone(),
                debug_info,
                is_high: jaxpr.inner.is_high,
                consts: Arc::new(RwLock::new(consts)),
            }),
        })
    }

    /// Source object identity (`id(jaxpr)`), used by shared-jaxpr printing.
    pub fn allocation_id(&self) -> usize {
        Arc::as_ptr(&self.inner) as usize
    }

    pub fn all_invars(&self) -> SharedList<Var> {
        self.inner.all_invars.clone()
    }

    pub fn constvars(&self) -> SharedList<Var> {
        let count = self.num_consts();
        let values = self
            .inner
            .all_invars
            .read()
            .expect("Jaxpr all_invars lock poisoned");
        Arc::new(RwLock::new(values[..count].to_vec()))
    }

    pub fn consts(&self) -> SharedList<CoreIrValue> {
        self.inner.consts.clone()
    }

    pub fn literals(&self) -> SharedList<CoreIrValue> {
        self.consts()
    }

    pub fn invars(&self) -> SharedList<Var> {
        let count = self.num_consts();
        if count == 0 {
            return self.inner.all_invars.clone();
        }
        let values = self
            .inner
            .all_invars
            .read()
            .expect("Jaxpr all_invars lock poisoned");
        Arc::new(RwLock::new(values[count..].to_vec()))
    }

    pub fn outvars(&self) -> SharedList<Atom> {
        self.inner.outvars.clone()
    }

    pub fn eqns(&self) -> SharedList<JaxprEqn> {
        self.inner.eqns.clone()
    }

    pub fn effects(&self) -> Arc<Effects> {
        self.inner.effects.clone()
    }

    pub fn debug_info(&self) -> Arc<DebugInfo> {
        self.inner.debug_info.clone()
    }

    pub fn is_high(&self) -> bool {
        self.inner.is_high
    }

    pub fn num_consts(&self) -> usize {
        self.inner
            .consts
            .read()
            .expect("Jaxpr consts lock poisoned")
            .len()
    }

    pub fn jaxpr(&self) -> Self {
        self.clone()
    }

    pub fn in_avals(&self) -> Vec<AbstractValueRef> {
        self.invars()
            .read()
            .expect("Jaxpr invars lock poisoned")
            .iter()
            .map(Var::aval)
            .collect()
    }

    pub fn out_avals(&self) -> Vec<AbstractValueRef> {
        self.outvars()
            .read()
            .expect("Jaxpr outvars lock poisoned")
            .iter()
            .map(|atom| match atom {
                Atom::Var(value) => value.aval(),
                Atom::Literal(value) => value.aval(),
            })
            .collect()
    }

    pub fn with_consts(&self, consts: Vec<CoreIrValue>) -> Result<Self, JaxprError> {
        if consts.len()
            > self
                .inner
                .all_invars
                .read()
                .expect("Jaxpr all_invars lock poisoned")
                .len()
        {
            return Err(JaxprError::Assertion {
                message: "consts cannot exceed all_invars".to_owned(),
            });
        }
        let delta = self.num_consts() as isize - consts.len() as isize;
        let debug_info = if delta == 0 {
            self.inner.debug_info.clone()
        } else {
            Arc::new(shift_jaxpr_arg_names(&self.inner.debug_info, delta))
        };
        Ok(Self {
            inner: Arc::new(JaxprInner {
                all_invars: self.inner.all_invars.clone(),
                outvars: self.inner.outvars.clone(),
                eqns: self.inner.eqns.clone(),
                effects: self.inner.effects.clone(),
                debug_info,
                is_high: self.inner.is_high,
                consts: Arc::new(RwLock::new(consts)),
            }),
        })
    }

    pub fn map_jaxpr<F>(&self, f: F) -> Result<Self, JaxprError>
    where
        F: FnOnce(&Self) -> Result<Self, JaxprError>,
    {
        let mapped = f(self)?;
        let consts = self
            .consts()
            .read()
            .expect("Jaxpr consts lock poisoned")
            .clone();
        Self::from_legacy(&mapped, consts)
    }

    pub fn replace(
        &self,
        runtime: &dyn JaxprConstructionRuntime,
        replacement: JaxprReplacement,
    ) -> Result<Self, JaxprError> {
        let old_invars = self
            .invars()
            .read()
            .expect("Jaxpr invars lock poisoned")
            .clone();
        let old_outvars = self
            .outvars()
            .read()
            .expect("Jaxpr outvars lock poisoned")
            .clone();
        let invars = replacement
            .invars
            .clone()
            .unwrap_or_else(|| Some(old_invars.clone()));
        let outvars = replacement
            .outvars
            .clone()
            .unwrap_or_else(|| Some(old_outvars.clone()));
        let Some(invars) = invars else {
            return Err(JaxprError::Assertion {
                message: "invars cannot be None".to_owned(),
            });
        };
        let Some(outvars) = outvars else {
            return Err(JaxprError::Assertion {
                message: "outvars cannot be None".to_owned(),
            });
        };
        let debug_info = match replacement.debug_info.clone() {
            Some(explicit) => explicit,
            None => {
                let base = (*self.inner.debug_info).clone();
                if invars != old_invars || outvars != old_outvars {
                    base.with_unknown_names()
                } else {
                    base
                }
            }
        };
        let constvars = replacement.constvars.clone().unwrap_or_else(|| {
            Some(
                self.constvars()
                    .read()
                    .expect("Jaxpr constvars lock poisoned")
                    .clone(),
            )
        });
        let Some(constvars) = constvars else {
            return Err(JaxprError::Assertion {
                message: "constvars cannot be None".to_owned(),
            });
        };
        let consts = replacement.consts.clone().unwrap_or_else(|| {
            if replacement.constvars.is_some() {
                Some(Vec::new())
            } else {
                Some(
                    self.consts()
                        .read()
                        .expect("Jaxpr consts lock poisoned")
                        .clone(),
                )
            }
        });
        // In the normal constructor, an explicit `consts=None` is the source
        // spelling for an empty list.  Only the legacy `jaxpr=` branch treats
        // None as "use the current constants".
        let consts = consts.unwrap_or_default();
        let share_debug_info =
            replacement.debug_info.is_none() && invars == old_invars && outvars == old_outvars;
        let share_effects = replacement.effects.is_none();
        let eqns = replacement.eqns.clone().unwrap_or_else(|| {
            Some(
                self.eqns()
                    .read()
                    .expect("Jaxpr eqns lock poisoned")
                    .clone(),
            )
        });
        let Some(eqns) = eqns else {
            return Err(JaxprError::Assertion {
                message: "eqns cannot be None".to_owned(),
            });
        };
        let mut result = Self::new_normal(
            runtime,
            constvars,
            invars,
            replacement
                .outvars
                .clone()
                .unwrap_or_else(|| {
                    Some(
                        self.outvars()
                            .read()
                            .expect("Jaxpr outvars lock poisoned")
                            .clone(),
                    )
                })
                .expect("outvars validated above"),
            eqns,
            replacement
                .effects
                .unwrap_or_else(|| (*self.inner.effects).clone()),
            Some(debug_info),
            replacement.is_high.unwrap_or(self.is_high()),
            Some(consts),
        )?;
        if share_debug_info || share_effects {
            let inner = Arc::get_mut(&mut result.inner).expect("new Jaxpr must be unique");
            if share_debug_info {
                inner.debug_info = self.inner.debug_info.clone();
            }
            if share_effects {
                inner.effects = self.inner.effects.clone();
            }
        }
        Ok(result)
    }

    /// Dynamic keyword-shaped replacement used to preserve source unknown-key
    /// behavior. Normal replacements construct before reporting unknown keys;
    /// the legacy `jaxpr=` branch reports them before construction.
    pub fn replace_named<I>(
        &self,
        runtime: &dyn JaxprConstructionRuntime,
        fields: I,
    ) -> Result<Self, JaxprError>
    where
        I: IntoIterator<Item = (String, JaxprField)>,
    {
        // Python's kwargs is a mapping: normalize repeated entries with
        // dict's last-value/first-position behavior before either branch
        // observes them.
        let mut normalized_fields = Vec::new();
        for (name, field) in fields {
            if let Some((_, existing)) = normalized_fields
                .iter_mut()
                .find(|(existing_name, _)| *existing_name == name)
            {
                *existing = field;
            } else {
                normalized_fields.push((name, field));
            }
        }
        let fields = normalized_fields;
        let legacy = fields.iter().any(|(name, _)| name == "jaxpr");
        if legacy {
            let mut unknown = Vec::new();
            for (name, value) in &fields {
                if name != "jaxpr" && name != "consts" {
                    unknown.push((
                        name.clone(),
                        value.try_source_repr().map_err(JaxprError::Source)?,
                    ));
                }
            }
            if !unknown.is_empty() {
                return Err(unknown_jaxpr_fields(unknown));
            }
            let base = match fields.iter().find(|(name, _)| name == "jaxpr") {
                Some((_, JaxprField::Jaxpr(Some(value)))) => value,
                Some((_, JaxprField::Jaxpr(None))) => self,
                Some(_) => {
                    return Err(JaxprError::Source(SourceError::new(
                        SourceErrorClass::TypeError,
                        "jaxpr must be a Jaxpr or None",
                    )));
                }
                None => self,
            };
            let consts = match fields.iter().find(|(name, _)| name == "consts") {
                Some((_, JaxprField::Consts(Some(value)))) => value.clone(),
                Some((_, JaxprField::Consts(None))) | None => self
                    .consts()
                    .read()
                    .expect("Jaxpr consts lock poisoned")
                    .clone(),
                Some(_) => {
                    return Err(JaxprError::Source(SourceError::new(
                        SourceErrorClass::TypeError,
                        "consts must be a list or None",
                    )));
                }
            };
            return Self::from_legacy(base, consts);
        }

        let mut replacement = JaxprReplacement::default();
        let mut unknown = Vec::new();
        let mut malformed = None;
        for (name, field) in fields {
            match (name.as_str(), field) {
                ("constvars", JaxprField::Constvars(value)) => replacement.constvars = Some(value),
                ("invars", JaxprField::Invars(value)) => replacement.invars = Some(value),
                ("outvars", JaxprField::Outvars(value)) => replacement.outvars = Some(value),
                ("eqns", JaxprField::Eqns(value)) => replacement.eqns = Some(value),
                ("effects", JaxprField::Effects(value)) => replacement.effects = Some(value),
                ("debug_info", JaxprField::DebugInfo(value)) => {
                    replacement.debug_info = Some(value)
                }
                ("is_high", JaxprField::IsHigh(value)) => replacement.is_high = Some(value),
                ("consts", JaxprField::Consts(value)) => replacement.consts = Some(value),
                ("constvars", field)
                | ("invars", field)
                | ("outvars", field)
                | ("eqns", field)
                | ("effects", field)
                | ("debug_info", field)
                | ("is_high", field)
                | ("consts", field) => {
                    malformed.get_or_insert_with(|| {
                        JaxprError::Source(SourceError::new(
                            SourceErrorClass::TypeError,
                            "invalid value for Jaxpr keyword argument".to_owned(),
                        ))
                    });
                    let _ = field;
                }
                (name, field) => unknown.push((name.to_owned(), field)),
            }
        }
        let result = self.replace(runtime, replacement)?;
        if let Some(error) = malformed {
            return Err(error);
        }
        if unknown.is_empty() {
            Ok(result)
        } else {
            let rendered = unknown
                .into_iter()
                .map(|(name, field)| {
                    field
                        .try_source_repr()
                        .map(|value| (name, value))
                        .map_err(JaxprError::Source)
                })
                .collect::<Result<Vec<_>, _>>()?;
            Err(unknown_jaxpr_fields(rendered))
        }
    }
}

fn unknown_jaxpr_fields(fields: Vec<(String, String)>) -> JaxprError {
    let kwargs = fields
        .iter()
        .map(|(name, value)| format!("{}: {value}", python_repr(name)))
        .collect::<Vec<_>>()
        .join(", ");
    JaxprError::ValueError {
        message: format!("Unknown keyword arguments: {{{kwargs}}}"),
    }
}

fn shift_jaxpr_arg_names(debug_info: &DebugInfo, delta: isize) -> DebugInfo {
    let Some(names) = debug_info.arg_names() else {
        return debug_info.clone();
    };
    if delta == 0 {
        return debug_info.clone();
    }
    let names = if delta > 0 {
        let mut shifted = vec![String::new(); delta as usize];
        shifted.extend(names.iter().cloned());
        shifted
    } else {
        let start = delta.unsigned_abs().min(names.len());
        names[start..].to_vec()
    };
    debug_info.replace(DebugInfoReplacement {
        arg_names: Some(Some(names)),
        ..DebugInfoReplacement::default()
    })
}

/// Errors returned by the bounded core shape/memory slice.
pub enum CoreError {
    /// The public shape failure is a plain source `TypeError`. The caught
    /// protocol error is retained as Python-like handler context, not as an
    /// explicit `Error::source()` cause (`raise` had no `from` clause).
    InvalidShape {
        message: String,
        handler_context: Option<SourceError>,
    },
    /// A non-TypeError protocol failure propagates without being normalized.
    Source(SourceError),
    InvalidMemorySpace {
        message: String,
        cause: SourceError,
    },
}

impl CoreError {
    pub fn source_class(&self) -> Option<SourceErrorClass> {
        Some(match self {
            Self::InvalidShape { .. } => SourceErrorClass::TypeError,
            Self::Source(error) => error.class,
            Self::InvalidMemorySpace { cause, .. } => cause.class,
        })
    }

    pub fn cause_class(&self) -> Option<SourceErrorClass> {
        match self {
            Self::InvalidShape { .. } => None,
            Self::Source(error) => Some(error.class),
            Self::InvalidMemorySpace { cause, .. } => Some(cause.class),
        }
    }

    pub const fn is_type_error(&self) -> bool {
        match self {
            Self::InvalidShape { .. } => true,
            Self::Source(error) => error.class.is_type_error(),
            Self::InvalidMemorySpace { .. } => false,
        }
    }

    pub fn handler_context_class(&self) -> Option<SourceErrorClass> {
        match self {
            Self::InvalidShape {
                handler_context: Some(error),
                ..
            } => Some(error.class),
            _ => None,
        }
    }
}

impl From<SourceError> for CoreError {
    fn from(error: SourceError) -> Self {
        Self::Source(error)
    }
}

impl fmt::Debug for CoreError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidShape {
                message,
                handler_context,
            } => formatter
                .debug_struct("InvalidShape")
                .field("message", message)
                .field("handler_context", handler_context)
                .finish(),
            Self::Source(error) => formatter.debug_tuple("Source").field(error).finish(),
            Self::InvalidMemorySpace { message, cause } => formatter
                .debug_struct("InvalidMemorySpace")
                .field("message", message)
                .field("cause", cause)
                .finish(),
        }
    }
}

impl fmt::Display for CoreError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidShape { message, .. } | Self::InvalidMemorySpace { message, .. } => {
                formatter.write_str(message)
            }
            Self::Source(error) => error.fmt(formatter),
        }
    }
}

impl Error for CoreError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::InvalidShape { .. } => None,
            Self::Source(error) => Some(error),
            Self::InvalidMemorySpace { cause, .. } => Some(cause),
        }
    }
}

/// Result of the source `operator.index` protocol.
pub enum ShapeIndexError {
    TypeError(SourceError),
    NonTypeError(SourceError),
}

impl ShapeIndexError {
    pub fn type_error(message: impl Into<String>) -> Self {
        Self::TypeError(SourceError::new(SourceErrorClass::TypeError, message))
    }

    pub fn non_type_error(class: SourceErrorClass, message: impl Into<String>) -> Self {
        Self::NonTypeError(SourceError::new(class, message))
    }
}

/// Source dimension protocol. Implementors retain the original value when a
/// later `is_dim` probe accepts it; they must not project it through display.
pub trait ShapeDimensionInput {
    fn source_index(&self) -> Result<BigInt, ShapeIndexError>;

    /// Equivalent to probing `dimension_as_value`; probe failures propagate.
    fn symbolic_dimension(&self) -> Result<bool, SourceError>;

    /// `Some(false)` is the source non-concrete-tracer fast path. Probe errors
    /// propagate here, while later index errors are swallowed by
    /// `is_constant_dim`, matching the Python helper's boundaries.
    fn tracer_concrete_state(&self) -> Result<Option<bool>, SourceError>;

    /// Source type markers used by the invalid-shape JIT hint. A
    /// non-concrete state alone is insufficient: JAX also checks `Tracer`
    /// and `ShapedArray`.
    fn is_tracer(&self) -> bool {
        false
    }

    fn is_shaped_array(&self) -> bool {
        false
    }

    fn shaped_array_state(&self) -> Result<bool, SourceError> {
        Ok(self.is_shaped_array())
    }

    /// Return the original owner-backed dimension, not the result of a second
    /// index probe.
    fn as_shape_dim(&self) -> Result<ShapeDim, SourceError>;

    fn source_repr(&self) -> String;

    fn origin_msg(&self) -> Option<String> {
        None
    }

    /// Fallible form used by invalid-shape diagnostics. AttributeError is
    /// handled by the caller as an absent source hook.
    fn origin_msg_result(&self) -> Result<Option<String>, SourceError> {
        Ok(self.origin_msg())
    }

    /// Model the source `hasattr` lookup separately from invoking the hook.
    fn origin_msg_lookup(&self) -> Result<bool, SourceError> {
        Ok(false)
    }
}

fn source_error_from_owner(error: DimensionOwnerError) -> SourceError {
    let class = match error.class {
        DimensionOwnerErrorClass::TypeError => SourceErrorClass::TypeError,
        DimensionOwnerErrorClass::JaxTypeError => SourceErrorClass::JaxTypeError,
        DimensionOwnerErrorClass::ConcretizationTypeError => {
            SourceErrorClass::ConcretizationTypeError
        }
        DimensionOwnerErrorClass::TracerIntegerConversionError => {
            SourceErrorClass::TracerIntegerConversionError
        }
        DimensionOwnerErrorClass::AttributeError => SourceErrorClass::AttributeError,
        DimensionOwnerErrorClass::ProviderError => SourceErrorClass::ProviderError,
        DimensionOwnerErrorClass::AssertionError => SourceErrorClass::AssertionError,
    };
    SourceError::new(class, error.message)
}

impl ShapeDimensionInput for OwnedDimensionValue {
    fn source_index(&self) -> Result<BigInt, ShapeIndexError> {
        self.owner().source_index().map_err(|error| {
            let source_error = source_error_from_owner(error);
            if source_error.class.is_type_error() {
                ShapeIndexError::TypeError(source_error)
            } else {
                ShapeIndexError::NonTypeError(source_error)
            }
        })
    }

    fn symbolic_dimension(&self) -> Result<bool, SourceError> {
        self.owner()
            .symbolic_dimension()
            .map_err(source_error_from_owner)
    }

    fn tracer_concrete_state(&self) -> Result<Option<bool>, SourceError> {
        self.owner()
            .tracer_concrete_state()
            .map_err(source_error_from_owner)
    }

    fn is_tracer(&self) -> bool {
        self.owner().is_tracer()
    }

    fn is_shaped_array(&self) -> bool {
        self.owner().is_shaped_array()
    }

    fn as_shape_dim(&self) -> Result<ShapeDim, SourceError> {
        Ok(ShapeDim::Owned(self.clone()))
    }

    fn source_repr(&self) -> String {
        self.owner().source_repr()
    }

    fn origin_msg(&self) -> Option<String> {
        self.owner().origin_msg()
    }

    fn origin_msg_result(&self) -> Result<Option<String>, SourceError> {
        self.owner()
            .origin_msg_result()
            .map_err(source_error_from_owner)
    }

    fn origin_msg_lookup(&self) -> Result<bool, SourceError> {
        self.owner()
            .origin_msg_lookup()
            .map_err(source_error_from_owner)
    }

    fn shaped_array_state(&self) -> Result<bool, SourceError> {
        self.owner()
            .shaped_array_state()
            .map_err(source_error_from_owner)
    }
}

/// Source shape protocol. The callback is allowed to stop iteration at the
/// first error, and a second call is allowed for source diagnostics.
pub trait ShapeArgument {
    fn visit_dimensions(
        &self,
        visit: &mut dyn FnMut(
            &dyn ShapeDimensionInput,
        ) -> Result<ShapeVisitControl, ShapeInputError>,
    ) -> Result<(), ShapeInputError>;

    fn source_repr(&self) -> String;
}

/// Control returned by a shape visitor. `Stop` is successful short-circuiting
/// and cannot be confused with an input/provider error.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ShapeVisitControl {
    Continue,
    Stop,
}

pub enum ShapeInputError {
    TypeError(SourceError),
    NonTypeError(SourceError),
    Core(CoreError),
}

impl fmt::Debug for ShapeInputError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TypeError(error) => formatter.debug_tuple("TypeError").field(error).finish(),
            Self::NonTypeError(error) => {
                formatter.debug_tuple("NonTypeError").field(error).finish()
            }
            Self::Core(error) => formatter.debug_tuple("Core").field(error).finish(),
        }
    }
}

fn source_shape_repr<D: ShapeDimensionInput>(values: &[D]) -> String {
    let mut result = String::from("[");
    for (index, value) in values.iter().enumerate() {
        if index != 0 {
            result.push_str(", ");
        }
        result.push_str(&value.source_repr());
    }
    result.push(']');
    result
}

impl<D> ShapeArgument for [D]
where
    D: ShapeDimensionInput,
{
    fn visit_dimensions(
        &self,
        visit: &mut dyn FnMut(
            &dyn ShapeDimensionInput,
        ) -> Result<ShapeVisitControl, ShapeInputError>,
    ) -> Result<(), ShapeInputError> {
        for value in self {
            if visit(value)? == ShapeVisitControl::Stop {
                break;
            }
        }
        Ok(())
    }

    fn source_repr(&self) -> String {
        source_shape_repr(self)
    }
}

impl<D> ShapeArgument for Vec<D>
where
    D: ShapeDimensionInput,
{
    fn visit_dimensions(
        &self,
        visit: &mut dyn FnMut(
            &dyn ShapeDimensionInput,
        ) -> Result<ShapeVisitControl, ShapeInputError>,
    ) -> Result<(), ShapeInputError> {
        self.as_slice().visit_dimensions(visit)
    }

    fn source_repr(&self) -> String {
        source_shape_repr(self)
    }
}

impl<D, const N: usize> ShapeArgument for [D; N]
where
    D: ShapeDimensionInput,
{
    fn visit_dimensions(
        &self,
        visit: &mut dyn FnMut(
            &dyn ShapeDimensionInput,
        ) -> Result<ShapeVisitControl, ShapeInputError>,
    ) -> Result<(), ShapeInputError> {
        self.as_slice().visit_dimensions(visit)
    }

    fn source_repr(&self) -> String {
        source_shape_repr(self)
    }
}

macro_rules! impl_integer_dimension {
    ($($ty:ty),* $(,)?) => {
        $(
            impl ShapeDimensionInput for $ty {
                fn source_index(&self) -> Result<BigInt, ShapeIndexError> {
                    Ok(BigInt::from(*self))
                }

                fn symbolic_dimension(&self) -> Result<bool, SourceError> {
                    Ok(false)
                }

                fn tracer_concrete_state(&self) -> Result<Option<bool>, SourceError> {
                    Ok(None)
                }

                fn as_shape_dim(&self) -> Result<ShapeDim, SourceError> {
                    Ok(ShapeDim::Integer(BigInt::from(*self)))
                }

                fn source_repr(&self) -> String {
                    self.to_string()
                }
            }

            impl ShapeArgument for $ty {
                fn visit_dimensions(
                    &self,
                    visit: &mut dyn FnMut(&dyn ShapeDimensionInput) -> Result<ShapeVisitControl, ShapeInputError>,
                ) -> Result<(), ShapeInputError> {
                    visit(self).map(|_| ())
                }

                fn source_repr(&self) -> String {
                    self.to_string()
                }
            }
        )*
    };
}

impl_integer_dimension!(
    i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
);

impl ShapeDimensionInput for bool {
    fn source_index(&self) -> Result<BigInt, ShapeIndexError> {
        Ok(BigInt::from(u8::from(*self)))
    }

    fn symbolic_dimension(&self) -> Result<bool, SourceError> {
        Ok(false)
    }

    fn tracer_concrete_state(&self) -> Result<Option<bool>, SourceError> {
        Ok(None)
    }

    fn as_shape_dim(&self) -> Result<ShapeDim, SourceError> {
        Ok(ShapeDim::Integer(BigInt::from(u8::from(*self))))
    }

    fn source_repr(&self) -> String {
        if *self { "True" } else { "False" }.to_owned()
    }
}

impl ShapeArgument for bool {
    fn visit_dimensions(
        &self,
        visit: &mut dyn FnMut(
            &dyn ShapeDimensionInput,
        ) -> Result<ShapeVisitControl, ShapeInputError>,
    ) -> Result<(), ShapeInputError> {
        visit(self).map(|_| ())
    }

    fn source_repr(&self) -> String {
        if *self { "True" } else { "False" }.to_owned()
    }
}

impl ShapeDimensionInput for BigInt {
    fn source_index(&self) -> Result<BigInt, ShapeIndexError> {
        Ok(self.clone())
    }

    fn symbolic_dimension(&self) -> Result<bool, SourceError> {
        Ok(false)
    }

    fn tracer_concrete_state(&self) -> Result<Option<bool>, SourceError> {
        Ok(None)
    }

    fn as_shape_dim(&self) -> Result<ShapeDim, SourceError> {
        Ok(ShapeDim::Integer(self.clone()))
    }

    fn source_repr(&self) -> String {
        self.to_string()
    }
}

impl ShapeArgument for BigInt {
    fn visit_dimensions(
        &self,
        visit: &mut dyn FnMut(
            &dyn ShapeDimensionInput,
        ) -> Result<ShapeVisitControl, ShapeInputError>,
    ) -> Result<(), ShapeInputError> {
        visit(self).map(|_| ())
    }

    fn source_repr(&self) -> String {
        self.to_string()
    }
}

macro_rules! impl_non_integer_dimension {
    ($($ty:ty),* $(,)?) => {
        $(
            impl ShapeDimensionInput for $ty {
                fn source_index(&self) -> Result<BigInt, ShapeIndexError> {
                    Err(ShapeIndexError::type_error(
                        "'float' object cannot be interpreted as an integer",
                    ))
                }

                fn symbolic_dimension(&self) -> Result<bool, SourceError> {
                    Ok(false)
                }

                fn tracer_concrete_state(&self) -> Result<Option<bool>, SourceError> {
                    Ok(None)
                }

                fn as_shape_dim(&self) -> Result<ShapeDim, SourceError> {
                    Err(SourceError::new(
                        SourceErrorClass::ProviderError,
                        "non-integer dimension has no canonical shape value",
                    ))
                }

                fn source_repr(&self) -> String {
                    python_float_repr(
                        format!("{self:?}"),
                        self.is_nan(),
                        self.is_infinite(),
                        self.is_sign_negative(),
                        *self == 0.0,
                    )
                }
            }
        )*
    };
}

impl_non_integer_dimension!(f32, f64);

fn python_float_repr(
    rendered: String,
    is_nan: bool,
    is_infinite: bool,
    is_negative: bool,
    is_zero: bool,
) -> String {
    if is_nan {
        return "nan".to_owned();
    }
    if is_infinite {
        return if is_negative {
            "-inf".to_owned()
        } else {
            "inf".to_owned()
        };
    }
    if is_zero && is_negative {
        return "-0.0".to_owned();
    }
    let Some(marker) = rendered.find(['e', 'E']) else {
        return if rendered.contains('.') {
            rendered
        } else {
            format!("{rendered}.0")
        };
    };
    let (mantissa, exponent) = rendered.split_at(marker);
    let exponent = exponent[1..].parse::<i32>().unwrap_or(0);
    if !(..=-5).contains(&exponent) && exponent < 16 {
        return expand_float_mantissa(mantissa, exponent);
    }
    let exponent_sign = if exponent < 0 { '-' } else { '+' };
    let exponent_abs = exponent.unsigned_abs();
    format!("{mantissa}e{exponent_sign}{exponent_abs:02}",)
}

fn expand_float_mantissa(mantissa: &str, exponent: i32) -> String {
    let negative = mantissa.starts_with('-');
    let unsigned = mantissa.strip_prefix(['-', '+']).unwrap_or(mantissa);
    let decimal = unsigned.find('.');
    let digits = unsigned.replace('.', "");
    let decimal_position = decimal.unwrap_or(unsigned.len()) as i32 + exponent;
    let mut result = if decimal_position <= 0 {
        format!("0.{}{}", "0".repeat((-decimal_position) as usize), digits)
    } else if decimal_position as usize >= digits.len() {
        format!(
            "{}{}",
            digits,
            "0".repeat(decimal_position as usize - digits.len())
        )
    } else {
        let position = decimal_position as usize;
        format!("{}.{}", &digits[..position], &digits[position..])
    };
    if !result.contains('.') {
        result.push_str(".0");
    }
    if negative {
        result.insert(0, '-');
    }
    result
}

impl ShapeDimensionInput for String {
    fn source_index(&self) -> Result<BigInt, ShapeIndexError> {
        Err(ShapeIndexError::type_error(
            "'str' object cannot be interpreted as an integer",
        ))
    }

    fn symbolic_dimension(&self) -> Result<bool, SourceError> {
        Ok(false)
    }

    fn tracer_concrete_state(&self) -> Result<Option<bool>, SourceError> {
        Ok(None)
    }

    fn as_shape_dim(&self) -> Result<ShapeDim, SourceError> {
        Err(SourceError::new(
            SourceErrorClass::ProviderError,
            "string is metadata, not a symbolic dimension owner",
        ))
    }

    fn source_repr(&self) -> String {
        python_repr(self)
    }
}

impl ShapeDimensionInput for &str {
    fn source_index(&self) -> Result<BigInt, ShapeIndexError> {
        Err(ShapeIndexError::type_error(
            "'str' object cannot be interpreted as an integer",
        ))
    }

    fn symbolic_dimension(&self) -> Result<bool, SourceError> {
        Ok(false)
    }

    fn tracer_concrete_state(&self) -> Result<Option<bool>, SourceError> {
        Ok(None)
    }

    fn as_shape_dim(&self) -> Result<ShapeDim, SourceError> {
        Err(SourceError::new(
            SourceErrorClass::ProviderError,
            "string is metadata, not a symbolic dimension owner",
        ))
    }

    fn source_repr(&self) -> String {
        python_repr(self)
    }
}

impl ShapeDimensionInput for ShapeDim {
    fn source_index(&self) -> Result<BigInt, ShapeIndexError> {
        match self {
            Self::Integer(value) => Ok(value.clone()),
            Self::Symbolic(_) => Err(ShapeIndexError::type_error(
                "symbolic dimension is not concretely indexable",
            )),
            Self::Owned(value) => value.source_index(),
        }
    }

    fn symbolic_dimension(&self) -> Result<bool, SourceError> {
        match self {
            Self::Symbolic(_) => Ok(true),
            Self::Owned(value) => value.symbolic_dimension(),
            Self::Integer(_) => Ok(false),
        }
    }

    fn tracer_concrete_state(&self) -> Result<Option<bool>, SourceError> {
        match self {
            Self::Owned(value) => value.tracer_concrete_state(),
            _ => Ok(None),
        }
    }

    fn as_shape_dim(&self) -> Result<ShapeDim, SourceError> {
        Ok(self.clone())
    }

    fn source_repr(&self) -> String {
        format!("{self:?}")
    }
}

fn canonicalize_dimension_inner(
    dimension: &dyn ShapeDimensionInput,
) -> Result<ShapeDim, DimensionFailure> {
    match dimension.source_index() {
        Ok(value) => Ok(ShapeDim::Integer(value)),
        Err(ShapeIndexError::NonTypeError(error)) => Err(DimensionFailure::Source(error)),
        Err(ShapeIndexError::TypeError(error)) => match is_dim(dimension) {
            Ok(true) => dimension.as_shape_dim().map_err(|error| {
                if error.class.is_type_error() {
                    DimensionFailure::Type(error)
                } else {
                    DimensionFailure::Source(error)
                }
            }),
            Ok(false) => Err(DimensionFailure::Type(error)),
            Err(CoreError::Source(source)) if source.class.is_type_error() => {
                Err(DimensionFailure::Type(source))
            }
            Err(core) => Err(DimensionFailure::Core(core)),
        },
    }
}

enum DimensionFailure {
    Type(SourceError),
    Source(SourceError),
    Core(CoreError),
}

fn source_error_from_core(error: CoreError) -> SourceError {
    match error {
        CoreError::Source(source) => source,
        other => SourceError::new(SourceErrorClass::TypeError, other.to_string()),
    }
}

/// Source `is_symbolic_dim`: probe `dimension_as_value` and preserve failures.
pub fn is_symbolic_dim<D: ShapeDimensionInput + ?Sized>(value: &D) -> Result<bool, CoreError> {
    match value.symbolic_dimension() {
        Ok(result) => Ok(result),
        Err(error) if error.class == SourceErrorClass::AttributeError => Ok(false),
        Err(error) => Err(CoreError::from(error)),
    }
}

/// Source `is_constant_dim`: non-concrete tracers are false; all later probe
/// failures are swallowed by the predicate.
pub fn is_constant_dim<D: ShapeDimensionInput + ?Sized>(value: &D) -> Result<bool, CoreError> {
    if value.is_tracer()
        && let Some(false) = value.tracer_concrete_state().map_err(CoreError::from)?
    {
        return Ok(false);
    }
    Ok(value.source_index().is_ok())
}

/// Source `is_dim`: symbolic probe first, then constant probe.
pub fn is_dim<D: ShapeDimensionInput + ?Sized>(value: &D) -> Result<bool, CoreError> {
    if is_symbolic_dim(value)? {
        return Ok(true);
    }
    is_constant_dim(value)
}

fn invalid_shape<T, S: ShapeArgument + ?Sized>(
    shape: &S,
    context: &str,
    cause: SourceError,
) -> Result<T, CoreError> {
    let mut message = format!(
        "Shapes must be 1D sequences of concrete values of integer type, got {}.",
        shape.source_repr()
    );
    if !context.is_empty() {
        message.push_str(&format!(" {context}."));
    }

    let mut nonconcrete_tracer = false;
    let first_pass = shape.visit_dimensions(&mut |dimension| {
        if dimension.is_tracer()
            && dimension
                .shaped_array_state()
                .map_err(|error| ShapeInputError::Core(CoreError::from(error)))?
            && matches!(
                dimension
                    .tracer_concrete_state()
                    .map_err(|error| ShapeInputError::Core(CoreError::from(error)))?,
                Some(false)
            )
        {
            nonconcrete_tracer = true;
            return Ok(ShapeVisitControl::Stop);
        }
        Ok(ShapeVisitControl::Continue)
    });
    match first_pass {
        Ok(()) => {}
        Err(ShapeInputError::Core(error)) => return Err(error),
        Err(ShapeInputError::TypeError(error) | ShapeInputError::NonTypeError(error)) => {
            return Err(CoreError::Source(error));
        }
    }
    if nonconcrete_tracer {
        message.push_str(
            "\nIf using `jit`, try using `static_argnums` or applying `jit` to smaller subfunctions.",
        );
        let origin_result = shape.visit_dimensions(&mut |dimension| {
            if !dimension.is_tracer() {
                return Ok(ShapeVisitControl::Continue);
            }
            match dimension.origin_msg_lookup() {
                Ok(false)
                | Err(SourceError {
                    class: SourceErrorClass::AttributeError,
                    ..
                }) => {}
                Ok(true) => match dimension.origin_msg_result() {
                    Ok(Some(origin)) => message.push_str(&origin),
                    Ok(None) => {}
                    Err(error) => {
                        return Err(ShapeInputError::Core(CoreError::Source(error)));
                    }
                },
                Err(error) => return Err(ShapeInputError::Core(CoreError::Source(error))),
            }
            Ok(ShapeVisitControl::Continue)
        });
        match origin_result {
            Ok(()) => {}
            Err(ShapeInputError::Core(error)) => return Err(error),
            Err(ShapeInputError::TypeError(error) | ShapeInputError::NonTypeError(error)) => {
                return Err(CoreError::Source(error));
            }
        }
    }

    Err(CoreError::InvalidShape {
        message,
        handler_context: Some(cause),
    })
}

/// Canonicalize a user-provided shape while preserving source iteration and
/// error boundaries.
pub fn canonicalize_shape<S: ShapeArgument + ?Sized>(
    shape: &S,
    context: &str,
) -> Result<Vec<ShapeDim>, CoreError> {
    let mut output = Vec::new();
    let result = shape.visit_dimensions(&mut |dimension| match canonicalize_dimension_inner(
        dimension,
    ) {
        Ok(value) => {
            output.push(value);
            Ok(ShapeVisitControl::Continue)
        }
        Err(DimensionFailure::Type(error)) => Err(ShapeInputError::TypeError(error)),
        Err(DimensionFailure::Source(error)) if error.class.is_type_error() => {
            Err(ShapeInputError::TypeError(error))
        }
        Err(DimensionFailure::Source(error)) => Err(ShapeInputError::NonTypeError(error)),
        Err(DimensionFailure::Core(error)) if error.is_type_error() => {
            Err(ShapeInputError::TypeError(source_error_from_core(error)))
        }
        Err(DimensionFailure::Core(error)) => Err(ShapeInputError::Core(error)),
    });
    match result {
        Ok(()) => Ok(output),
        Err(ShapeInputError::TypeError(error)) => invalid_shape(shape, context, error),
        Err(ShapeInputError::NonTypeError(error)) if error.class.is_type_error() => {
            invalid_shape(shape, context, error)
        }
        Err(ShapeInputError::NonTypeError(error)) => Err(CoreError::Source(error)),
        Err(ShapeInputError::Core(error)) if error.is_type_error() => {
            invalid_shape(shape, context, source_error_from_core(error))
        }
        Err(ShapeInputError::Core(error)) => Err(error),
    }
}

/// Canonicalize one dimension using the same source helper as shape values.
pub fn canonicalize_dim<D: ShapeDimensionInput>(
    dimension: &D,
    context: &str,
) -> Result<ShapeDim, CoreError> {
    let shape = OneDimension { dimension };
    match canonicalize_dimension_inner(dimension) {
        Ok(value) => Ok(value),
        Err(DimensionFailure::Type(error)) => invalid_shape(&shape, context, error),
        Err(DimensionFailure::Source(error)) if error.class.is_type_error() => {
            invalid_shape(&shape, context, error)
        }
        Err(DimensionFailure::Source(error)) => Err(CoreError::Source(error)),
        Err(DimensionFailure::Core(error)) if error.is_type_error() => {
            invalid_shape(&shape, context, source_error_from_core(error))
        }
        Err(DimensionFailure::Core(error)) => Err(error),
    }
}

struct OneDimension<'a> {
    dimension: &'a dyn ShapeDimensionInput,
}

impl ShapeArgument for OneDimension<'_> {
    fn visit_dimensions(
        &self,
        visit: &mut dyn FnMut(
            &dyn ShapeDimensionInput,
        ) -> Result<ShapeVisitControl, ShapeInputError>,
    ) -> Result<(), ShapeInputError> {
        visit(self.dimension).map(|_| ())
    }

    fn source_repr(&self) -> String {
        format!("({},)", self.dimension.source_repr())
    }
}

/// The source `MemorySpace` enum. Standard variants are singleton identities;
/// their hash is discriminant identity, not a name-string projection.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum MemorySpace {
    Device,
    Host,
    Any,
}

impl std::fmt::Display for MemorySpace {
    /// Source `MemorySpace.__repr__` (f-strings use it through `str`).
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Device => "MemorySpace.Device",
            Self::Host => "MemorySpace.Host",
            Self::Any => "MemorySpace.Any",
        })
    }
}

/// Provider-owned memory-kind values may be non-string, as in the source's
/// dynamically typed custom `memory_kind` attribute.
pub trait MemoryKindValue: Clone {
    fn device() -> Self;
    fn host() -> Self;
}

impl MemoryKindValue for String {
    fn device() -> Self {
        "device".to_owned()
    }

    fn host() -> Self {
        "pinned_host".to_owned()
    }
}

/// Source custom-memory-space protocol. `has_memory_kind` and
/// `memory_kind` are separate to preserve Python's `hasattr` then `getattr`
/// access boundary.
pub trait MemorySpaceValue {
    type Kind: MemoryKindValue;

    fn standard_space(&self) -> Option<MemorySpace>;
    fn has_memory_kind(&self) -> Result<bool, SourceError>;
    fn memory_kind(&self) -> Result<Self::Kind, SourceError>;
    fn source_repr(&self) -> String;
}

impl MemorySpaceValue for MemorySpace {
    type Kind = String;

    fn standard_space(&self) -> Option<MemorySpace> {
        Some(*self)
    }

    fn has_memory_kind(&self) -> Result<bool, SourceError> {
        Ok(false)
    }

    fn memory_kind(&self) -> Result<Self::Kind, SourceError> {
        Err(SourceError::new(
            SourceErrorClass::AttributeError,
            "standard memory space has no custom memory_kind",
        ))
    }

    fn source_repr(&self) -> String {
        format!("MemorySpace.{self:?}")
    }
}

/// Convert an XLA memory-kind string using the exact source default.
pub fn mem_kind_to_space(mem_kind: Option<&str>) -> MemorySpace {
    if mem_kind == Some("pinned_host") {
        MemorySpace::Host
    } else {
        MemorySpace::Device
    }
}

/// Convert a standard or custom memory space to its provider-owned kind.
pub fn mem_space_to_kind<S: MemorySpaceValue>(memory_space: &S) -> Result<S::Kind, CoreError> {
    match memory_space.standard_space() {
        Some(MemorySpace::Device) => Ok(S::Kind::device()),
        Some(MemorySpace::Host) => Ok(S::Kind::host()),
        Some(MemorySpace::Any) => Err(invalid_memory_space(memory_space)),
        None => match memory_space.has_memory_kind() {
            Ok(true) => memory_space.memory_kind().map_err(CoreError::from),
            Ok(false)
            | Err(SourceError {
                class: SourceErrorClass::AttributeError,
                ..
            }) => Err(invalid_memory_space(memory_space)),
            Err(error) => Err(CoreError::Source(error)),
        },
    }
}

fn invalid_memory_space<S: MemorySpaceValue>(memory_space: &S) -> CoreError {
    let message = format!("unreachable: {}", memory_space.source_repr());
    CoreError::InvalidMemorySpace {
        message: message.clone(),
        cause: SourceError::new(SourceErrorClass::AssertionError, message),
    }
}

// ---------------------------------------------------------------------------
// Jaxpr pretty printing (`pp_*`)
// ---------------------------------------------------------------------------

/// Source `_encode_digits_alphabetic`: `0 -> a`, `25 -> z`, `26 -> ba`, `-1 -> *`.
pub fn encode_digits_alphabetic(n: i64) -> String {
    if n == -1 {
        return "*".to_owned();
    }
    let mut n = n;
    let mut out = String::new();
    while out.is_empty() || n != 0 {
        let digit = n.rem_euclid(26);
        n = n.div_euclid(26);
        out.insert(0, char::from(b'a' + digit as u8));
    }
    out
}

/// Source `JaxprPpSettings`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct JaxprPpSettings {
    pub print_shapes: bool,
    pub source_info: bool,
    pub name_stack: bool,
    pub custom_pp_eqn_rules: bool,
    pub print_effects: bool,
}

impl Default for JaxprPpSettings {
    fn default() -> Self {
        Self {
            print_shapes: true,
            source_info: false,
            name_stack: false,
            custom_pp_eqn_rules: true,
            print_effects: false,
        }
    }
}

impl JaxprPpSettings {
    pub fn with_source_info(mut self, value: bool) -> Self {
        self.source_info = value;
        self
    }

    pub fn with_print_shapes(mut self, value: bool) -> Self {
        self.print_shapes = value;
        self
    }

    pub fn with_name_stack(mut self, value: bool) -> Self {
        self.name_stack = value;
        self
    }

    pub fn with_custom_pp_eqn_rules(mut self, value: bool) -> Self {
        self.custom_pp_eqn_rules = value;
        self
    }

    pub fn with_print_effects(mut self, value: bool) -> Self {
        self.print_effects = value;
        self
    }
}

/// Source `JaxprPpContext`: globally unique variable names within nested Jaxprs.
#[derive(Default)]
pub struct JaxprPpContext {
    var_names: RefCell<HashMap<usize, String>>,
    next_fresh: Cell<i64>,
    shared_jaxpr_names: RefCell<HashSet<String>>,
    shared_jaxprs: RefCell<HashMap<usize, String>>,
}

impl JaxprPpContext {
    /// Source `__init__`; `var_names` pre-populates renamed variables
    /// (for example the `_` names from [`dropvars`]).
    pub fn new(var_names: Option<HashMap<usize, String>>) -> Self {
        Self {
            var_names: RefCell::new(var_names.unwrap_or_default()),
            next_fresh: Cell::new(0),
            shared_jaxpr_names: RefCell::new(HashSet::new()),
            shared_jaxprs: RefCell::new(HashMap::new()),
        }
    }

    fn fresh_name(&self) -> String {
        loop {
            let index = self.next_fresh.get();
            self.next_fresh.set(index + 1);
            let name = encode_digits_alphabetic(index);
            if !self.shared_jaxpr_names.borrow().contains(&name) {
                return name;
            }
        }
    }

    /// Source `suggest_same_var_names`: alias fresh variables to printed names.
    pub fn suggest_same_var_names(
        &self,
        for_vars: &[Atom],
        like_vars: &[Atom],
    ) -> Result<(), SourceError> {
        if for_vars.len() != like_vars.len() {
            // The mismatch can happen when printing an invalid Jaxpr.
            return Ok(());
        }
        let mut used_like_vars: HashSet<usize> = HashSet::new();
        for (for_var, like_var) in for_vars.iter().zip(like_vars.iter()) {
            let (Atom::Var(for_var), Atom::Var(like_var)) = (for_var, like_var) else {
                continue;
            };
            if used_like_vars.contains(&like_var.allocation_id())
                || self
                    .var_names
                    .borrow()
                    .contains_key(&for_var.allocation_id())
            {
                continue;
            }
            used_like_vars.insert(like_var.allocation_id());
            let name = like_var.pretty_print(self, true)?;
            self.var_names
                .borrow_mut()
                .insert(for_var.allocation_id(), name);
        }
        Ok(())
    }

    /// Record a shared (hoisted) jaxpr name.
    pub fn add_shared_jaxpr(&self, jaxpr: &Jaxpr, name: &str) {
        self.shared_jaxpr_names.borrow_mut().insert(name.to_owned());
        self.shared_jaxprs
            .borrow_mut()
            .insert(jaxpr.allocation_id(), name.to_owned());
    }

    /// Source `shared_jaxprs.get(jaxpr)`.
    pub fn shared_jaxpr_name(&self, jaxpr: &Jaxpr) -> Option<String> {
        self.shared_jaxprs
            .borrow()
            .get(&jaxpr.allocation_id())
            .cloned()
    }

    pub fn has_shared_jaxpr_names(&self) -> bool {
        !self.shared_jaxpr_names.borrow().is_empty()
    }
}

impl VarNameContext for JaxprPpContext {
    fn var_name(&self, var: &Var) -> Result<String, SourceError> {
        let id = var.allocation_id();
        if let Some(name) = self.var_names.borrow().get(&id) {
            return Ok(name.clone());
        }
        let name = self.fresh_name();
        self.var_names.borrow_mut().insert(id, name.clone());
        Ok(name)
    }
}

/// Source `_dropvars`: map never-used variables to `_`.
pub fn dropvars(jaxpr: &Jaxpr) -> HashMap<usize, String> {
    let mut varnames: HashMap<usize, String> = HashMap::new();
    let mut used: HashSet<usize> = jaxpr
        .outvars()
        .read()
        .expect("Jaxpr outvars lock poisoned")
        .iter()
        .filter_map(|atom| match atom {
            Atom::Var(v) => Some(v.allocation_id()),
            Atom::Literal(_) => None,
        })
        .collect();
    let eqns = jaxpr
        .eqns()
        .read()
        .expect("Jaxpr eqns lock poisoned")
        .clone();
    for eqn in eqns.iter().rev() {
        for v in eqn
            .outvars()
            .read()
            .expect("eqn outvars lock poisoned")
            .iter()
        {
            if !used.contains(&v.allocation_id()) {
                varnames.insert(v.allocation_id(), "_".to_owned());
            }
        }
        for atom in eqn
            .invars()
            .read()
            .expect("eqn invars lock poisoned")
            .iter()
        {
            if let Atom::Var(v) = atom {
                used.insert(v.allocation_id());
            }
        }
    }
    varnames
}

/// Source `pp_aval`.
pub fn pp_aval(a: &AbstractValueRef) -> Result<String, SourceError> {
    a.str_short(true, false)
}

/// Source `pp_var`.
pub fn pp_var(
    v: &Atom,
    context: &JaxprPpContext,
    print_literal_dtype: bool,
    is_binder: bool,
) -> Result<Doc, SourceError> {
    let name = match v {
        Atom::Var(var) => var.pretty_print(context, print_literal_dtype)?,
        Atom::Literal(literal) => literal.pretty_print(context, print_literal_dtype)?,
    };
    match v {
        Atom::Var(var) if !var.is_drop_var() => Ok(if is_binder {
            pp::text(name.clone(), None, Some(format!("v_{name}")), None)
        } else {
            pp::text(name.clone(), None, None, Some(format!("#v_{name}")))
        }),
        _ => Ok(pp::text(name, None, None, None)),
    }
}

/// Source `pp_vars`.
pub fn pp_vars(
    vs: &[Atom],
    context: &JaxprPpContext,
    separator: &str,
    print_shapes: bool,
    is_binder: bool,
) -> Result<Doc, SourceError> {
    let separator_doc = pp::text(
        if separator.is_empty() {
            String::new()
        } else {
            separator.to_owned()
        },
        None,
        None,
        None,
    );
    let sep = separator_doc.add(&pp::group(pp::brk(" ")));
    let mut docs = Vec::with_capacity(vs.len());
    for v in vs {
        let var_doc = pp_var(v, context, true, is_binder)?;
        if print_shapes {
            let aval = pp_aval(&v.aval())?;
            docs.push(var_doc.add(&pp::type_annotation(pp::text(
                format!(":{aval}"),
                None,
                None,
                None,
            ))));
        } else {
            docs.push(var_doc);
        }
    }
    Ok(pp::nest(2, pp::group(pp::join(sep, docs))))
}

/// Source `str(v)` for a parameter value.
///
/// Parameter values are opaque handles, so this renders the common scalar and
/// text cases and reports an opaque placeholder otherwise.
fn param_value_str(value: &CoreIrValue) -> String {
    let any = &**value as &dyn Any;
    if let Some(text) = any.downcast_ref::<String>() {
        return text.clone();
    }
    if let Some(text) = any.downcast_ref::<&'static str>() {
        return (*text).to_owned();
    }
    if let Some(flag) = any.downcast_ref::<bool>() {
        return if *flag { "True" } else { "False" }.to_owned();
    }
    if let Some(number) = any.downcast_ref::<i64>() {
        return number.to_string();
    }
    if let Some(number) = any.downcast_ref::<i32>() {
        return number.to_string();
    }
    if let Some(number) = any.downcast_ref::<u64>() {
        return number.to_string();
    }
    if let Some(number) = any.downcast_ref::<usize>() {
        return number.to_string();
    }
    if let Some(number) = any.downcast_ref::<f64>() {
        return format_python_float(*number);
    }
    if let Some(value) = any.downcast_ref::<RustTreeAuxValue>() {
        return value.repr_str();
    }
    "<value>".to_owned()
}

/// Python `str(float)` for the common finite cases.
fn format_python_float(value: f64) -> String {
    if value.is_nan() {
        return "nan".to_owned();
    }
    if value.is_infinite() {
        return if value.is_sign_negative() {
            "-inf".to_owned()
        } else {
            "inf".to_owned()
        };
    }
    if value.fract() == 0.0 && value.abs() < 1e16 {
        return format!("{value:.1}");
    }
    format!("{value}")
}

/// Source `re.sub(r" at 0x([0-9a-fA-F]+)", mask)` for parameter rendering.
fn mask_addresses(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let bytes = text.as_bytes();
    let mut index = 0;
    while index < bytes.len() {
        if text[index..].starts_with(" at 0x") {
            out.push_str(" at 0x");
            index += " at 0x".len();
            while index < bytes.len() && bytes[index].is_ascii_hexdigit() {
                out.push('X');
                index += 1;
            }
        } else {
            let ch = text[index..].chars().next().expect("non-empty");
            out.push(ch);
            index += ch.len_utf8();
        }
    }
    out
}

/// Source `pp_kv_pair`.
pub fn pp_kv_pair(
    k: &str,
    v: &CoreIrValue,
    context: &JaxprPpContext,
    settings: &JaxprPpSettings,
) -> Result<Doc, SourceError> {
    let any = &**v as &dyn Any;
    let value_doc = if let Some(tuple) = any.downcast_ref::<JaxprTuple>()
        && tuple
            .items()
            .iter()
            .all(|item| (&**item as &dyn Any).is::<Jaxpr>())
    {
        let jaxprs = tuple
            .items()
            .iter()
            .map(|item| {
                (&**item as &dyn Any)
                    .downcast_ref::<Jaxpr>()
                    .cloned()
                    .expect("checked above")
            })
            .collect::<Vec<_>>();
        pp_jaxprs(&jaxprs, context, settings)?
    } else if let Some(jaxpr) = any.downcast_ref::<Jaxpr>() {
        pp_jaxpr(jaxpr, context, settings)?
    } else if let Some(doc) = any.downcast_ref::<Doc>() {
        doc.clone()
    } else {
        pp::text(mask_addresses(&param_value_str(v)), None, None, None)
    };
    Ok(pp::text(format!("{k}="), None, None, None).add(&value_doc))
}

/// Source `pp_kv_pairs`.
pub fn pp_kv_pairs(
    kv_pairs: &[(String, CoreIrValue)],
    context: &JaxprPpContext,
    settings: &JaxprPpSettings,
) -> Result<Doc, SourceError> {
    if kv_pairs.is_empty() {
        return Ok(pp::nil());
    }
    let mut docs = Vec::with_capacity(kv_pairs.len());
    for (k, v) in kv_pairs {
        docs.push(pp_kv_pair(k, v, context, settings)?);
    }
    Ok(pp::group(pp::concat(vec![
        pp::nest(
            2,
            pp::concat(vec![
                pp::text("[", None, None, None),
                pp::brk(""),
                pp::join(pp::brk(" "), docs),
            ]),
        ),
        pp::brk(""),
        pp::text("]", None, None, None),
    ])))
}

/// Source `CustomPpEqnRule`.
pub type CustomPpEqnRule = Arc<
    dyn Fn(&JaxprEqn, &JaxprPpContext, &JaxprPpSettings) -> Result<Doc, SourceError> + Send + Sync,
>;

/// Source `PpSubjaxprsRule`.
pub type PpSubjaxprsRule =
    Arc<dyn Fn(&JaxprEqn) -> Result<Vec<(Option<String>, Jaxpr)>, SourceError> + Send + Sync>;

static PP_EQN_RULES: OnceLock<RwLock<HashMap<usize, CustomPpEqnRule>>> = OnceLock::new();
static PP_SUBJAXPRS_RULES: OnceLock<RwLock<HashMap<usize, PpSubjaxprsRule>>> = OnceLock::new();

fn pp_eqn_rules() -> &'static RwLock<HashMap<usize, CustomPpEqnRule>> {
    PP_EQN_RULES.get_or_init(|| RwLock::new(HashMap::new()))
}

fn pp_subjaxprs_rules() -> &'static RwLock<HashMap<usize, PpSubjaxprsRule>> {
    PP_SUBJAXPRS_RULES.get_or_init(|| RwLock::new(HashMap::new()))
}

/// Source `pp_eqn_rules[primitive] = rule`.
pub fn register_pp_eqn_rule(primitive: &Primitive, rule: CustomPpEqnRule) {
    pp_eqn_rules()
        .write()
        .expect("pp_eqn_rules lock poisoned")
        .insert(primitive.allocation_id(), rule);
}

pub fn get_pp_eqn_rule(primitive: &PrimitiveRef) -> Option<CustomPpEqnRule> {
    pp_eqn_rules()
        .read()
        .expect("pp_eqn_rules lock poisoned")
        .get(&primitive.allocation_id())
        .cloned()
}

/// Source `pp_subjaxprs_rules[primitive] = rule`.
pub fn register_pp_subjaxprs_rule(primitive: &Primitive, rule: PpSubjaxprsRule) {
    pp_subjaxprs_rules()
        .write()
        .expect("pp_subjaxprs_rules lock poisoned")
        .insert(primitive.allocation_id(), rule);
}

pub fn get_pp_subjaxprs_rule(primitive: &PrimitiveRef) -> Option<PpSubjaxprsRule> {
    pp_subjaxprs_rules()
        .read()
        .expect("pp_subjaxprs_rules lock poisoned")
        .get(&primitive.allocation_id())
        .cloned()
}

/// Source `eqn.source_info`, when the equation carries a source-info value.
fn eqn_source_info(eqn: &JaxprEqn) -> Option<crate::_src::source_info_util::SourceInfo> {
    let info = eqn.source_info();
    (&*info as &dyn Any)
        .downcast_ref::<crate::_src::source_info_util::SourceInfo>()
        .cloned()
}

/// Source `_pp_subjaxprs`.
pub fn pp_subjaxprs(
    eqn: &JaxprEqn,
    settings: &JaxprPpSettings,
) -> Result<Vec<(Option<String>, Jaxpr)>, SourceError> {
    if settings.custom_pp_eqn_rules
        && let Some(rule) = get_pp_subjaxprs_rule(&eqn.primitive())
    {
        return rule(eqn);
    }
    let name = eqn
        .params()
        .read()
        .expect("eqn params lock poisoned")
        .get("name")
        .and_then(|value| (&**value as &dyn Any).downcast_ref::<String>())
        .cloned();
    // TODO: keep an elaborate heuristic for name=, as in the source.
    jaxprs_in_params(&eqn.params())
        .map(|jaxpr| jaxpr.map(|jaxpr| (name.clone(), jaxpr)))
        .collect::<Result<Vec<_>, _>>()
}

/// Source `_pp_eqn`.
pub fn pp_eqn_with(
    eqn: &JaxprEqn,
    context: &JaxprPpContext,
    settings: &JaxprPpSettings,
    params: Option<Vec<String>>,
    name: Option<&str>,
) -> Result<Doc, SourceError> {
    let source_info = eqn_source_info(eqn);
    // Source `source_info_util.summarize` needs the traceback provider, which
    // this port does not have; the name stack is the available source text.
    let annotation = if settings.source_info {
        source_info
            .as_ref()
            .map(|info| info.name_stack().to_string())
    } else {
        None
    };
    let param_names = params.unwrap_or_else(|| {
        let map = eqn.params();
        let guard = map.read().expect("eqn params lock poisoned");
        let mut names: Vec<String> = guard.keys().cloned().collect();
        names.sort();
        names
    });
    let name_stack_annotation = if settings.name_stack {
        source_info
            .as_ref()
            .map(|info| format!("[{}]", info.name_stack()))
    } else {
        None
    };
    let outvars = eqn
        .outvars()
        .read()
        .expect("eqn outvars lock poisoned")
        .clone();
    let invars = eqn
        .invars()
        .read()
        .expect("eqn invars lock poisoned")
        .clone();
    let lhs = pp_vars(
        &outvars.iter().cloned().map(Atom::Var).collect::<Vec<_>>(),
        context,
        "",
        settings.print_shapes,
        true,
    )?;
    let primitive_name = match name {
        Some(name) => name.to_owned(),
        None => eqn
            .primitive()
            .name()
            .unwrap_or_else(|_| "<primitive>".to_owned()),
    };
    let mut rhs: Vec<Doc> = Vec::new();
    rhs.push(pp::text(primitive_name, name_stack_annotation, None, None));
    let params_map = eqn.params();
    let param_guard = params_map.read().expect("eqn params lock poisoned");
    let kv_pairs: Vec<(String, CoreIrValue)> = param_names
        .iter()
        .filter_map(|key| {
            param_guard
                .get(key)
                .map(|value| (key.clone(), Arc::clone(value)))
        })
        .collect();
    drop(param_guard);
    rhs.push(pp_kv_pairs(&kv_pairs, context, settings)?);
    rhs.push(pp::text(" ", None, None, None).add(&pp_vars(&invars, context, "", false, false)?));
    if outvars.is_empty() {
        Ok(pp::concat(rhs))
    } else {
        let mut docs = vec![lhs, pp::text(" = ", annotation, None, None)];
        docs.extend(rhs);
        Ok(pp::concat(docs))
    }
}

/// Source `_pp_eqn`.
pub fn pp_eqn_default(
    eqn: &JaxprEqn,
    context: &JaxprPpContext,
    settings: &JaxprPpSettings,
) -> Result<Doc, SourceError> {
    pp_eqn_with(eqn, context, settings, None, None)
}

/// Source `pp_eqn`.
pub fn pp_eqn(
    eqn: &JaxprEqn,
    context: &JaxprPpContext,
    settings: &JaxprPpSettings,
) -> Result<Doc, SourceError> {
    let rule = if settings.custom_pp_eqn_rules {
        get_pp_eqn_rule(&eqn.primitive())
    } else {
        None
    };
    let doc = match rule {
        Some(rule) => rule(eqn, context, settings)?,
        None => pp_eqn_default(eqn, context, settings)?,
    };
    Ok(
        match eqn_source_info(eqn).and_then(|info| info.traceback().cloned()) {
            Some(traceback) => pp::source_map(doc, traceback),
            None => doc,
        },
    )
}

/// Source `pp_eqns`.
pub fn pp_eqns(
    eqns: &[JaxprEqn],
    context: &JaxprPpContext,
    settings: &JaxprPpSettings,
) -> Result<Doc, SourceError> {
    let mut docs = Vec::with_capacity(eqns.len());
    for eqn in eqns {
        docs.push(pp_eqn(eqn, context, settings)?);
    }
    Ok(pp::join(pp::brk("; "), docs))
}

/// Source `pp_effect`.
pub fn pp_effect(effect: &crate::_src::effects::EffectValue) -> Doc {
    pp::text(effect.to_string(), None, None, None)
}

/// Source `pp_jaxpr_skeleton`.
pub fn pp_jaxpr_skeleton(
    jaxpr: &Jaxpr,
    eqns_fn: &dyn Fn() -> Result<Doc, SourceError>,
    context: &JaxprPpContext,
    settings: &JaxprPpSettings,
) -> Result<Doc, SourceError> {
    let constvars: Vec<Atom> = jaxpr
        .constvars()
        .read()
        .expect("Jaxpr constvars lock poisoned")
        .iter()
        .cloned()
        .map(Atom::Var)
        .collect();
    let invars: Vec<Atom> = jaxpr
        .invars()
        .read()
        .expect("Jaxpr invars lock poisoned")
        .iter()
        .cloned()
        .map(Atom::Var)
        .collect();
    let constvars_doc = pp_vars(&constvars, context, "", settings.print_shapes, true)?;
    let invars_doc = pp_vars(&invars, context, "", settings.print_shapes, true)?;
    let eqns_doc = eqns_fn()?;
    let outvars = jaxpr
        .outvars()
        .read()
        .expect("Jaxpr outvars lock poisoned")
        .clone();
    let outvars_doc = pp::concat(vec![
        pp::text("(", None, None, None),
        pp_vars(&outvars, context, ",", false, false)?,
        pp::text(
            if outvars.len() == 1 { ",)" } else { ")" },
            None,
            None,
            None,
        ),
    ]);
    let mut effect_docs: Vec<Doc> = Vec::new();
    if settings.print_effects {
        effect_docs.push(pp::text(" : { ", None, None, None));
        for (index, effect) in jaxpr.effects().iter().enumerate() {
            if index > 0 {
                effect_docs.push(pp::text(", ", None, None, None));
            }
            effect_docs.push(pp_effect(effect));
        }
        effect_docs.push(pp::text(" }", None, None, None));
    }
    let body = pp::group(pp::nest(
        2,
        pp::concat(vec![
            pp::text("{ ", None, None, None),
            pp::keyword(pp::text("lambda ", None, None, None)),
            constvars_doc,
            pp::text("; ", None, None, None),
            invars_doc,
            pp::text(". ", None, None, None),
            pp::keyword(pp::text("let", None, None, None)),
            pp::nest(2, pp::brk(" ").add(&eqns_doc)),
            pp::brk(" "),
            pp::keyword(pp::text("in ", None, None, None)),
            outvars_doc,
            pp::concat(effect_docs),
        ]),
    ));
    Ok(body.add(&pp::text(" }", None, None, None)))
}

/// Source `pp_shared_jaxpr`.
pub fn pp_shared_jaxpr(
    name: &str,
    jaxpr: &Jaxpr,
    context: &JaxprPpContext,
    settings: &JaxprPpSettings,
) -> Result<Doc, SourceError> {
    let eqns_fn = || {
        let eqns = jaxpr
            .eqns()
            .read()
            .expect("Jaxpr eqns lock poisoned")
            .clone();
        pp_eqns(&eqns, context, settings)
    };
    let skeleton = pp_jaxpr_skeleton(jaxpr, &eqns_fn, context, settings)?;
    Ok(pp::concat(vec![
        pp::text("let ", None, None, None),
        pp::text(name, None, Some(format!("g_{name}")), None),
        pp::text(" = ", None, None, None),
        skeleton,
        pp::text(" in", None, None, None),
        pp::brk(" "),
    ]))
}

/// Source `pp_jaxpr`.
pub fn pp_jaxpr(
    jaxpr: &Jaxpr,
    context: &JaxprPpContext,
    settings: &JaxprPpSettings,
) -> Result<Doc, SourceError> {
    if let Some(name) = context.shared_jaxpr_name(jaxpr) {
        return Ok(pp::text(
            name.clone(),
            None,
            None,
            Some(format!("#g_{name}")),
        ));
    }
    let eqns_fn = || {
        let eqns = jaxpr
            .eqns()
            .read()
            .expect("Jaxpr eqns lock poisoned")
            .clone();
        pp_eqns(&eqns, context, settings)
    };
    pp_jaxpr_skeleton(jaxpr, &eqns_fn, context, settings)
}

/// Source `pp_jaxprs`.
pub fn pp_jaxprs(
    jaxprs: &[Jaxpr],
    context: &JaxprPpContext,
    settings: &JaxprPpSettings,
) -> Result<Doc, SourceError> {
    let mut docs = Vec::with_capacity(jaxprs.len());
    for jaxpr in jaxprs {
        docs.push(pp_jaxpr(jaxpr, context, settings)?);
    }
    Ok(pp::group(pp::concat(vec![
        pp::nest(
            2,
            pp::concat(vec![
                pp::text("(", None, None, None),
                pp::brk(""),
                pp::join(pp::brk(" "), docs),
            ]),
        ),
        pp::brk(""),
        pp::text(")", None, None, None),
    ])))
}

/// Source `pp_jaxpr_eqn_range`.
pub fn pp_jaxpr_eqn_range(
    jaxpr: &Jaxpr,
    lo: usize,
    hi: usize,
    context: &JaxprPpContext,
    settings: &JaxprPpSettings,
) -> Result<Doc, SourceError> {
    let eqns = jaxpr
        .eqns()
        .read()
        .expect("Jaxpr eqns lock poisoned")
        .clone();
    let eqn_count = eqns.len();
    let lo = lo.min(eqn_count);
    let hi = hi.min(eqn_count).max(lo);
    let slice: Vec<JaxprEqn> = eqns[lo..hi].to_vec();
    let eqns_fn = || {
        let mut docs: Vec<Doc> = Vec::new();
        if slice.is_empty() && eqn_count != 0 {
            docs.push(pp::text("...", None, None, None));
        } else {
            if lo != 0 {
                docs.push(pp::text("...", None, None, None));
            }
            for eqn in &slice {
                docs.push(pp_eqn(eqn, context, settings)?);
            }
            if hi != eqn_count {
                docs.push(pp::text("...", None, None, None));
            }
        }
        Ok(pp::join(pp::brk("; "), docs))
    };
    pp_jaxpr_skeleton(jaxpr, &eqns_fn, context, settings)
}

/// Source `pp_toplevel_jaxpr`: hoist jaxprs printed more than once.
pub fn pp_toplevel_jaxpr(
    jaxpr_to_print: &Jaxpr,
    settings: &JaxprPpSettings,
) -> Result<Doc, SourceError> {
    let context = JaxprPpContext::new(Some(dropvars(jaxpr_to_print)));

    let mut names: HashMap<usize, String> = HashMap::new();
    let mut jaxpr_counts: HashMap<usize, usize> = HashMap::new();
    let mut jaxprs: HashMap<usize, Jaxpr> = HashMap::new();
    // Source `Counter` insertion order: first-seen ids drive the hoisted
    // definitions and the `jaxpr`/`jaxpr1` name allocation.
    let mut discovery_order: Vec<usize> = Vec::new();
    let root_id = jaxpr_to_print.allocation_id();
    jaxprs.insert(root_id, jaxpr_to_print.clone());
    let mut queue: VecDeque<Jaxpr> = VecDeque::new();
    queue.push_back(jaxpr_to_print.clone());
    while let Some(jaxpr) = queue.pop_front() {
        let id = jaxpr.allocation_id();
        if !jaxpr_counts.contains_key(&id) {
            discovery_order.push(id);
        }
        *jaxpr_counts.entry(id).or_insert(0) += 1;
        let eqns = jaxpr
            .eqns()
            .read()
            .expect("Jaxpr eqns lock poisoned")
            .clone();
        if id != root_id && eqns.len() > 10 {
            *jaxpr_counts.entry(id).or_insert(0) += 1;
        }
        for eqn in &eqns {
            for (name, subjaxpr) in pp_subjaxprs(eqn, settings)? {
                let sub_id = subjaxpr.allocation_id();
                jaxprs.entry(sub_id).or_insert_with(|| subjaxpr.clone());
                queue.push_back(subjaxpr.clone());
                if let Some(name) = name {
                    names
                        .entry(sub_id)
                        .or_insert_with(|| name.trim_matches(|c| c == '<' || c == '>').to_owned());
                }
            }
        }
    }

    let mut name_counts: HashMap<String, usize> = HashMap::new();
    let mut shared: Vec<(String, Jaxpr)> = Vec::new();
    for id in &discovery_order {
        let count = jaxpr_counts.get(id).copied().unwrap_or(0);
        if count == 1 {
            continue;
        }
        let mut name = names.get(id).cloned().unwrap_or_else(|| "jaxpr".to_owned());
        match name_counts.get(&name).copied() {
            Some(count) if count > 0 => {
                name_counts.insert(name.clone(), count + 1);
                name = format!("{name}{count}");
                *name_counts.entry(name.clone()).or_insert(0) += 1;
            }
            _ => {
                *name_counts.entry(name.clone()).or_insert(0) += 1;
            }
        }
        context.add_shared_jaxpr(jaxprs.get(id).expect("collected jaxpr"), &name);
        shared.push((name, jaxprs.get(id).expect("collected jaxpr").clone()));
    }

    let mut docs: Vec<Doc> = Vec::with_capacity(shared.len() + 1);
    for (name, jaxpr) in &shared {
        docs.push(pp_shared_jaxpr(name, jaxpr, &context, settings)?);
    }
    docs.push(pp_jaxpr(jaxpr_to_print, &context, settings)?);
    Ok(pp::concat(docs))
}

// ---------------------------------------------------------------------------
// Slice canonicalization
// ---------------------------------------------------------------------------

/// The source builtin `slice` object.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct PySliceSpec {
    pub start: Option<BigInt>,
    pub stop: Option<BigInt>,
    pub step: Option<BigInt>,
}

impl PySliceSpec {
    pub fn new(start: Option<BigInt>, stop: Option<BigInt>, step: Option<BigInt>) -> Self {
        Self { start, stop, step }
    }
}

/// Source `canonicalize_slice` for constant dimensions.
///
/// Symbolic dimensions require the shape-polymorphism operators, which are not
/// ported; a symbolic axis size or bound reports the missing provider instead
/// of guessing.
pub fn canonicalize_slice(
    slice: &PySliceSpec,
    axis_size: &BigInt,
) -> Result<(BigInt, BigInt, BigInt), CoreError> {
    let zero = BigInt::from(0);
    let one = BigInt::from(1);
    let step = slice.step.clone().unwrap_or_else(|| one.clone());
    if step == zero {
        return Err(CoreError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "slice step cannot be zero",
        )));
    }
    let step_gt_0 = step > zero;

    let clamp_index = |i: &BigInt, which: &str| -> Result<BigInt, CoreError> {
        debug_assert!(!which.is_empty());
        let i_ge_0 = i >= &zero;
        Ok(if i_ge_0 {
            if step_gt_0 {
                min_dim(axis_size, i)
            } else {
                min_dim(&(axis_size - &one), i)
            }
        } else if step_gt_0 {
            max_dim(&zero, &(axis_size + i))
        } else {
            max_dim(&(-&one), &(axis_size + i))
        })
    };

    let start = match &slice.start {
        None => {
            if step_gt_0 {
                zero.clone()
            } else {
                axis_size - &one
            }
        }
        Some(start) => clamp_index(start, "start")?,
    };
    let stop = match &slice.stop {
        None => {
            if step_gt_0 {
                axis_size.clone()
            } else {
                -&one
            }
        }
        Some(stop) => clamp_index(stop, "stop")?,
    };
    let gap = if step_gt_0 { step.clone() } else { -&step };
    let distance = if step_gt_0 {
        &stop - &start
    } else {
        &start - &stop
    };
    let numerator = max_dim(&zero, &(&distance + &gap - &one));
    let slice_size = numerator / gap;
    Ok((start, step, slice_size))
}

/// Source `min_dim` for constant dimensions.
pub fn min_dim(d1: &BigInt, d2: &BigInt) -> BigInt {
    if d1 <= d2 { d1.clone() } else { d2.clone() }
}

/// Source `max_dim` for constant dimensions.
pub fn max_dim(d1: &BigInt, d2: &BigInt) -> BigInt {
    if d1 >= d2 { d1.clone() } else { d2.clone() }
}

// ---------------------------------------------------------------------------
// ShapedArray
// ---------------------------------------------------------------------------

use super::dtypes::{DType, DynDType, is_inexact, short_dtype_name};

/// Source `ShapedArray`: the standard concrete abstract value.
///
/// Sharding is a provider-owned handle in this port; `None` is the source
/// "unsharded / inferred" state. `str_short` therefore renders the dtype and
/// shape only, without mesh/spec/axis-type suffixes.
#[derive(Clone, Debug)]
pub struct ShapedArray {
    shape: Vec<BigInt>,
    dtype: DType,
    weak_type: bool,
    sharding: Option<CoreIrValue>,
    manual_axis_type: Option<CoreIrValue>,
    memory_space: MemorySpace,
    layout: Option<CoreIrValue>,
}

impl ShapedArray {
    pub fn new(shape: Vec<BigInt>, dtype: DType, weak_type: bool) -> Self {
        Self {
            shape,
            dtype,
            weak_type,
            sharding: None,
            manual_axis_type: None,
            memory_space: MemorySpace::Device,
            layout: None,
        }
    }

    /// Source `ShapedArray._create`: every field supplied explicitly.
    pub fn new_with(
        shape: Vec<BigInt>,
        dtype: DType,
        weak_type: bool,
        sharding: Option<CoreIrValue>,
        manual_axis_type: Option<CoreIrValue>,
        memory_space: MemorySpace,
        layout: Option<CoreIrValue>,
    ) -> Self {
        Self {
            shape,
            dtype,
            weak_type,
            sharding,
            manual_axis_type,
            memory_space,
            layout,
        }
    }

    /// Source `array_abstraction_level`.
    pub const ARRAY_ABSTRACTION_LEVEL: u8 = 2;

    pub fn memory_space(&self) -> MemorySpace {
        self.memory_space
    }

    pub fn layout(&self) -> Option<&CoreIrValue> {
        self.layout.as_ref()
    }

    /// Source `ndim`.
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    /// Source `size`: zero when any dimension is a constant zero.
    pub fn size(&self) -> BigInt {
        if self.shape.iter().any(|dim| *dim == BigInt::from(0)) {
            return BigInt::from(0);
        }
        self.shape.iter().product()
    }

    /// Source `_len`.
    pub fn len(&self) -> Result<BigInt, CoreError> {
        self.shape.first().cloned().ok_or_else(|| {
            CoreError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                "len() of unsized object",
            ))
        })
    }

    /// Source `__repr__`.
    pub fn repr(&self) -> String {
        let weak = if self.weak_type {
            ", weak_type=True"
        } else {
            ""
        };
        format!("ShapedArray({}{weak})", self.short_str(false))
    }

    /// Source `__str__`.
    pub fn str_value(&self) -> String {
        let weak = if self.weak_type { "~" } else { "" };
        format!("{weak}{}", self.short_str(false))
    }

    /// Source `to_tangent_aval`, returned as the concrete aval.
    pub fn tangent_aval(&self) -> Self {
        let dtype = match primal_dtype_to_tangent_dtype(&DynDType::Builtin(self.dtype)) {
            DynDType::Builtin(dtype) => dtype,
            DynDType::Extended(extended) => extended.rules.tangent_dtype,
        };
        Self::new_with(
            self.shape.clone(),
            dtype,
            self.weak_type,
            self.sharding.clone(),
            self.manual_axis_type.clone(),
            self.memory_space,
            self.layout.clone(),
        )
    }

    pub fn shape(&self) -> &[BigInt] {
        &self.shape
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn weak_type(&self) -> bool {
        self.weak_type
    }

    pub fn sharding(&self) -> Option<&CoreIrValue> {
        self.sharding.as_ref()
    }

    pub fn manual_axis_type(&self) -> Option<&CoreIrValue> {
        self.manual_axis_type.as_ref()
    }

    /// Source `update`: unspecified components keep their current value.
    pub fn update(
        &self,
        shape: Option<Vec<BigInt>>,
        dtype: Option<DType>,
        weak_type: Option<bool>,
        sharding: Option<Option<CoreIrValue>>,
    ) -> Self {
        Self::new_with(
            shape.unwrap_or_else(|| self.shape.clone()),
            dtype.unwrap_or(self.dtype),
            weak_type.unwrap_or(self.weak_type),
            sharding.unwrap_or_else(|| self.sharding.clone()),
            self.manual_axis_type.clone(),
            self.memory_space,
            self.layout.clone(),
        )
    }

    /// Source `update` for the option-carrying fields.
    pub fn update_options(
        &self,
        memory_space: Option<MemorySpace>,
        layout: Option<Option<CoreIrValue>>,
        manual_axis_type: Option<Option<CoreIrValue>>,
    ) -> Self {
        Self::new_with(
            self.shape.clone(),
            self.dtype,
            self.weak_type,
            self.sharding.clone(),
            manual_axis_type.unwrap_or_else(|| self.manual_axis_type.clone()),
            memory_space.unwrap_or(self.memory_space),
            layout.unwrap_or_else(|| self.layout.clone()),
        )
    }

    /// Source `str_short` for the unsharded representation.
    ///
    /// Sharding/mesh/axis-type and layout suffixes need the unported sharding
    /// layer; the non-default memory space suffix is included.
    fn short_str(&self, short_dtypes: bool) -> String {
        let dims: Vec<String> = self.shape.iter().map(ToString::to_string).collect();
        let dtype = if short_dtypes {
            short_dtype_name(self.dtype)
        } else {
            self.dtype.to_string().replace("void", "float0")
        };
        let memory_space = match self.memory_space {
            MemorySpace::Device => String::new(),
            MemorySpace::Host => "<host>".to_owned(),
            MemorySpace::Any => "<any>".to_owned(),
        };
        format!("{dtype}{memory_space}[{}]", dims.join(","))
    }
}

impl AbstractValue for ShapedArray {
    fn concrete_type_id(&self) -> Option<TypeId> {
        Some(TypeId::of::<ShapedArray>())
    }

    fn str_short(&self, short_dtypes: bool, _mesh_axis_types: bool) -> Result<String, SourceError> {
        Ok(self.short_str(short_dtypes))
    }

    fn source_repr(&self) -> Result<String, SourceError> {
        Ok(format!("ShapedArray({})", self.short_str(false)))
    }

    fn update(&self, kwargs: &[(String, CoreIrValue)]) -> Result<AbstractValueRef, CoreIrError> {
        let mut shape = None;
        let mut dtype = None;
        let mut weak_type = None;
        let mut sharding = None;
        let mut memory_space = None;
        for (key, value) in kwargs {
            match key.as_str() {
                "shape" => {
                    let tuple = (&**value as &dyn Any).downcast_ref::<RustTreeTuple>();
                    let items = tuple
                        .map(|tuple| tuple.0.clone())
                        .unwrap_or_else(|| vec![Arc::clone(value)]);
                    let mut dims = Vec::with_capacity(items.len());
                    for item in items {
                        dims.push(bigint_from_value(&item)?);
                    }
                    shape = Some(dims);
                }
                "dtype" => {
                    dtype = Some(dtype_from_value(value)?);
                }
                "weak_type" => {
                    weak_type = (&**value as &dyn Any).downcast_ref::<bool>().copied();
                }
                "sharding" => {
                    sharding = Some(Some(Arc::clone(value)));
                }
                "memory_space" => {
                    memory_space = (&**value as &dyn Any)
                        .downcast_ref::<MemorySpace>()
                        .copied();
                    if memory_space.is_none() {
                        return Err(CoreIrError::ValueError {
                            message: "memory_space must be a MemorySpace".to_owned(),
                        });
                    }
                }
                other => {
                    return Err(CoreIrError::ValueError {
                        message: format!("unexpected ShapedArray update keyword {other}"),
                    });
                }
            }
        }
        Ok(AbstractValueRef::new(
            self.update_options(memory_space, None, None)
                .update(shape, dtype, weak_type, sharding),
        ))
    }

    fn update_weak_type(&self, weak_type: bool) -> Option<AbstractValueRef> {
        if weak_type == self.weak_type {
            return None;
        }
        Some(AbstractValueRef::new(self.update(
            None,
            None,
            Some(weak_type),
            None,
        )))
    }

    fn weak_type(&self) -> Option<bool> {
        Some(self.weak_type)
    }

    fn comparison(&self) -> Option<AvalComparison> {
        Some(AvalComparison {
            shape: self.shape.clone(),
            dtype: self.dtype,
            weak_type: self.weak_type,
            memory_space: self.memory_space,
            manual_axis_type: self.manual_axis_type.clone(),
            layout: self.layout.clone(),
            sharding: self.sharding.clone(),
        })
    }

    fn to_tangent_aval(&self) -> Result<AbstractValueRef, CoreIrError> {
        Ok(AbstractValueRef::new(self.tangent_aval()))
    }

    fn to_ct_aval(&self) -> Result<AbstractValueRef, CoreIrError> {
        // Source `primal_sharding_to_cotangent_sharding` and `mat.to_ct_mat()`
        // need the sharding layer.
        Err(CoreIrError::UnsupportedProvider {
            operation: "primal_sharding_to_cotangent_sharding",
        })
    }
}

fn bigint_from_value(value: &CoreIrValue) -> Result<BigInt, CoreIrError> {
    let any = &**value as &dyn Any;
    if let Some(value) = any.downcast_ref::<BigInt>() {
        return Ok(value.clone());
    }
    if let Some(value) = any.downcast_ref::<i64>() {
        return Ok(BigInt::from(*value));
    }
    if let Some(value) = any.downcast_ref::<usize>() {
        return Ok(BigInt::from(*value));
    }
    Err(CoreIrError::ValueError {
        message: "shape dimension is not an integer".to_owned(),
    })
}

fn dtype_from_value(value: &CoreIrValue) -> Result<DType, CoreIrError> {
    let any = &**value as &dyn Any;
    if let Some(dtype) = any.downcast_ref::<DType>() {
        return Ok(*dtype);
    }
    Err(CoreIrError::ValueError {
        message: "dtype value is not a DType".to_owned(),
    })
}

impl PartialEq for ShapedArray {
    fn eq(&self, other: &Self) -> bool {
        let same_handle = |a: &Option<CoreIrValue>, b: &Option<CoreIrValue>| match (a, b) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        };
        self.shape == other.shape
            && self.dtype == other.dtype
            && self.weak_type == other.weak_type
            && same_handle(&self.sharding, &other.sharding)
            && same_handle(&self.manual_axis_type, &other.manual_axis_type)
            && self.memory_space == other.memory_space
            && same_handle(&self.layout, &other.layout)
    }
}

impl Eq for ShapedArray {}

impl Hash for ShapedArray {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.shape.hash(state);
        self.dtype.hash(state);
        self.weak_type.hash(state);
        self.memory_space.hash(state);
        for value in [&self.sharding, &self.manual_axis_type, &self.layout]
            .into_iter()
            .flatten()
        {
            (Arc::as_ptr(value) as *const () as usize).hash(state);
        }
    }
}

/// Source `mapped_aval` for a single integer axis: removes that axis and checks
/// the mapped size.
pub fn mapped_aval(
    size: usize,
    axis: usize,
    aval: &ShapedArray,
) -> Result<ShapedArray, CoreIrError> {
    let mut shape = aval.shape().to_vec();
    if axis >= shape.len() {
        return Err(CoreIrError::ValueError {
            message: format!("axis {axis} out of bounds for rank {}", shape.len()),
        });
    }
    let expected = shape[axis].clone();
    if expected != BigInt::from(size) {
        return Err(CoreIrError::ValueError {
            message: format!("mapped axis size {expected} does not match the batch size {size}"),
        });
    }
    shape.remove(axis);
    Ok(aval.update(Some(shape), None, None, None))
}

/// Source `unmapped_aval` for a single integer axis: inserts the mapped axis.
pub fn unmapped_aval(
    size: usize,
    axis: usize,
    aval: &ShapedArray,
) -> Result<ShapedArray, CoreIrError> {
    let mut shape = aval.shape().to_vec();
    if axis > shape.len() {
        return Err(CoreIrError::ValueError {
            message: format!("axis {axis} out of bounds for rank {}", shape.len()),
        });
    }
    shape.insert(axis, BigInt::from(size));
    Ok(aval.update(Some(shape), None, None, None))
}

// ---------------------------------------------------------------------------
// Python scalar avals
// ---------------------------------------------------------------------------

/// Source `_bool_aval`: Python `bool` has a single width and is not weak.
pub fn python_bool_aval() -> ShapedArray {
    ShapedArray::new(Vec::new(), DType::Bool, false)
}

/// Source `_int_aval`: weak int32/int64 with the source overflow messages.
pub fn python_int_aval(value: &BigInt, enable_x64: bool) -> Result<ShapedArray, SourceError> {
    let (min, max, dtype, name) = if enable_x64 {
        (
            BigInt::from(i64::MIN),
            BigInt::from(i64::MAX),
            DType::Int64,
            "int64",
        )
    } else {
        (
            BigInt::from(i32::MIN),
            BigInt::from(i32::MAX),
            DType::Int32,
            "int32",
        )
    };
    if value < &min || value > &max {
        return Err(SourceError::new(
            SourceErrorClass::OverflowError,
            format!("Python int {value} too large to convert to {name}"),
        ));
    }
    Ok(ShapedArray::new(Vec::new(), dtype, true))
}

/// Source `_float_aval`: weak float32/float64 by the x64 flag.
pub fn python_float_aval(enable_x64: bool) -> ShapedArray {
    let dtype = if enable_x64 {
        DType::Float64
    } else {
        DType::Float32
    };
    ShapedArray::new(Vec::new(), dtype, true)
}

/// Source `_complex_aval`: weak complex64/complex128 by the x64 flag.
pub fn python_complex_aval(enable_x64: bool) -> ShapedArray {
    let dtype = if enable_x64 {
        DType::Complex128
    } else {
        DType::Complex64
    };
    ShapedArray::new(Vec::new(), dtype, true)
}

// ---------------------------------------------------------------------------
// Dimension equality and divisibility helpers
// ---------------------------------------------------------------------------

/// Source `definitely_equal` for opaque dimension values.
///
/// Tracers compare by referent identity in the source; opaque handles here
/// compare by allocation identity, and the common scalar cases compare by value.
fn integer_scalar_value(value: &dyn Any) -> Option<BigInt> {
    macro_rules! integer {
        ($($ty:ty),* $(,)?) => {
            $(if let Some(value) = value.downcast_ref::<$ty>() {
                return Some(BigInt::from(*value));
            })*
        };
    }
    if let Some(value) = value.downcast_ref::<bool>() {
        return Some(BigInt::from(*value as u8));
    }
    integer!(i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize);
    value.downcast_ref::<BigInt>().cloned()
}

pub fn definitely_equal(x: &CoreIrValue, y: &CoreIrValue) -> bool {
    if Arc::ptr_eq(x, y) {
        return true;
    }
    let (left, right) = (&**x as &dyn Any, &**y as &dyn Any);
    if let (Some(a), Some(b)) = (integer_scalar_value(left), integer_scalar_value(right)) {
        return a == b;
    }
    false
}

/// Source `definitely_equal_shape`.
pub fn definitely_equal_shape(s1: &[CoreIrValue], s2: &[CoreIrValue]) -> bool {
    s1.len() == s2.len()
        && s1
            .iter()
            .zip(s2.iter())
            .all(|(a, b)| definitely_equal(a, b))
}

/// Source `definitely_equal_one_of_dim`.
pub fn definitely_equal_one_of_dim(d1: &CoreIrValue, dlist: &[CoreIrValue]) -> bool {
    dlist.iter().any(|d| definitely_equal(d1, d))
}

/// Source `is_constant_dim` for opaque values: an integer scalar is constant.
fn is_constant_dim_value(value: &CoreIrValue) -> bool {
    integer_scalar_value(&**value as &dyn Any).is_some()
}

/// Source `is_constant_shape`.
pub fn is_constant_shape(s: &[CoreIrValue]) -> bool {
    s.iter().all(is_constant_dim_value)
}

/// Source `is_empty_shape`.
pub fn is_empty_shape(s: &[CoreIrValue]) -> bool {
    s.iter().any(|d| {
        integer_scalar_value(&**d as &dyn Any)
            .is_some_and(|value| value == BigInt::from(0))
    })
}

/// Python tuple repr for a shape.
fn shape_tuple_repr(shape: &[BigInt]) -> String {
    let items: Vec<String> = shape.iter().map(ToString::to_string).collect();
    format!("({})", items.join(", "))
}

/// Source `divide_shape_sizes` for constant shapes.
pub fn divide_shape_sizes(s1: &[BigInt], s2: &[BigInt]) -> Result<BigInt, SourceError> {
    let sz1 = s1.iter().product::<BigInt>();
    let sz2 = s2.iter().product::<BigInt>();
    if sz1 == sz2 {
        // Takes care of both sizes being zero.
        return Ok(BigInt::from(1));
    }
    if sz2 == BigInt::from(0) {
        // Python `divmod` by zero for a non-zero numerator.
        return Err(SourceError::new(
            SourceErrorClass::ZeroDivisionError,
            "integer division or modulo by zero",
        ));
    }
    let (q, r) = (sz1.clone() / sz2.clone(), sz1 % sz2);
    if r != BigInt::from(0) {
        return Err(SourceError::new(
            SourceErrorClass::InconclusiveDimensionOperation,
            format!(
                "Cannot divide evenly the sizes of shapes {} and {}. The remainder {r} should be 0.",
                shape_tuple_repr(s1),
                shape_tuple_repr(s2)
            ),
        ));
    }
    Ok(q)
}

/// Source `dilate_dim`: `max(0, 1 + dilation * (d - 1))`.
pub fn dilate_dim(d: &BigInt, dilation: &BigInt) -> BigInt {
    if dilation == &BigInt::from(1) {
        return d.clone();
    }
    max_dim(
        &(BigInt::from(1) + dilation * (d - BigInt::from(1))),
        &BigInt::from(0),
    )
}

/// Source `stride_dim`: `max(0, (d - window_size) // window_stride + 1)`.
pub fn stride_dim(d: &BigInt, window_size: &BigInt, window_stride: &BigInt) -> BigInt {
    let numerator = d - window_size;
    let quotient = floor_div(&numerator, window_stride);
    max_dim(&(quotient + BigInt::from(1)), &BigInt::from(0))
}

/// Python floor division (`//`) for integers.
fn floor_div(a: &BigInt, b: &BigInt) -> BigInt {
    let q = a / b;
    let r = a % b;
    if r != BigInt::from(0) && ((r < BigInt::from(0)) != (b < &BigInt::from(0))) {
        q - BigInt::from(1)
    } else {
        q
    }
}

/// Source `dim_value_dtype`.
pub fn dim_value_dtype(config: &crate::_src::dtypes::DtypeConfig) -> crate::_src::dtypes::DType {
    crate::_src::dtypes::default_int_dtype(config)
}

/// Source `dim_value_aval`.
pub fn dim_value_aval(config: &crate::_src::dtypes::DtypeConfig) -> ShapedArray {
    ShapedArray::new(Vec::new(), dim_value_dtype(config), true)
}

/// Source `dim_constant`.
pub fn dim_constant(ct: &BigInt, config: &crate::_src::dtypes::DtypeConfig) -> CoreIrValue {
    match dim_value_dtype(config) {
        crate::_src::dtypes::DType::Int32 => {
            Arc::new(i32::try_from(ct.clone()).expect("dimension fits in int32")) as CoreIrValue
        }
        _ => Arc::new(i64::try_from(ct.clone()).expect("dimension fits in int64")) as CoreIrValue,
    }
}

// ---------------------------------------------------------------------------
// Jaxpr well-formedness checking
// ---------------------------------------------------------------------------

/// Source `typematch`; `no_dtype_check` mirrors the keyword argument.
pub fn typematch(t1: &AbstractValueRef, t2: &AbstractValueRef, no_dtype_check: bool) -> bool {
    if t1.ptr_eq(t2) {
        return true;
    }
    // `typematch` ignores weak_type, so compare normalized, weak-stripped avals.
    let first = t1.normalize().strip_weak_type();
    let second = t2.normalize().strip_weak_type();
    if first.ptr_eq(&second) {
        return true;
    }
    if let (Some((left_inner, left_space)), Some((right_inner, right_space))) =
        (first.ref_parts(), second.ref_parts())
    {
        // Source: inner typematch plus memory-space compatibility.
        return typematch(&left_inner, &right_inner, no_dtype_check)
            && match (left_space, right_space) {
                (None, _) | (_, None) => true,
                (Some(left), Some(right)) => left == right,
            };
    }
    if let (Some(left), Some(right)) = (first.comparison(), second.comparison()) {
        return shaped_match(&left, &right, no_dtype_check);
    }
    let (Ok(left), Ok(right)) = (first.str_short(true, false), second.str_short(true, false))
    else {
        return false;
    };
    if no_dtype_check {
        fn shape(text: &str) -> Option<&str> {
            text.find('[').map(|index| &text[index..])
        }
        if let (Some(lshape), Some(rshape)) = (shape(&left), shape(&right)) {
            return lshape == rshape;
        }
    }
    left == right
}

/// Source `cmp_shape_shd_mat_memsp` plus the optional dtype check.
///
/// Sharding equality needs mesh details that only the unported sharding layer
/// provides: like the source rule for empty meshes, a sharding is ignored when
/// either side has none, and otherwise compared by handle identity.
fn shaped_match(left: &AvalComparison, right: &AvalComparison, no_dtype_check: bool) -> bool {
    let same_handle = |a: &Option<CoreIrValue>, b: &Option<CoreIrValue>| match (a, b) {
        (None, None) => true,
        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
        _ => false,
    };
    let sharding_matches = |a: &Option<CoreIrValue>, b: &Option<CoreIrValue>| match (a, b) {
        (None, _) | (_, None) => true,
        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
    };
    (no_dtype_check || left.dtype == right.dtype)
        && left.shape == right.shape
        && left.memory_space == right.memory_space
        && same_handle(&left.manual_axis_type, &right.manual_axis_type)
        && same_handle(&left.layout, &right.layout)
        && sharding_matches(&left.sharding, &right.sharding)
}

/// Source `typecompat`.
pub fn typecompat(aval_ref: &AbstractValueRef, aval: &AbstractValueRef) -> bool {
    typematch(aval_ref, aval, false)
}

/// Source `typecheck`: whether `value` matches the abstract value `aval`.
///
/// Registered host types abstractify and compare; text and other
/// registered-to-error types do not match; provider-owned values that the port
/// cannot abstractify are accepted rather than guessed at.
pub fn typecheck(aval: &AbstractValueRef, value: &CoreIrValue) -> bool {
    // The source installs the host-type mappings at import time.
    crate::_src::abstract_arrays::ensure_registered();
    if has_pytype_aval_mapping(value) {
        return match typeof_value(value) {
            Ok(actual) => typecompat(aval, &actual),
            Err(_) => false,
        };
    }
    if let Some(actual) = (&**value as &dyn Any).downcast_ref::<AbstractValueRef>() {
        return typecompat(aval, actual);
    }
    true
}

/// Source `f"{effects}"` for the diagnostic text, sorted for determinism.
fn effects_repr(effects: &Effects) -> String {
    let mut items: Vec<String> = effects.iter().map(ToString::to_string).collect();
    items.sort();
    format!("{{{}}}", items.join(", "))
}

fn check_error(message: impl Into<String>) -> CheckError {
    CheckError {
        message: message.into(),
        eqn_index: None,
    }
}

struct CheckError {
    message: String,
    eqn_index: Option<usize>,
}

fn unpack_check_effects(value: &CoreIrValue) -> Result<Effects, SourceError> {
    if let Some(effects) = (&**value as &dyn Any).downcast_ref::<Effects>() {
        return Ok(effects.clone());
    }
    Ok(Effects::new())
}

fn unpack_check_avals(
    value: &CoreIrValue,
    multiple_results: bool,
) -> Result<Vec<AbstractValueRef>, SourceError> {
    if !multiple_results {
        let aval = (&**value as &dyn Any)
            .downcast_ref::<AbstractValueRef>()
            .cloned()
            .ok_or_else(|| {
                SourceError::new(
                    SourceErrorClass::JaxprTypeError,
                    "primitive abstract_eval must return an abstract value",
                )
            })?;
        return Ok(vec![aval]);
    }
    if let Some(tuple) = (&**value as &dyn Any).downcast_ref::<JaxprTuple>() {
        return tuple
            .items()
            .iter()
            .map(|item| {
                (&**item as &dyn Any)
                    .downcast_ref::<AbstractValueRef>()
                    .cloned()
                    .ok_or_else(|| {
                        SourceError::new(
                            SourceErrorClass::JaxprTypeError,
                            "primitive abstract_eval must return abstract values",
                        )
                    })
            })
            .collect();
    }
    Err(SourceError::new(
        SourceErrorClass::JaxprTypeError,
        "primitive abstract_eval must return a tuple iff multiple_results",
    ))
}

/// Source `check_eqn`.
pub fn check_eqn(
    prim: &PrimitiveRef,
    in_avals: &[AbstractValueRef],
    params: &JaxprParams,
) -> Result<(Vec<AbstractValueRef>, Effects), SourceError> {
    for jaxpr in jaxprs_in_params(params) {
        check_jaxpr(&jaxpr?)?;
    }
    let primitive = prim.as_primitive().ok_or_else(|| {
        SourceError::new(
            SourceErrorClass::JaxprTypeError,
            "cannot typecheck an equation whose primitive is provider-owned",
        )
    })?;
    let args: Vec<CoreIrValue> = in_avals
        .iter()
        .map(|aval| Arc::new(aval.clone()) as CoreIrValue)
        .collect();
    let result = primitive
        .abstract_eval(&args, params)
        .map_err(check_core_error)?;
    let pair = (&*result as &dyn Any)
        .downcast_ref::<JaxprTuple>()
        .ok_or_else(|| {
            SourceError::new(
                SourceErrorClass::JaxprTypeError,
                "primitive abstract_eval must return an (out_aval, effects) pair",
            )
        })?;
    let items = pair.items();
    if items.len() != 2 {
        return Err(SourceError::new(
            SourceErrorClass::JaxprTypeError,
            "primitive abstract_eval pair must contain exactly 2 elements",
        ));
    }
    let out_avals = unpack_check_avals(&items[0], primitive.multiple_results())?;
    let effects = unpack_check_effects(&items[1])?;
    Ok((out_avals, effects))
}

fn check_core_error(error: CoreIrError) -> SourceError {
    match error {
        CoreIrError::Source(source) => source,
        other => SourceError::new(
            other
                .source_class()
                .unwrap_or(SourceErrorClass::RuntimeError),
            other.to_string(),
        ),
    }
}

fn check_literal_repr(literal: &Literal) -> String {
    scalar_literal_repr(&literal.val())
}

/// Source `_check_jaxpr`'s `read`.
fn check_read(
    atom: &Atom,
    env: &HashMap<usize, Atom>,
    context: &JaxprPpContext,
) -> Result<Atom, CheckError> {
    match atom {
        Atom::Var(var) => {
            let Some(bound) = env.get(&var.allocation_id()) else {
                let name = var
                    .pretty_print(context, true)
                    .unwrap_or_else(|_| "?".to_owned());
                return Err(check_error(format!("Variable '{name}' not defined")));
            };
            Ok(bound.clone())
        }
        Atom::Literal(literal) => {
            if !typecheck(&literal.aval(), &literal.val()) {
                let aval = pp_aval(&literal.aval()).unwrap_or_else(|_| "?".to_owned());
                return Err(check_error(format!(
                    "Literal value {} does not match its type annotation {aval}",
                    check_literal_repr(literal)
                )));
            }
            Ok(atom.clone())
        }
    }
}

/// Source `_check_jaxpr`'s `write`.
fn check_write(
    var: &Var,
    aval: &AbstractValueRef,
    env: &mut HashMap<usize, Atom>,
    context: &JaxprPpContext,
) -> Result<(), CheckError> {
    let name = var
        .pretty_print(context, true)
        .unwrap_or_else(|_| "?".to_owned());
    if env.contains_key(&var.allocation_id()) {
        return Err(check_error(format!("Variable '{name}' already bound")));
    }
    if !typematch(&var.aval(), aval, false) {
        let computed = pp_aval(aval).unwrap_or_else(|_| "?".to_owned());
        let binder = pp_aval(&var.aval()).unwrap_or_else(|_| "?".to_owned());
        return Err(check_error(format!(
            "Value for variable '{name}' inconsistently typed as {computed} for let-binder of type {binder}"
        )));
    }
    if !var.is_drop_var() {
        env.insert(var.allocation_id(), Atom::Var(var.clone()));
    }
    Ok(())
}

/// Source `check_jaxpr`.
pub fn check_jaxpr(jaxpr: &Jaxpr) -> Result<(), SourceError> {
    let context = JaxprPpContext::new(Some(dropvars(jaxpr)));
    let settings = JaxprPpSettings::default();
    // Build variable names exactly as the printed jaxpr would.
    let _ = pp_jaxpr(jaxpr, &context, &settings);
    match check_jaxpr_inner(jaxpr, &context, &settings) {
        Ok(()) => Ok(()),
        Err(error) => {
            let (lo, hi) = match error.eqn_index {
                Some(index) => (index.saturating_sub(10), index + 10),
                None => (0, 20),
            };
            let jaxpr_str = pp_jaxpr_eqn_range(jaxpr, lo, hi, &context, &settings)
                .map(|doc| doc.to_string())
                .unwrap_or_default();
            Err(SourceError::new(
                SourceErrorClass::JaxprTypeError,
                format!("{}\n\nwhile checking jaxpr:\n\n{jaxpr_str}", error.message),
            ))
        }
    }
}

fn check_jaxpr_inner(
    jaxpr: &Jaxpr,
    context: &JaxprPpContext,
    settings: &JaxprPpSettings,
) -> Result<(), CheckError> {
    let mut env: HashMap<usize, Atom> = HashMap::new();

    let constvars = jaxpr
        .constvars()
        .read()
        .expect("Jaxpr constvars lock poisoned")
        .clone();
    let invars = jaxpr
        .invars()
        .read()
        .expect("Jaxpr invars lock poisoned")
        .clone();
    let input_var_ids: HashSet<usize> = constvars
        .iter()
        .chain(invars.iter())
        .map(Var::allocation_id)
        .collect();
    for var in constvars.iter().chain(invars.iter()) {
        check_write(var, &var.aval(), &mut env, context)?;
    }

    let eqns = jaxpr
        .eqns()
        .read()
        .expect("Jaxpr eqns lock poisoned")
        .clone();
    for (eqn_index, eqn) in eqns.iter().enumerate() {
        let result = (|| -> Result<(), CheckError> {
            let eqn_invars = eqn
                .invars()
                .read()
                .expect("eqn invars lock poisoned")
                .clone();
            let mut in_avals = Vec::with_capacity(eqn_invars.len());
            for atom in &eqn_invars {
                in_avals.push(check_read(atom, &env, context)?.aval());
            }
            let (out_avals, inferred) = check_eqn(&eqn.primitive(), &in_avals, &eqn.params())
                .map_err(|error| check_error(error.to_string()))?;
            let eqn_effects = eqn.effects();
            let inferred = resolve_input_effects(&inferred, &eqn_invars);
            if *eqn_effects != inferred {
                return Err(check_error(format!(
                    "Inferred effects do not match equation effects. Equation effects: {}. Inferred effects: {}",
                    effects_repr(&eqn_effects),
                    effects_repr(&inferred)
                )));
            }
            let jaxpr_effects = jaxpr.effects();
            for effect in eqn_effects.iter() {
                if let Some(input_effect) = effect.as_effect().jaxpr_input_effect_var()
                    && !input_var_ids.contains(&input_effect.input().allocation_id())
                {
                    return Err(check_error(
                        "Invalid `JaxprInputEffect`: must correspond to a jaxpr invar",
                    ));
                }
                if !jaxpr_effects.contains(effect.clone()) {
                    if effect.as_effect().jaxpr_input_atom_effect().is_some() {
                        return Err(check_error(format!(
                            "Invalid `JaxprInputEffect`: must be present in jaxpr. {effect} is not in {}.",
                            effects_repr(&jaxpr_effects)
                        )));
                    }
                    return Err(check_error(format!(
                        "Equation effect not present in jaxpr effects. Equation effect: {effect}. Jaxpr effects: {}",
                        effects_repr(&jaxpr_effects)
                    )));
                }
            }
            let outvars = eqn
                .outvars()
                .read()
                .expect("eqn outvars lock poisoned")
                .clone();
            if outvars.len() != out_avals.len() {
                return Err(check_error(format!(
                    "Equation has {} outvars but {} inferred output types",
                    outvars.len(),
                    out_avals.len()
                )));
            }
            for (var, aval) in outvars.iter().zip(out_avals.iter()) {
                check_write(var, aval, &mut env, context)?;
            }
            Ok(())
        })();
        if let Err(error) = result {
            let doc = pp_eqn(eqn, context, settings)
                .map(|doc| {
                    pp::format_doc(
                        &pp::nest(2, doc),
                        80,
                        false,
                        pp::OutputFormat::Text,
                        false,
                        " # ",
                        None,
                    )
                })
                .unwrap_or_default();
            let source = eqn_source_info(eqn)
                .map(|info| info.name_stack().to_string())
                .unwrap_or_else(|| "unknown".to_owned());
            return Err(CheckError {
                message: format!(
                    "{}\n\nin equation:\n\n{doc}\n\nfrom source: {source}",
                    error.message
                ),
                eqn_index: Some(eqn_index),
            });
        }
    }

    let outvars = jaxpr
        .outvars()
        .read()
        .expect("Jaxpr outvars lock poisoned")
        .clone();
    for atom in &outvars {
        check_read(atom, &env, context)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Token and future avals
// ---------------------------------------------------------------------------

/// Source `AbstractToken`.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct AbstractToken;

impl AbstractValue for AbstractToken {
    fn concrete_type_id(&self) -> Option<TypeId> {
        Some(TypeId::of::<AbstractToken>())
    }

    fn str_short(
        &self,
        _short_dtypes: bool,
        _mesh_axis_types: bool,
    ) -> Result<String, SourceError> {
        Ok("Tok".to_owned())
    }

    fn source_repr(&self) -> Result<String, SourceError> {
        Ok("Tok".to_owned())
    }

    fn to_tangent_aval(&self) -> Result<AbstractValueRef, CoreIrError> {
        Ok(self.token_ref())
    }

    fn to_ct_aval(&self) -> Result<AbstractValueRef, CoreIrError> {
        Ok(self.token_ref())
    }
}

impl AbstractToken {
    /// The shared `abstract_token` handle for this aval.
    pub fn token_ref(&self) -> AbstractValueRef {
        abstract_token()
    }
}

static ABSTRACT_TOKEN: OnceLock<AbstractValueRef> = OnceLock::new();

/// Source `abstract_token`: one process-wide `AbstractToken` instance.
pub fn abstract_token() -> AbstractValueRef {
    ABSTRACT_TOKEN
        .get_or_init(|| AbstractValueRef::new(AbstractToken))
        .clone()
}

/// Source `get_token_aval`: the singleton shaped aval used when a token needs a
/// concrete shape/dtype.
pub fn get_token_aval() -> ShapedArray {
    ShapedArray::new(vec![BigInt::from(0)], DType::Bool, false)
}

/// Callback bound by `AbstractFuture.done`.
pub type FutureDoneFn = Arc<dyn Fn(&CoreIrValue) -> Result<CoreIrValue, SourceError> + Send + Sync>;

/// Source `AbstractFuture`.
#[derive(Clone)]
pub struct AbstractFuture {
    inner_aval: AbstractValueRef,
    done_fun: FutureDoneFn,
}

impl AbstractFuture {
    pub fn new(inner_aval: AbstractValueRef, done_fun: FutureDoneFn) -> Self {
        Self {
            inner_aval,
            done_fun,
        }
    }

    pub fn inner_aval(&self) -> &AbstractValueRef {
        &self.inner_aval
    }

    pub fn done_fun(&self) -> &FutureDoneFn {
        &self.done_fun
    }

    /// Source `update`: unspecified components keep their current value.
    pub fn update(
        &self,
        inner_aval: Option<AbstractValueRef>,
        done_fun: Option<FutureDoneFn>,
    ) -> Self {
        Self {
            inner_aval: inner_aval.unwrap_or_else(|| self.inner_aval.clone()),
            done_fun: done_fun.unwrap_or_else(|| Arc::clone(&self.done_fun)),
        }
    }

    /// Source `done(tracer)`: invoke the stored callback.
    pub fn done(&self, tracer: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
        (self.done_fun)(tracer)
    }

    fn inner_str(&self) -> Result<String, SourceError> {
        self.inner_aval.str_short(true, false)
    }
}

impl fmt::Debug for AbstractFuture {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AbstractFuture")
            .field("inner_aval", &self.inner_str())
            .finish()
    }
}

impl PartialEq for AbstractFuture {
    /// Source `__eq__`: compare the inner avals (textual structural form here).
    fn eq(&self, other: &Self) -> bool {
        self.inner_aval.ptr_eq(&other.inner_aval)
            || matches!(
                (self.inner_str(), other.inner_str()),
                (Ok(left), Ok(right)) if left == right
            )
    }
}

impl Eq for AbstractFuture {}

impl Hash for AbstractFuture {
    fn hash<H: Hasher>(&self, state: &mut H) {
        match self.inner_str() {
            Ok(text) => text.hash(state),
            Err(_) => (self.inner_aval.allocation_id()).hash(state),
        }
    }
}

impl AbstractValue for AbstractFuture {
    fn concrete_type_id(&self) -> Option<TypeId> {
        Some(TypeId::of::<AbstractFuture>())
    }

    fn str_short(
        &self,
        _short_dtypes: bool,
        _mesh_axis_types: bool,
    ) -> Result<String, SourceError> {
        Ok(format!("AbstractFuture{{{}}}", self.inner_str()?))
    }

    fn source_repr(&self) -> Result<String, SourceError> {
        self.str_short(true, false)
    }

    fn update(&self, kwargs: &[(String, CoreIrValue)]) -> Result<AbstractValueRef, CoreIrError> {
        let mut inner = None;
        let mut done = None;
        for (key, value) in kwargs {
            match key.as_str() {
                "inner_aval" => {
                    inner = (&**value as &dyn Any)
                        .downcast_ref::<AbstractValueRef>()
                        .cloned();
                }
                "done_fun" => {
                    done = (&**value as &dyn Any)
                        .downcast_ref::<FutureDoneFn>()
                        .cloned();
                }
                other => {
                    return Err(CoreIrError::ValueError {
                        message: format!("unexpected AbstractFuture update keyword {other}"),
                    });
                }
            }
        }
        Ok(AbstractValueRef::new(self.update(inner, done)))
    }
}

/// Source `primal_dtype_to_tangent_dtype`: extended dtypes keep their tangent
/// rule; non-inexact dtypes map to `float0`; floating dtypes stay unchanged.
pub fn primal_dtype_to_tangent_dtype(dtype: &DynDType) -> DynDType {
    match dtype {
        DynDType::Extended(extended) => DynDType::Builtin(extended.rules.tangent_dtype),
        DynDType::Builtin(dtype) => {
            if is_inexact(*dtype) {
                DynDType::Builtin(*dtype)
            } else {
                DynDType::Builtin(DType::Float0)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Host-type abstractification registry and `typeof`
// ---------------------------------------------------------------------------

/// Callable that abstractifies one host value.
pub type PyTypeAvalFn =
    Arc<dyn Fn(&CoreIrValue) -> Result<AbstractValueRef, SourceError> + Send + Sync>;

struct PyTypeAvalEntry {
    type_name: String,
    aval_fn: PyTypeAvalFn,
}

static PYTYPE_AVAL_MAPPINGS: OnceLock<RwLock<HashMap<TypeId, PyTypeAvalEntry>>> = OnceLock::new();
static LITERALABLE_TYPES: OnceLock<RwLock<HashSet<TypeId>>> = OnceLock::new();
static LITERALABLE_SCALAR_TYPES: OnceLock<RwLock<HashSet<TypeId>>> = OnceLock::new();

fn pytype_aval_mappings() -> &'static RwLock<HashMap<TypeId, PyTypeAvalEntry>> {
    PYTYPE_AVAL_MAPPINGS.get_or_init(|| RwLock::new(HashMap::new()))
}

fn literalable_types() -> &'static RwLock<HashSet<TypeId>> {
    LITERALABLE_TYPES.get_or_init(|| RwLock::new(HashSet::new()))
}

fn literalable_scalar_types() -> &'static RwLock<HashSet<TypeId>> {
    LITERALABLE_SCALAR_TYPES.get_or_init(|| RwLock::new(HashSet::new()))
}

/// Source `pytype_aval_mappings[typ] = fn`.
pub fn register_pytype_aval_mapping<T: 'static>(
    type_name: impl Into<String>,
    aval_fn: PyTypeAvalFn,
) {
    pytype_aval_mappings()
        .write()
        .expect("pytype_aval_mappings lock poisoned")
        .insert(
            TypeId::of::<T>(),
            PyTypeAvalEntry {
                type_name: type_name.into(),
                aval_fn,
            },
        );
}

/// Look up one registered mapping, if any.
pub fn get_pytype_aval_mapping(type_id: TypeId) -> Option<PyTypeAvalFn> {
    pytype_aval_mappings()
        .read()
        .expect("pytype_aval_mappings lock poisoned")
        .get(&type_id)
        .map(|entry| Arc::clone(&entry.aval_fn))
}

/// Whether a value's concrete type has a registered abstractification mapping.
pub fn has_pytype_aval_mapping(value: &CoreIrValue) -> bool {
    let type_id = (&**value as &dyn Any).type_id();
    pytype_aval_mappings()
        .read()
        .expect("pytype_aval_mappings lock poisoned")
        .contains_key(&type_id)
}

/// Source `literalable_types.add(t)`.
pub fn register_literalable_type<T: 'static>() {
    literalable_types()
        .write()
        .expect("literalable_types lock poisoned")
        .insert(TypeId::of::<T>());
}

/// Source `literalable_scalar_types.add(t)`.
pub fn register_literalable_scalar_type<T: 'static>() {
    literalable_scalar_types()
        .write()
        .expect("literalable_scalar_types lock poisoned")
        .insert(TypeId::of::<T>());
}

/// Source `typeof`: the abstract value of one host value.
///
/// The port keys the registry by Rust `TypeId` instead of Python `__mro__`
/// ordering, and unknown types report `?` where Python prints the type object.
pub fn typeof_value(value: &CoreIrValue) -> Result<AbstractValueRef, SourceError> {
    // The source installs the host-type mappings at import time.
    crate::_src::abstract_arrays::ensure_registered();
    let type_id = (&**value as &dyn Any).type_id();
    if let Some(aval_fn) = get_pytype_aval_mapping(type_id) {
        return aval_fn(value);
    }
    if let Some(aval) = (&**value as &dyn Any).downcast_ref::<AbstractValueRef>() {
        return Ok(aval.clone());
    }
    let (repr, type_name) = pytype_aval_mappings()
        .read()
        .expect("pytype_aval_mappings lock poisoned")
        .get(&type_id)
        .map(|entry| (value_source_repr(value), entry.type_name.clone()))
        .unwrap_or_else(|| (value_source_repr(value), "?".to_owned()));
    Err(SourceError::new(
        SourceErrorClass::TypeError,
        format!("Argument '{repr}' of type '{type_name}' is not a valid JAX type"),
    ))
}

/// Source `shaped_abstractify` for values represented by the Rust host-value
/// registry. Duck-typed foreign arrays remain an explicit provider boundary.
pub fn shaped_abstractify(value: &CoreIrValue) -> Result<AbstractValueRef, SourceError> {
    typeof_value(value)
}

/// Source `check_scalar_conversion` for an abstract array shape.
pub fn check_scalar_conversion(shape: &[BigInt]) -> Result<(), SourceError> {
    if shape.is_empty() {
        Ok(())
    } else {
        Err(SourceError::new(
            SourceErrorClass::TypeError,
            format!(
                "Only scalar arrays can be converted to Python scalars; got ndim={}",
                shape.len()
            ),
        ))
    }
}

/// Source `check_integer_conversion` for a scalar integer array.
pub fn check_integer_conversion(shape: &[BigInt], dtype: DType) -> Result<(), SourceError> {
    if shape.is_empty()
        && matches!(
            dtype.kind(),
            crate::_src::dtypes::DTypeKind::SignedInteger
                | crate::_src::dtypes::DTypeKind::UnsignedInteger
        )
    {
        Ok(())
    } else {
        Err(SourceError::new(
            SourceErrorClass::TypeError,
            "Only integer scalar arrays can be converted to a scalar index.",
        ))
    }
}

/// Source `check_bool_conversion` for a concrete array element count.
pub fn check_bool_conversion(size: &BigInt) -> Result<(), SourceError> {
    if size == &BigInt::from(0) {
        Err(SourceError::new(
            SourceErrorClass::ValueError,
            "The truth value of an empty array is ambiguous. Use `array.size > 0` to check that an array is not empty.",
        ))
    } else if size > &BigInt::from(1) {
        Err(SourceError::new(
            SourceErrorClass::ValueError,
            "The truth value of an array with more than one element is ambiguous. Use a.any() or a.all()",
        ))
    } else {
        Ok(())
    }
}

/// Source `dimension_as_value` for the constant-dimension path.
pub fn dimension_as_value(dimension: &BigInt) -> BigInt {
    dimension.clone()
}

/// Source `is_literalable`.
///
/// Python's `np.ndim` check has no port equivalent, so registered non-scalar
/// types are treated as literalable only when the value is a host scalar.
pub fn is_literalable(value: &CoreIrValue) -> bool {
    crate::_src::abstract_arrays::ensure_registered();
    let type_id = (&**value as &dyn Any).type_id();
    if literalable_scalar_types()
        .read()
        .expect("literalable_scalar_types lock poisoned")
        .contains(&type_id)
    {
        return true;
    }
    literalable_types()
        .read()
        .expect("literalable_types lock poisoned")
        .contains(&type_id)
        && is_host_scalar(value)
}

/// Source `valid_jaxtype`.
pub fn valid_jaxtype(value: &CoreIrValue) -> bool {
    match typeof_value(value) {
        Ok(aval) => !matches!(
            aval.str_short(true, false).ok().as_deref(),
            Some(text) if text.starts_with("str")
        ),
        Err(_) => false,
    }
}

fn is_host_scalar(value: &CoreIrValue) -> bool {
    let any = &**value as &dyn Any;
    any.downcast_ref::<crate::_src::ndarray_host::NdArrayValue>()
        .is_some_and(|array| array.ndim() == 0)
        || any
            .downcast_ref::<crate::_src::literals::TypedNdArray>()
            .is_some_and(|array| array.aval().ndim() == 0)
        || any.is::<bool>()
        || any.is::<i64>()
        || any.is::<i32>()
        || any.is::<u64>()
        || any.is::<usize>()
        || any.is::<f64>()
        || any.is::<BigInt>()
        || any.is::<String>()
}

/// Source Python `repr` for host values used in diagnostics.
pub fn value_source_repr(value: &CoreIrValue) -> String {
    let any = &**value as &dyn Any;
    if let Some(aval) = any.downcast_ref::<AbstractValueRef>() {
        return aval
            .source_repr()
            .unwrap_or_else(|_| "<unavailable>".to_owned());
    }
    if let Some(text) = any.downcast_ref::<String>() {
        return text.clone();
    }
    if let Some(flag) = any.downcast_ref::<bool>() {
        return if *flag { "True" } else { "False" }.to_owned();
    }
    if let Some(number) = any.downcast_ref::<i64>() {
        return number.to_string();
    }
    if let Some(number) = any.downcast_ref::<i32>() {
        return number.to_string();
    }
    if let Some(number) = any.downcast_ref::<u64>() {
        return number.to_string();
    }
    if let Some(number) = any.downcast_ref::<usize>() {
        return number.to_string();
    }
    if let Some(number) = any.downcast_ref::<f64>() {
        return number.to_string();
    }
    if let Some(number) = any.downcast_ref::<BigInt>() {
        return number.to_string();
    }
    if let Some(value) = any.downcast_ref::<RustTreeAuxValue>() {
        return value.repr_str();
    }
    "<value>".to_owned()
}

/// Source `ShapeDtypeStruct`: static array metadata used by shape inference.
///
/// The source validates `None` shape entries, `Sharding`/`Format` instances and
/// `ManualAxisType` values against their Python classes; the port stores those
/// as provider handles, so class validation is the caller's typed contract.
/// Reassignment is rejected at compile time (private fields, no setters).
#[derive(Clone, Debug)]
pub struct ShapeDtypeStruct {
    shape: Vec<BigInt>,
    dtype: DynDType,
    sharding: Option<CoreIrValue>,
    layout: Option<CoreIrValue>,
    weak_type: bool,
    manual_axis_type: Option<CoreIrValue>,
    is_ref: bool,
    memory_space: Option<MemorySpace>,
}

impl ShapeDtypeStruct {
    /// Source `ShapeDtypeStruct(...)`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        shape: Vec<BigInt>,
        dtype: Option<DynDType>,
        sharding: Option<CoreIrValue>,
        weak_type: bool,
        manual_axis_type: Option<CoreIrValue>,
        is_ref: bool,
        memory_space: Option<MemorySpace>,
        layout: Option<CoreIrValue>,
    ) -> Result<Self, SourceError> {
        let Some(dtype) = dtype else {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                "ShapeDtypeStruct: dtype must be specified.",
            ));
        };
        Ok(Self {
            shape,
            dtype,
            sharding,
            layout,
            weak_type,
            manual_axis_type,
            is_ref,
            memory_space,
        })
    }

    pub fn shape(&self) -> &[BigInt] {
        &self.shape
    }

    pub fn dtype(&self) -> &DynDType {
        &self.dtype
    }

    pub fn sharding(&self) -> Option<&CoreIrValue> {
        self.sharding.as_ref()
    }

    /// Source `_dll` (the device-local layout handle).
    pub fn layout(&self) -> Option<&CoreIrValue> {
        self.layout.as_ref()
    }

    pub fn weak_type(&self) -> bool {
        self.weak_type
    }

    pub fn manual_axis_type(&self) -> Option<&CoreIrValue> {
        self.manual_axis_type.as_ref()
    }

    pub fn is_ref(&self) -> bool {
        self.is_ref
    }

    pub fn memory_space(&self) -> Option<MemorySpace> {
        self.memory_space
    }

    /// Source `size`.
    pub fn size(&self) -> BigInt {
        self.shape.iter().product()
    }

    /// Source `ndim`.
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    /// Source `__len__`.
    pub fn len(&self) -> Result<BigInt, SourceError> {
        self.shape
            .first()
            .cloned()
            .ok_or_else(|| SourceError::new(SourceErrorClass::TypeError, "len() of unsized object"))
    }

    pub fn is_empty(&self) -> bool {
        self.shape.is_empty()
    }

    /// Source `format`; `Format` is not ported.
    pub fn format_error(&self) -> CoreIrError {
        CoreIrError::UnsupportedProvider {
            operation: "jax.sharding.Format",
        }
    }

    /// Source `like`; shaped abstractification needs the tracing/host layers.
    pub fn like_error(&self) -> CoreIrError {
        CoreIrError::UnsupportedProvider {
            operation: "shaped_abstractify",
        }
    }

    /// Source `__repr__`/`__str__`.
    pub fn repr(&self) -> String {
        let sharding = if self.sharding.is_some() {
            ", sharding=<provider>".to_owned()
        } else {
            String::new()
        };
        let layout = if self.layout.is_some() {
            ", format=<provider>".to_owned()
        } else {
            String::new()
        };
        let weak = if self.weak_type {
            ", weak_type=True".to_owned()
        } else {
            String::new()
        };
        let mat = if self.manual_axis_type.is_some() {
            ", manual_axis_type=<provider>".to_owned()
        } else {
            String::new()
        };
        let is_ref = if self.is_ref {
            ", is_ref=True".to_owned()
        } else {
            String::new()
        };
        let dtype = match &self.dtype {
            DynDType::Builtin(dtype) => dtype.name().to_owned(),
            DynDType::Extended(extended) => extended.name.clone(),
        };
        format!(
            "ShapeDtypeStruct(shape={}, dtype={dtype}{sharding}{layout}{weak}{mat}{is_ref})",
            python_tuple_of_bigints(&self.shape)
        )
    }
}

fn python_tuple_of_bigints(values: &[BigInt]) -> String {
    match values {
        [] => "()".to_owned(),
        [single] => format!("({single},)"),
        values => format!(
            "({})",
            values
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

impl fmt::Display for ShapeDtypeStruct {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.repr())
    }
}

impl PartialEq for ShapeDtypeStruct {
    fn eq(&self, other: &Self) -> bool {
        let same = |a: &Option<CoreIrValue>, b: &Option<CoreIrValue>| match (a, b) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        };
        self.shape == other.shape
            && self.dtype == other.dtype
            && same(&self.sharding, &other.sharding)
            && same(&self.layout, &other.layout)
            && self.weak_type == other.weak_type
            && same(&self.manual_axis_type, &other.manual_axis_type)
            && self.is_ref == other.is_ref
    }
}

impl Eq for ShapeDtypeStruct {}

impl Hash for ShapeDtypeStruct {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.shape.hash(state);
        self.dtype.hash(state);
        for value in [&self.sharding, &self.layout, &self.manual_axis_type]
            .into_iter()
            .flatten()
        {
            (Arc::as_ptr(value) as *const () as usize).hash(state);
        }
        self.weak_type.hash(state);
        self.is_ref.hash(state);
    }
}

// ---------------------------------------------------------------------------
// Ref values (source `Ref`, `ArrayRefImpl`, ref primitives)
// ---------------------------------------------------------------------------

/// Source `RefMeta.__instancecheck__` support: a value is a ref when it is a
/// `Ref` or its aval is an `AbstractRef`.
pub fn is_ref_like(value: &CoreIrValue, aval: &AbstractValueRef) -> bool {
    (&**value as &dyn Any).is::<Ref>() || aval.ref_parts().is_some()
}

/// Source `ArrayRefImpl`: a low-level ref buffer.
#[derive(Clone, Debug)]
pub struct ArrayRefImpl {
    aval: AbstractValueRef,
    buffer: CoreIrValue,
}

impl ArrayRefImpl {
    /// Source `ArrayRefImpl.__init__` (validates a shaped inner aval).
    pub fn new(aval: AbstractValueRef, buffer: CoreIrValue) -> Result<Self, SourceError> {
        let shaped = aval
            .ref_parts()
            .and_then(|(inner, _)| inner.comparison().map(|_| inner))
            .is_some();
        if !shaped {
            return Err(SourceError::new(
                SourceErrorClass::AssertionError,
                "ArrayRefImpl requires a Ref aval with a shaped inner aval",
            ));
        }
        Ok(Self { aval, buffer })
    }

    pub fn aval(&self) -> &AbstractValueRef {
        &self.aval
    }

    pub fn buffer(&self) -> &CoreIrValue {
        &self.buffer
    }
}

/// Source `Ref._refs`: provider-owned high refs or a low-level buffer.
#[derive(Clone, Debug)]
pub enum RefRefs {
    High(CoreIrValue),
    Low(ArrayRefImpl),
}

/// Source `Ref`: a mutable array reference value.
#[derive(Clone, Debug)]
pub struct Ref {
    aval: AbstractValueRef,
    refs: RefRefs,
}

impl Ref {
    /// Source `Ref.__init__` (asserts an `AbstractRef` aval).
    pub fn new(aval: AbstractValueRef, refs: RefRefs) -> Result<Self, SourceError> {
        if aval.ref_parts().is_none() {
            return Err(SourceError::new(
                SourceErrorClass::AssertionError,
                "Ref requires an AbstractRef aval",
            ));
        }
        Ok(Self { aval, refs })
    }

    pub fn aval(&self) -> &AbstractValueRef {
        &self.aval
    }

    pub fn refs(&self) -> &RefRefs {
        &self.refs
    }

    /// Source `shape`.
    pub fn shape(&self) -> Result<Vec<BigInt>, SourceError> {
        self.aval
            .ref_parts()
            .and_then(|(inner, _)| inner.comparison())
            .map(|comparison| comparison.shape)
            .ok_or_else(|| {
                SourceError::new(
                    SourceErrorClass::AttributeError,
                    format!("{} has no `shape`.", self.repr()),
                )
            })
    }

    /// Source `dtype`.
    pub fn dtype(&self) -> Result<DType, SourceError> {
        self.aval
            .ref_parts()
            .and_then(|(inner, _)| inner.comparison())
            .map(|comparison| comparison.dtype)
            .ok_or_else(|| {
                SourceError::new(
                    SourceErrorClass::AttributeError,
                    format!("{} has no `dtype`.", self.repr()),
                )
            })
    }

    /// Source `ndim`.
    pub fn ndim(&self) -> Result<usize, SourceError> {
        Ok(self.shape()?.len())
    }

    /// Source `size`.
    pub fn size(&self) -> Result<BigInt, SourceError> {
        Ok(self.shape()?.iter().product())
    }

    /// Source `__repr__`.
    pub fn repr(&self) -> String {
        if self.aval.is_high() {
            let refs = match &self.refs {
                RefRefs::High(value) => value_source_repr(value),
                RefRefs::Low(value) => value_source_repr(value.buffer()),
            };
            return format!("Ref({refs})");
        }
        let buffer = match &self.refs {
            RefRefs::Low(value) => value_source_repr(value.buffer()),
            RefRefs::High(value) => value_source_repr(value),
        };
        format!("Ref{}", buffer.get(5..).unwrap_or(&buffer))
    }

    /// Source `__getitem__`; needs the ref primitives and traces.
    pub fn getitem(&self, _idx: Option<&[CoreIrValue]>) -> Result<CoreIrValue, CoreIrError> {
        Err(CoreIrError::UnsupportedProvider {
            operation: "ref_get",
        })
    }

    /// Source `__setitem__`.
    pub fn setitem(
        &self,
        _idx: Option<&[CoreIrValue]>,
        _value: CoreIrValue,
    ) -> Result<(), CoreIrError> {
        Err(CoreIrError::UnsupportedProvider {
            operation: "ref_set",
        })
    }

    /// Source `addupdate`.
    pub fn addupdate(
        &self,
        _value: CoreIrValue,
        _idx: Option<&[CoreIrValue]>,
    ) -> Result<(), CoreIrError> {
        Err(CoreIrError::UnsupportedProvider {
            operation: "ref_addupdate",
        })
    }

    /// Source `__len__`.
    pub fn len(&self) -> Result<BigInt, CoreIrError> {
        self.shape()
            .map_err(CoreIrError::Source)?
            .first()
            .cloned()
            .ok_or_else(|| {
                CoreIrError::Source(SourceError::new(
                    SourceErrorClass::TypeError,
                    "len() of unsized object",
                ))
            })
    }

    /// Source `sharding` (low-jax refs only).
    pub fn sharding(&self) -> Result<CoreIrValue, CoreIrError> {
        match &self.refs {
            RefRefs::Low(_) => Err(CoreIrError::UnsupportedProvider {
                operation: "buffer.sharding",
            }),
            RefRefs::High(_) => Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::AttributeError,
                "high refs have no `sharding`",
            ))),
        }
    }

    /// Source `format`.
    pub fn format_error(&self) -> CoreIrError {
        CoreIrError::UnsupportedProvider {
            operation: "buffer.format",
        }
    }

    /// Source `committed`/`_committed`: refs are always committed.
    pub fn committed(&self) -> bool {
        true
    }

    /// Source `unsafe_buffer_pointer`.
    pub fn unsafe_buffer_pointer(&self) -> CoreIrError {
        CoreIrError::UnsupportedProvider {
            operation: "unsafe_buffer_pointer",
        }
    }

    /// Source `at` (returns the ref-aval indexer).
    pub fn at(&self) -> crate::_src::state::types::RefIndexer {
        let value = Arc::new(self.clone()) as CoreIrValue;
        let view = crate::_src::state::types::TransformedRef::new(
            crate::_src::state::types::RefTarget::Single(value),
            Vec::new(),
        )
        .expect("Ref values satisfy the single-ref contract");
        crate::_src::state::types::RefIndexer { ref_or_view: view }
    }
}

impl fmt::Display for Ref {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.repr())
    }
}

/// Source `pytype_aval_mappings[Ref]`.
pub fn register_ref_aval_mapping() {
    use std::sync::Once;
    static REGISTER: Once = Once::new();
    REGISTER.call_once(|| {
        register_pytype_aval_mapping::<Ref>(
            "Ref",
            Arc::new(|value: &CoreIrValue| {
                let reference = (&**value as &dyn Any)
                    .downcast_ref::<Ref>()
                    .ok_or_else(|| {
                        SourceError::new(
                            SourceErrorClass::TypeError,
                            "Ref abstractification received a different value type",
                        )
                    })?;
                Ok(reference.aval().clone())
            }),
        );
    });
}

/// Source `InternalMutableArrayEffect`.
#[derive(Debug)]
pub struct InternalMutableArrayEffect;

impl crate::_src::effects::Effect for InternalMutableArrayEffect {}

/// Source `internal_mutable_array_effect`.
pub fn internal_mutable_array_effect() -> crate::_src::effects::EffectValue {
    use crate::_src::effects::IntoEffectValue;
    InternalMutableArrayEffect.into_effect_value()
}

/// Source effect registrations for the internal mutable-array effect.
pub fn register_internal_mutable_array_effect() {
    use std::any::TypeId;
    use std::sync::Once;
    static REGISTER: Once = Once::new();
    REGISTER.call_once(|| {
        crate::_src::effects::control_flow_allowed_effects
            .add_type_id(TypeId::of::<InternalMutableArrayEffect>());
        crate::_src::effects::remat_allowed_effects
            .add_type_id(TypeId::of::<InternalMutableArrayEffect>());
        crate::_src::effects::custom_derivatives_allowed_effects
            .add_type_id(TypeId::of::<InternalMutableArrayEffect>());
    });
}

static REF_P: LazyLock<PrimitiveRef> = LazyLock::new(|| {
    let primitive = Primitive::new("new_ref");
    primitive.set_ref_primitive(true);
    primitive.set_ref_allocating(true);
    PrimitiveRef::new(primitive)
});
static EMPTY_REF_P: LazyLock<PrimitiveRef> = LazyLock::new(|| {
    let primitive = Primitive::new("empty_ref");
    primitive.set_ref_primitive(true);
    primitive.set_ref_allocating(true);
    PrimitiveRef::new(primitive)
});
static FREE_REF_P: LazyLock<PrimitiveRef> = LazyLock::new(|| {
    let primitive = Primitive::new("free_ref");
    primitive.set_multiple_results(true);
    primitive.set_ref_primitive(true);
    PrimitiveRef::new(primitive)
});
static FREEZE_P: LazyLock<PrimitiveRef> = LazyLock::new(|| {
    let primitive = Primitive::new("freeze");
    primitive.set_ref_primitive(true);
    PrimitiveRef::new(primitive)
});
static ACCUM_GRAD_IN_REF_P: LazyLock<PrimitiveRef> =
    LazyLock::new(|| PrimitiveRef::new(Primitive::new("accum_grad_in_ref")));

/// Source `ref_p`.
pub fn ref_p() -> &'static PrimitiveRef {
    &REF_P
}

/// Source `empty_ref_p`.
pub fn empty_ref_p() -> &'static PrimitiveRef {
    &EMPTY_REF_P
}

/// Source `free_ref_p`.
pub fn free_ref_p() -> &'static PrimitiveRef {
    &FREE_REF_P
}

/// Source `freeze_p`.
pub fn freeze_p() -> &'static PrimitiveRef {
    &FREEZE_P
}

/// Source `accum_grad_in_ref_p`.
pub fn accum_grad_in_ref_p() -> &'static PrimitiveRef {
    &ACCUM_GRAD_IN_REF_P
}

/// Source `_ref_abstract_eval`.
pub fn ref_abstract_eval(
    init_aval: &AbstractValueRef,
    memory_space: Option<MemorySpace>,
    kind: Option<CoreIrValue>,
    pin: bool,
) -> Result<(AbstractValueRef, Vec<crate::_src::effects::EffectValue>), SourceError> {
    let _ = pin;
    register_internal_mutable_array_effect();
    let mut aval = init_aval.clone();
    let mut memory_space = memory_space;
    if let Some(comparison) = aval.comparison() {
        if memory_space.is_none() && comparison.memory_space != MemorySpace::Device {
            memory_space = Some(comparison.memory_space);
        }
        let updated = ShapedArray::new_with(
            comparison.shape,
            comparison.dtype,
            false,
            comparison.sharding,
            comparison.manual_axis_type,
            MemorySpace::Device,
            comparison.layout,
        );
        aval = AbstractValueRef::new(updated);
    }
    let ref_aval = crate::_src::state::types::AbstractRef::new(aval, memory_space, kind)?;
    Ok((
        AbstractValueRef::new(ref_aval),
        vec![internal_mutable_array_effect()],
    ))
}

/// Source `_empty_ref_abstract_eval`.
pub fn empty_ref_abstract_eval(
    ty: &AbstractValueRef,
    memory_space: Option<MemorySpace>,
) -> Result<(AbstractValueRef, Vec<crate::_src::effects::EffectValue>), SourceError> {
    register_internal_mutable_array_effect();
    let mut ty = ty.clone();
    if let Some(comparison) = ty.comparison()
        && comparison.weak_type
    {
        ty = AbstractValueRef::new(ShapedArray::new_with(
            comparison.shape,
            comparison.dtype,
            false,
            comparison.sharding,
            comparison.manual_axis_type,
            comparison.memory_space,
            comparison.layout,
        ));
    }
    let ref_aval = crate::_src::state::types::AbstractRef::new(ty, memory_space, None)?;
    Ok((
        AbstractValueRef::new(ref_aval),
        vec![internal_mutable_array_effect()],
    ))
}

/// Source `freeze_abstract_eval`.
pub fn freeze_abstract_eval(
    ref_aval: &AbstractValueRef,
) -> Result<(AbstractValueRef, Vec<crate::_src::effects::EffectValue>), SourceError> {
    register_internal_mutable_array_effect();
    let (inner, _) = ref_aval.ref_parts().ok_or_else(|| {
        SourceError::new(
            SourceErrorClass::TypeError,
            format!(
                "freeze requires a Ref aval, got {}",
                ref_aval.source_repr().unwrap_or_default()
            ),
        )
    })?;
    Ok((inner, vec![internal_mutable_array_effect()]))
}

/// Source `accum_grad_in_ref`: identity implementation and abstract eval.
pub fn accum_grad_in_ref(value: CoreIrValue) -> CoreIrValue {
    value
}

/// Source `_free_ref_abstract_eval`.
pub fn free_ref_abstract_eval() -> Vec<crate::_src::effects::EffectValue> {
    Vec::new()
}

/// Source `_ref_impl`: creating host refs needs `device_put`/`lax`.
pub fn new_ref_impl_error() -> CoreIrError {
    CoreIrError::UnsupportedProvider {
        operation: "ref_p implementation",
    }
}

/// Source `NamedAxisEffect`: a side-effect introducing a new named axis into the current scope.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct NamedAxisEffect {
    pub name: String,
}

impl NamedAxisEffect {
    pub fn new(name: impl Into<String>) -> Self {
        Self { name: name.into() }
    }
}

impl fmt::Display for NamedAxisEffect {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "NamedAxisEffect(name={:?})", self.name)
    }
}

impl crate::_src::effects::Effect for NamedAxisEffect {
    fn value_eq(&self, other: &dyn crate::_src::effects::Effect) -> bool {
        (other as &dyn Any)
            .downcast_ref::<Self>()
            .is_some_and(|other| self == other)
    }

    fn value_hash(&self) -> Option<u64> {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        TypeId::of::<Self>().hash(&mut hasher);
        self.hash(&mut hasher);
        Some(hasher.finish())
    }
}
