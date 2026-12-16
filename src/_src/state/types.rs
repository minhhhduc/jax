//! Port of `jax/_src/state/types.py` (abstract-ref avals).
//!
//! Scope: `AbstractRef` and its aval behavior (`shape`/`dtype`/`sharding`
//! accessors, memory-space validation and hiding, weak types, tangent/cotangent
//! avals, rank mapping, sharding hooks, `typematch` participation).
//!
//! Provider boundaries: the concrete `core.Ref` value, `ref_*` primitives
//! (`get`/`set`/`swap`/`addupdate`) and `TransformedRef`/transform stack need
//! the unported state-primitives and host-array layers; the aval records and
//! reports explicit errors instead of fabricating behavior.

use std::any::Any;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use num_bigint::BigInt;

use super::super::core::{
    AbstractValue, AbstractValueRef, CoreIrError, CoreIrValue, MemorySpace, ShapedArray,
    SourceError, SourceErrorClass,
};
use super::super::dtypes::DType;

/// Source `AbstractRef`: a mutable-reference aval wrapping an inner aval.
#[derive(Clone, Debug)]
pub struct AbstractRef {
    inner_aval: AbstractValueRef,
    memory_space: Option<MemorySpace>,
    kind: Option<CoreIrValue>,
}

fn value_error(message: impl Into<String>) -> SourceError {
    SourceError::new(SourceErrorClass::ValueError, message)
}

fn display_memory_space(memory_space: Option<MemorySpace>) -> String {
    match memory_space {
        Some(value) => value.to_string(),
        None => "None".to_owned(),
    }
}

impl AbstractRef {
    /// Source `AbstractRef.__init__`.
    ///
    /// A shaped inner aval with a non-device memory space must agree with the
    /// requested space, and its memory space is then hidden as `Device`.
    pub fn new(
        inner_aval: AbstractValueRef,
        memory_space: Option<MemorySpace>,
        kind: Option<CoreIrValue>,
    ) -> Result<Self, SourceError> {
        let mut inner_aval = inner_aval;
        if let Some(comparison) = inner_aval.comparison() {
            if comparison.memory_space != MemorySpace::Device
                && Some(comparison.memory_space) != memory_space
            {
                return Err(value_error(format!(
                    "Aval memory space {} does not match the requested memory space {}.",
                    comparison.memory_space,
                    display_memory_space(memory_space)
                )));
            }
            inner_aval = AbstractValueRef::new(ShapedArray::new_with(
                comparison.shape,
                comparison.dtype,
                comparison.weak_type,
                comparison.sharding,
                comparison.manual_axis_type,
                MemorySpace::Device,
                comparison.layout,
            ));
        }
        Ok(Self {
            inner_aval,
            memory_space,
            kind,
        })
    }

    pub fn inner_aval(&self) -> &AbstractValueRef {
        &self.inner_aval
    }

    pub fn memory_space(&self) -> Option<MemorySpace> {
        self.memory_space
    }

    pub fn kind(&self) -> Option<&CoreIrValue> {
        self.kind.as_ref()
    }

    /// Source `update`: unspecified components keep their current value.
    pub fn update(
        &self,
        inner_aval: Option<AbstractValueRef>,
        memory_space: Option<MemorySpace>,
        kind: Option<CoreIrValue>,
    ) -> Result<Self, SourceError> {
        Self::new(
            inner_aval.unwrap_or_else(|| self.inner_aval.clone()),
            memory_space.or(self.memory_space),
            kind.or_else(|| self.kind.clone()),
        )
    }

    /// Source `is_high`.
    pub fn is_high(&self) -> bool {
        self.inner_aval.is_high()
    }

    fn attribute_error(&self, name: &str) -> SourceError {
        SourceError::new(
            SourceErrorClass::AttributeError,
            format!("{} has no `{}`.", self.repr(), name),
        )
    }

    /// Source `shape`.
    pub fn shape(&self) -> Result<Vec<BigInt>, SourceError> {
        self.inner_aval
            .comparison()
            .map(|comparison| comparison.shape)
            .ok_or_else(|| self.attribute_error("shape"))
    }

    /// Source `dtype`.
    pub fn dtype(&self) -> Result<DType, SourceError> {
        self.inner_aval
            .comparison()
            .map(|comparison| comparison.dtype)
            .ok_or_else(|| self.attribute_error("dtype"))
    }

    /// Source `sharding`.
    pub fn sharding(&self) -> Result<Option<CoreIrValue>, SourceError> {
        self.inner_aval
            .comparison()
            .map(|comparison| comparison.sharding)
            .ok_or_else(|| self.attribute_error("sharding"))
    }

    /// Source `manual_axis_type`.
    pub fn manual_axis_type(&self) -> Result<Option<CoreIrValue>, SourceError> {
        self.inner_aval
            .comparison()
            .map(|comparison| comparison.manual_axis_type)
            .ok_or_else(|| self.attribute_error("manual_axis_type"))
    }

    /// Source `mat` (an alias of `manual_axis_type`).
    pub fn mat(&self) -> Result<Option<CoreIrValue>, SourceError> {
        self.manual_axis_type()
    }

    /// Source `ndim`.
    pub fn ndim(&self) -> Result<usize, SourceError> {
        Ok(self.shape()?.len())
    }

    /// Source `size`.
    pub fn size(&self) -> Result<BigInt, SourceError> {
        Ok(self.shape()?.iter().product())
    }

    /// Source `_len`.
    pub fn len(&self) -> Result<BigInt, SourceError> {
        self.shape()?
            .first()
            .cloned()
            .ok_or_else(|| SourceError::new(SourceErrorClass::TypeError, "len() of unsized object"))
    }

    /// Source `weak_type`.
    pub fn weak_type(&self) -> Result<bool, SourceError> {
        self.inner_aval
            .weak_type()
            .ok_or_else(|| self.attribute_error("weak_type"))
    }

    /// Source `update_weak_type`.
    pub fn update_weak_type(&self, weak_type: bool) -> Result<Self, SourceError> {
        let inner = self.inner_aval.update_weak_type(weak_type);
        self.update(Some(inner), None, None)
    }

    /// Source `update_manual_axis_type`.
    pub fn update_manual_axis_type(&self, mat: &dyn Any) -> Result<Self, SourceError> {
        let inner = self.inner_aval.update_manual_axis_type(mat);
        self.update(Some(inner), None, None)
    }

    /// Source `str_short`.
    pub fn str_short(
        &self,
        short_dtypes: bool,
        mesh_axis_types: bool,
    ) -> Result<String, SourceError> {
        let inner = self.inner_aval.str_short(short_dtypes, mesh_axis_types)?;
        Ok(match self.memory_space {
            Some(memory_space) => format!("Ref<{memory_space}>{{{inner}}}"),
            None => format!("Ref{{{inner}}}"),
        })
    }

    /// Source `__repr__`/`__str__`.
    pub fn repr(&self) -> String {
        self.str_short(false, false)
            .unwrap_or_else(|_| "Ref{<unavailable>}".to_owned())
    }
}

impl fmt::Display for AbstractRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.repr())
    }
}

impl PartialEq for AbstractRef {
    /// Source equality: same class, inner aval and memory space.
    ///
    /// The port compares shaped inner fields structurally instead of relying on
    /// source interning identity.
    fn eq(&self, other: &Self) -> bool {
        let inner_equal = match (self.inner_aval.comparison(), other.inner_aval.comparison()) {
            (Some(left), Some(right)) => {
                left.shape == right.shape
                    && left.dtype == right.dtype
                    && left.memory_space == right.memory_space
                    && left.weak_type == right.weak_type
                    && match (&left.sharding, &right.sharding) {
                        (None, None) => true,
                        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                        _ => false,
                    }
            }
            (None, None) => self.inner_aval.ptr_eq(&other.inner_aval),
            _ => false,
        };
        inner_equal && self.memory_space == other.memory_space
    }
}

impl Eq for AbstractRef {}

impl Hash for AbstractRef {
    fn hash<H: Hasher>(&self, state: &mut H) {
        match self.inner_aval.comparison() {
            Some(comparison) => {
                comparison.shape.hash(state);
                comparison.dtype.hash(state);
                comparison.memory_space.hash(state);
                comparison.weak_type.hash(state);
                if let Some(sharding) = &comparison.sharding {
                    (Arc::as_ptr(sharding) as *const () as usize).hash(state);
                }
            }
            None => self.inner_aval.allocation_id().hash(state),
        }
        self.memory_space.hash(state);
    }
}

impl AbstractValue for AbstractRef {
    fn concrete_type_id(&self) -> Option<std::any::TypeId> {
        Some(std::any::TypeId::of::<AbstractRef>())
    }

    fn is_high(&self) -> bool {
        self.inner_aval.is_high()
    }

    fn ref_parts(&self) -> Option<(AbstractValueRef, Option<MemorySpace>)> {
        Some((self.inner_aval.clone(), self.memory_space))
    }

    fn weak_type(&self) -> Option<bool> {
        self.inner_aval.weak_type()
    }

    fn str_short(&self, short_dtypes: bool, mesh_axis_types: bool) -> Result<String, SourceError> {
        AbstractRef::str_short(self, short_dtypes, mesh_axis_types)
    }

    fn source_repr(&self) -> Result<String, SourceError> {
        self.str_short(false, false)
    }

    fn update(&self, kwargs: &[(String, CoreIrValue)]) -> Result<AbstractValueRef, CoreIrError> {
        let mut inner_aval = None;
        let mut memory_space = None;
        let mut kind = None;
        for (key, value) in kwargs {
            match key.as_str() {
                "inner_aval" => {
                    let Some(handle) = (&**value as &dyn Any).downcast_ref::<AbstractValueRef>()
                    else {
                        return Err(CoreIrError::Source(SourceError::new(
                            SourceErrorClass::TypeError,
                            "inner_aval must be an AbstractValue",
                        )));
                    };
                    inner_aval = Some(handle.clone());
                }
                "memory_space" => {
                    if let Some(space) = (&**value as &dyn Any).downcast_ref::<MemorySpace>() {
                        memory_space = Some(*space);
                    }
                }
                "kind" => kind = Some(Arc::clone(value)),
                other => {
                    return Err(CoreIrError::Source(SourceError::new(
                        SourceErrorClass::TypeError,
                        format!("unexpected update keyword: {other}"),
                    )));
                }
            }
        }
        AbstractRef::update(self, inner_aval, memory_space, kind)
            .map(AbstractValueRef::new)
            .map_err(CoreIrError::Source)
    }

    fn update_weak_type(&self, weak_type: bool) -> Option<AbstractValueRef> {
        if self.inner_aval.weak_type() == Some(weak_type) {
            return None;
        }
        AbstractRef::update_weak_type(self, weak_type)
            .ok()
            .map(AbstractValueRef::new)
    }

    fn to_tangent_aval(&self) -> Result<AbstractValueRef, CoreIrError> {
        let inner = self.inner_aval.to_tangent_aval()?;
        AbstractRef::new(inner, self.memory_space, self.kind.clone())
            .map(AbstractValueRef::new)
            .map_err(CoreIrError::Source)
    }

    fn to_ct_aval(&self) -> Result<AbstractValueRef, CoreIrError> {
        let inner = self.inner_aval.to_ct_aval()?;
        AbstractRef::new(inner, self.memory_space, self.kind.clone())
            .map(AbstractValueRef::new)
            .map_err(CoreIrError::Source)
    }

    fn lo_ty(&self) -> Option<Vec<AbstractValueRef>> {
        let inner = self.inner_aval.lo_ty();
        let mut out = Vec::with_capacity(inner.len());
        for aval in inner {
            let updated = AbstractRef::new(aval, self.memory_space, self.kind.clone()).ok()?;
            out.push(AbstractValueRef::new(updated));
        }
        Some(out)
    }

    fn lower_val(&self, value: CoreIrValue) -> Result<Vec<CoreIrValue>, CoreIrError> {
        if !self.is_high() {
            return Ok(vec![value]);
        }
        // Source: `ref._refs` layout of a high ref needs the concrete Ref type.
        let _ = value;
        Err(CoreIrError::UnsupportedProvider {
            operation: "Ref._refs",
        })
    }

    fn raise_val(&self, values: &[CoreIrValue]) -> Result<CoreIrValue, CoreIrError> {
        if !self.is_high() {
            return match values {
                [value] => Ok(Arc::clone(value)),
                [] => Err(CoreIrError::ValueError {
                    message: "not enough values to unpack (expected 1, got 0)".to_owned(),
                }),
                _ => Err(CoreIrError::ValueError {
                    message: "too many values to unpack (expected 1)".to_owned(),
                }),
            };
        }
        Err(CoreIrError::UnsupportedProvider { operation: "Ref" })
    }

    fn dec_rank(&self, size: usize, spec: &dyn Any) -> Result<AbstractValueRef, CoreIrError> {
        let inner = self.inner_aval.dec_rank(size, spec)?;
        AbstractRef::new(inner, self.memory_space, self.kind.clone())
            .map(AbstractValueRef::new)
            .map_err(CoreIrError::Source)
    }

    fn inc_rank(&self, size: usize, spec: &dyn Any) -> Result<AbstractValueRef, CoreIrError> {
        let inner = self.inner_aval.inc_rank(size, spec)?;
        AbstractRef::new(inner, self.memory_space, self.kind.clone())
            .map(AbstractValueRef::new)
            .map_err(CoreIrError::Source)
    }

    fn shard(
        &self,
        mesh: &dyn Any,
        manual_axes: &dyn Any,
        check_vma: bool,
        spec: &dyn Any,
    ) -> Result<AbstractValueRef, CoreIrError> {
        let inner = self.inner_aval.shard(mesh, manual_axes, check_vma, spec)?;
        AbstractRef::new(inner, self.memory_space, self.kind.clone())
            .map(AbstractValueRef::new)
            .map_err(CoreIrError::Source)
    }

    fn unshard(
        &self,
        _mesh: &dyn Any,
        _check_vma: bool,
        _spec: &dyn Any,
    ) -> Result<AbstractValueRef, CoreIrError> {
        Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            "can't unshard a ref",
        )))
    }
}

/// Source `shaped_array_ref`.
pub fn shaped_array_ref(
    shape: Vec<BigInt>,
    dtype: DType,
    weak_type: bool,
) -> Result<AbstractRef, SourceError> {
    AbstractRef::new(
        AbstractValueRef::new(ShapedArray::new(shape, dtype, weak_type)),
        None,
        None,
    )
}
