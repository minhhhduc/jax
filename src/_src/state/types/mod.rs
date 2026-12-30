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

use crate::_src::core::{source_value_error};
use std::any::Any;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, LazyLock};

use num_bigint::BigInt;

use super::super::core::{
    AbstractValue, AbstractValueRef, CoreIrError, CoreIrValue, JaxprPpContext, MemorySpace,
    ShapedArray, SourceError, SourceErrorClass, typeof_value, value_source_repr,
};
use super::super::dtypes::DType;
use super::super::indexing::DimValue;
use super::super::pretty_printer::{self as pp, Doc};

/// Source `AbstractRef`: a mutable-reference aval wrapping an inner aval.
#[derive(Clone, Debug)]
pub struct AbstractRef {
    inner_aval: AbstractValueRef,
    memory_space: Option<MemorySpace>,
    kind: Option<CoreIrValue>,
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
                return Err(source_value_error(format!(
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

    fn ref_kind(&self) -> Option<CoreIrValue> {
        self.kind.clone()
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

/// Source `Transform` protocol: type/value rewrites used by ref views.
pub trait Transform: fmt::Debug + Send + Sync {
    /// Source `transform_type`.
    fn transform_type(&self, x: &AbstractValueRef) -> Result<AbstractValueRef, CoreIrError>;

    /// Source `transform_array`; value rewriting needs the state primitives.
    fn transform_array(&self, _x: CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
        Err(CoreIrError::UnsupportedProvider {
            operation: "transform_array",
        })
    }

    /// Source `undo`.
    fn undo(&self, _x: &AbstractValueRef) -> Result<Box<dyn Transform>, CoreIrError> {
        Err(CoreIrError::NotImplemented { method: "undo" })
    }

    /// Source `pretty_print`.
    fn pretty_print(
        &self,
        _context: &super::super::core::JaxprPpContext,
    ) -> super::super::pretty_printer::Doc;

    /// Source `isinstance(transform, MultiRefTransform)`.
    fn as_multi_ref(&self) -> Option<&dyn MultiRefTransform> {
        None
    }

    /// Source `isinstance(transform, MemorySpaceCastTransform)`.
    fn is_memory_space_cast(&self) -> bool {
        false
    }

    /// Whether this is the Mosaic GPU `PeerMemRef` transform.
    fn is_peer_mem_ref(&self) -> bool {
        false
    }

    /// Whether this is the Mosaic GPU `MulticastRef` transform.
    fn is_multicast_ref(&self) -> bool {
        false
    }

    /// The GPU swizzle width for `UnswizzleRef` (used by SMEM copies).
    fn swizzle_width(&self) -> Option<usize> {
        None
    }
}

/// Marker for the source `RefEffect` base class in effect-type registries.
#[derive(Debug)]
pub struct RefEffect;

impl super::super::effects::Effect for RefEffect {}

fn source_hash_of<T: 'static, I: Hash>(input: &I) -> u64 {
    use std::collections::hash_map::DefaultHasher;
    let mut hasher = DefaultHasher::new();
    (std::any::TypeId::of::<T>()).hash(&mut hasher);
    input.hash(&mut hasher);
    hasher.finish()
}

fn register_ref_effect_types() {
    use std::any::TypeId;
    use std::sync::Once;
    static REGISTER: Once = Once::new();
    REGISTER.call_once(|| {
        super::super::effects::control_flow_allowed_effects.add_type_id(TypeId::of::<RefEffect>());
        super::super::effects::custom_derivatives_allowed_effects
            .add_type_id(TypeId::of::<RefEffect>());
        super::super::effects::partial_eval_kept_effects.add_type_id(TypeId::of::<RefEffect>());
        super::super::effects::remat_allowed_effects.add_type_id(TypeId::of::<RefEffect>());
    });
}

macro_rules! ref_effect_class {
    ($name:ident, $effect_name:literal) => {
        /// Source `$name` (`RefEffect` subclass).
        #[derive(Clone, Debug, PartialEq, Eq, Hash)]
        pub struct $name(super::super::effects::JaxprInputEffect<usize>);

        impl $name {
            pub fn new(input: usize) -> Self {
                register_ref_effect_types();
                Self(super::super::effects::JaxprInputEffect::new(input))
            }

            pub fn input(&self) -> usize {
                self.0.input
            }

            /// Source `name` class attribute.
            pub fn name(&self) -> &'static str {
                $effect_name
            }

            /// Source `_pretty_print`.
            pub fn pretty_print(
                &self,
                _context: &super::super::core::JaxprPpContext,
            ) -> super::super::pretty_printer::Doc {
                use super::super::pretty_printer as pp;
                pp::concat(vec![
                    pp::color(
                        pp::text(self.name(), None, None, None),
                        Some(pp::Color::Green),
                        None,
                        None,
                    ),
                    pp::text("<", None, None, None),
                    pp::text(self.input().to_string(), None, None, None),
                    pp::text(">", None, None, None),
                ])
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "{}<{}>", $effect_name, self.0.input)
            }
        }

        impl super::super::effects::Effect for $name {
            fn value_eq(&self, other: &dyn super::super::effects::Effect) -> bool {
                (other as &dyn Any)
                    .downcast_ref::<Self>()
                    .is_some_and(|other| self.0.input == other.0.input)
            }

            fn value_hash(&self) -> Option<u64> {
                Some(source_hash_of::<Self, _>(&self.0.input))
            }

            fn source_hash(&self) -> Option<u64> {
                Some(source_hash_of::<Self, _>(&self.0.input))
            }

            fn jaxpr_input_atom_effect(
                &self,
            ) -> Option<&dyn super::super::effects::JaxprInputEffectClass<Input = usize>> {
                Some(self)
            }

            fn is_instance_of(&self, effect_type: std::any::TypeId) -> bool {
                effect_type == std::any::TypeId::of::<Self>()
                    || effect_type == std::any::TypeId::of::<RefEffect>()
            }
        }

        impl super::super::effects::JaxprInputEffectClass for $name {
            type Input = usize;

            fn source_class_id(&self) -> std::any::TypeId {
                std::any::TypeId::of::<Self>()
            }

            fn input(&self) -> &usize {
                &self.0.input
            }

            fn replace_input(&self, input: usize) -> Self {
                Self::new(input)
            }

            fn with_input_index(&self, index: usize) -> Option<super::super::effects::EffectValue> {
                Some(super::super::effects::EffectValue::new(
                    self.replace_input(index),
                ))
            }
        }
    };
}

ref_effect_class!(ReadEffect, "Read");
ref_effect_class!(WriteEffect, "Write");
ref_effect_class!(AccumEffect, "Accum");

/// Source `StateEffect` union.
pub enum StateEffect {
    Read(ReadEffect),
    Write(WriteEffect),
    Accum(AccumEffect),
}

impl StateEffect {
    pub fn as_effect(&self) -> &dyn super::super::effects::Effect {
        match self {
            Self::Read(effect) => effect,
            Self::Write(effect) => effect,
            Self::Accum(effect) => effect,
        }
    }

    pub fn input(&self) -> usize {
        match self {
            Self::Read(effect) => effect.input(),
            Self::Write(effect) => effect.input(),
            Self::Accum(effect) => effect.input(),
        }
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

/// Source `MultiRefTransform`.
pub trait MultiRefTransform: Transform {
    /// Source `transform_types`.
    fn transform_types(&self, xs: &[AbstractValueRef]) -> Result<AbstractValueRef, CoreIrError>;

    /// Source `getattr`.
    fn getattr(&self, name: &str, xs: &[AbstractValueRef]) -> Result<CoreIrValue, CoreIrError>;
}

fn python_shape_tuple(shape: &[BigInt]) -> String {
    match shape {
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

fn python_shape_list(shape: &[BigInt]) -> String {
    format!(
        "[{}]",
        shape
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ")
    )
}

fn source_product(dims: &[BigInt]) -> BigInt {
    dims.iter().product()
}

/// Source `_canonicalize_reshape`.
pub fn canonicalize_reshape(
    input_shape: &[BigInt],
    shape: &[BigInt],
) -> Result<Vec<BigInt>, SourceError> {
    let negative_ones = shape.iter().filter(|dim| **dim == BigInt::from(-1)).count();
    if negative_ones == 0 {
        if source_product(shape) != source_product(input_shape) {
            return Err(source_value_error(format!(
                "cannot reshape shape {} into shape {}",
                python_shape_tuple(input_shape),
                python_shape_tuple(shape)
            )));
        }
        return Ok(shape.to_vec());
    }
    let num_elements = source_product(input_shape);
    let defined: Vec<BigInt> = shape
        .iter()
        .filter(|dim| **dim != BigInt::from(-1))
        .cloned()
        .collect();
    if defined.len() + 1 != shape.len() {
        return Err(source_value_error(format!(
            "At most one dimension can be -1, but got {}",
            python_shape_tuple(shape)
        )));
    }
    let defined_product = source_product(&defined);
    if defined_product == BigInt::from(0) || &num_elements % &defined_product != BigInt::from(0) {
        return Err(source_value_error(format!(
            "Specified dims {} do not evenly divide the size of the ref ({num_elements}).",
            python_shape_tuple(shape)
        )));
    }
    let remaining = num_elements / defined_product;
    Ok(shape
        .iter()
        .map(|dim| {
            if *dim == BigInt::from(-1) {
                remaining.clone()
            } else {
                dim.clone()
            }
        })
        .collect())
}

/// Source `_perm_inverse`.
pub fn perm_inverse(permutation: &[usize]) -> Vec<usize> {
    let mut inverse = vec![usize::MAX; permutation.len()];
    for (index, position) in permutation.iter().enumerate() {
        inverse[*position] = index;
    }
    inverse
}

fn explicit_sharding(comparison: &crate::_src::core::AvalComparison) -> Result<(), CoreIrError> {
    if comparison.sharding.is_some() {
        return Err(CoreIrError::UnsupportedProvider {
            operation: "explicit sharding transform",
        });
    }
    Ok(())
}

fn transform_inner(
    transform: &dyn Transform,
    x: &AbstractValueRef,
) -> Result<AbstractValueRef, CoreIrError> {
    transform.transform_type(x)
}


mod transforms;
pub use self::transforms::*;
