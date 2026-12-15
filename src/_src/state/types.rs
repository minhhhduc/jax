//! State effects, abstract mutable reference types, and reference transforms
//! from `jax._src.state.types`.

use std::any::{Any, TypeId};
use std::collections::hash_map::DefaultHasher;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::OnceLock;

use super::super::core::{
    AbstractValue, AbstractValueRef, CoreIrError, MemorySpace, ShapedArray, SourceError,
    SourceErrorClass, Var,
};
use super::super::dtypes::DType;
use super::super::effects::{
    Effect, EffectValue, JaxprInputEffectClass, control_flow_allowed_effects,
    custom_derivatives_allowed_effects, partial_eval_kept_effects, remat_allowed_effects,
};

/// Discriminator distinguishing state reference effects (`Read`, `Write`, `Accum`).
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum RefEffectKind {
    Read,
    Write,
    Accum,
}

impl RefEffectKind {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Read => "Read",
            Self::Write => "Write",
            Self::Accum => "Accum",
        }
    }
}

fn ref_effect_hash<I: Hash>(kind: RefEffectKind, input: &I) -> u64 {
    let mut hasher = DefaultHasher::new();
    kind.hash(&mut hasher);
    input.hash(&mut hasher);
    hasher.finish()
}

macro_rules! define_ref_effect {
    ($name:ident, $kind:expr, $doc:literal) => {
        #[doc = $doc]
        #[derive(Clone, Eq, Hash, PartialEq)]
        pub struct $name<I> {
            pub input: I,
        }

        impl<I> $name<I> {
            pub fn new(input: I) -> Self {
                Self { input }
            }

            pub const fn kind(&self) -> RefEffectKind {
                $kind
            }
        }

        impl<I: fmt::Debug> fmt::Debug for $name<I> {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(formatter, "{}<{:?}>", $kind.name(), self.input)
            }
        }

        impl<I: fmt::Debug> fmt::Display for $name<I> {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(formatter, "{}<{:?}>", $kind.name(), self.input)
            }
        }

        impl Effect for $name<Var> {
            fn value_eq(&self, other: &dyn Effect) -> bool {
                (other as &dyn Any)
                    .downcast_ref::<Self>()
                    .is_some_and(|other| self.input == other.input)
            }

            fn value_hash(&self) -> Option<u64> {
                Some(ref_effect_hash($kind, &self.input))
            }

            fn source_hash(&self) -> Option<u64> {
                Some(ref_effect_hash($kind, &self.input))
            }

            fn jaxpr_input_effect_var(&self) -> Option<&dyn JaxprInputEffectClass<Input = Var>> {
                Some(self)
            }
        }

        impl JaxprInputEffectClass for $name<Var> {
            type Input = Var;

            fn source_class_id(&self) -> TypeId {
                TypeId::of::<Self>()
            }

            fn input(&self) -> &Self::Input {
                &self.input
            }

            fn replace_input(&self, input: Self::Input) -> Self {
                Self { input }
            }

            fn with_input_var(&self, var: &Var) -> Option<EffectValue> {
                Some(EffectValue::new(Self::new(var.clone())))
            }

            fn with_input_index(&self, index: usize) -> Option<EffectValue> {
                Some(EffectValue::new($name::<usize>::new(index)))
            }
        }

        impl Effect for $name<usize> {
            fn value_eq(&self, other: &dyn Effect) -> bool {
                (other as &dyn Any)
                    .downcast_ref::<Self>()
                    .is_some_and(|other| self.input == other.input)
            }

            fn value_hash(&self) -> Option<u64> {
                Some(ref_effect_hash($kind, &self.input))
            }

            fn source_hash(&self) -> Option<u64> {
                Some(ref_effect_hash($kind, &self.input))
            }

            fn jaxpr_input_atom_effect(&self) -> Option<&dyn JaxprInputEffectClass<Input = usize>> {
                Some(self)
            }
        }

        impl JaxprInputEffectClass for $name<usize> {
            type Input = usize;

            fn source_class_id(&self) -> TypeId {
                TypeId::of::<Self>()
            }

            fn input(&self) -> &Self::Input {
                &self.input
            }

            fn replace_input(&self, input: Self::Input) -> Self {
                Self { input }
            }

            fn with_input_var(&self, var: &Var) -> Option<EffectValue> {
                Some(EffectValue::new($name::<Var>::new(var.clone())))
            }

            fn with_input_index(&self, index: usize) -> Option<EffectValue> {
                Some(EffectValue::new(Self::new(index)))
            }
        }
    };
}

define_ref_effect!(
    ReadEffect,
    RefEffectKind::Read,
    "Source `ReadEffect`: read access to a mutable array reference."
);
define_ref_effect!(
    WriteEffect,
    RefEffectKind::Write,
    "Source `WriteEffect`: write access to a mutable array reference."
);
define_ref_effect!(
    AccumEffect,
    RefEffectKind::Accum,
    "Source `AccumEffect`: accumulation access to a mutable array reference."
);

/// Register `ReadEffect`, `WriteEffect`, and `AccumEffect` with upstream effect-type sets
/// (idempotent).
pub fn register_state_effects() {
    static INITIALIZED: OnceLock<()> = OnceLock::new();
    INITIALIZED.get_or_init(|| {
        for set in [
            &control_flow_allowed_effects,
            &custom_derivatives_allowed_effects,
            &partial_eval_kept_effects,
            &remat_allowed_effects,
        ] {
            set.add_type::<ReadEffect<Var>>();
            set.add_type::<WriteEffect<Var>>();
            set.add_type::<AccumEffect<Var>>();
            set.add_type::<ReadEffect<usize>>();
            set.add_type::<WriteEffect<usize>>();
            set.add_type::<AccumEffect<usize>>();
        }
    });
}

/// Source `AbstractRef`: abstract mutable array reference value.
#[derive(Clone, Debug)]
pub struct AbstractRef {
    pub inner_aval: AbstractValueRef,
    pub memory_space: Option<MemorySpace>,
    pub kind: Option<String>,
}

impl AbstractRef {
    pub fn new(
        inner_aval: AbstractValueRef,
        memory_space: Option<MemorySpace>,
        kind: Option<String>,
    ) -> Result<Self, SourceError> {
        register_state_effects();
        let normalized_inner = if let Some(shaped) = inner_aval.downcast_ref::<ShapedArray>() {
            if shaped.memory_space() != MemorySpace::Device
                && Some(shaped.memory_space()) != memory_space
            {
                return Err(SourceError::new(
                    SourceErrorClass::ValueError,
                    format!(
                        "Aval memory space {:?} does not match the requested memory space {:?}.",
                        shaped.memory_space(),
                        memory_space
                    ),
                ));
            }
            if shaped.memory_space() == MemorySpace::Device {
                inner_aval
            } else {
                AbstractValueRef::new(shaped.update(
                    None,
                    None,
                    None,
                    Some(MemorySpace::Device),
                    None,
                ))
            }
        } else {
            inner_aval
        };
        Ok(Self {
            inner_aval: normalized_inner,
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

    pub fn kind(&self) -> Option<&str> {
        self.kind.as_deref()
    }

    pub fn update(
        &self,
        inner_aval: Option<AbstractValueRef>,
        memory_space: Option<Option<MemorySpace>>,
        kind: Option<Option<String>>,
    ) -> Result<Self, SourceError> {
        Self::new(
            inner_aval.unwrap_or_else(|| self.inner_aval.clone()),
            memory_space.unwrap_or(self.memory_space),
            kind.unwrap_or_else(|| self.kind.clone()),
        )
    }

    pub fn shape(&self) -> Result<&[usize], SourceError> {
        self.inner_aval
            .downcast_ref::<ShapedArray>()
            .map(ShapedArray::shape)
            .ok_or_else(|| {
                SourceError::new(
                    SourceErrorClass::AttributeError,
                    "AbstractRef inner_aval has no `shape`.",
                )
            })
    }

    pub fn dtype(&self) -> Result<DType, SourceError> {
        self.inner_aval
            .downcast_ref::<ShapedArray>()
            .map(ShapedArray::dtype)
            .ok_or_else(|| {
                SourceError::new(
                    SourceErrorClass::AttributeError,
                    "AbstractRef inner_aval has no `dtype`.",
                )
            })
    }

    pub fn weak_type(&self) -> Result<bool, SourceError> {
        self.inner_aval
            .downcast_ref::<ShapedArray>()
            .map(ShapedArray::weak_type)
            .ok_or_else(|| {
                SourceError::new(
                    SourceErrorClass::AttributeError,
                    "AbstractRef inner_aval has no `weak_type`.",
                )
            })
    }

    pub fn ndim(&self) -> Result<usize, SourceError> {
        Ok(self.shape()?.len())
    }

    pub fn size(&self) -> Result<usize, SourceError> {
        let shape = self.shape()?;
        Ok(if shape.contains(&0) {
            0
        } else {
            shape.iter().copied().product()
        })
    }

    pub fn str_short(
        &self,
        short_dtypes: bool,
        mesh_axis_types: bool,
    ) -> Result<String, SourceError> {
        let inner = self.inner_aval.str_short(short_dtypes, mesh_axis_types)?;
        match self.memory_space {
            None | Some(MemorySpace::Device) => Ok(format!("Ref{{{inner}}}")),
            Some(space) => Ok(format!("Ref{{{inner}}}<{space:?}>")),
        }
    }
}

impl PartialEq for AbstractRef {
    fn eq(&self, other: &Self) -> bool {
        let inner_eq = match (
            self.inner_aval.downcast_ref::<ShapedArray>(),
            other.inner_aval.downcast_ref::<ShapedArray>(),
        ) {
            (Some(a), Some(b)) => a == b,
            _ => self.inner_aval.ptr_eq(&other.inner_aval),
        };
        inner_eq && self.memory_space == other.memory_space && self.kind == other.kind
    }
}

impl Eq for AbstractRef {}

impl AbstractValue for AbstractRef {
    fn as_any(&self) -> Option<&dyn Any> {
        Some(self)
    }

    fn concrete_type_id(&self) -> Option<TypeId> {
        Some(TypeId::of::<Self>())
    }

    fn is_high(&self) -> bool {
        self.inner_aval.is_high()
    }

    fn lo_ty(&self) -> Option<Vec<AbstractValueRef>> {
        if !self.is_high() {
            return None;
        }
        let lowered = self
            .inner_aval
            .lo_ty()
            .into_iter()
            .filter_map(|lo| {
                self.update(Some(lo), None, None)
                    .ok()
                    .map(AbstractValueRef::new)
            })
            .collect();
        Some(lowered)
    }

    fn to_tangent_aval(&self) -> Result<AbstractValueRef, CoreIrError> {
        let tangent_inner = self.inner_aval.to_tangent_aval()?;
        let updated = self
            .update(Some(tangent_inner), None, None)
            .map_err(CoreIrError::Source)?;
        Ok(AbstractValueRef::new(updated))
    }

    fn to_ct_aval(&self) -> Result<AbstractValueRef, CoreIrError> {
        let ct_inner = self.inner_aval.to_ct_aval()?;
        let updated = self
            .update(Some(ct_inner), None, None)
            .map_err(CoreIrError::Source)?;
        Ok(AbstractValueRef::new(updated))
    }

    fn update_weak_type(&self, weak_type: bool) -> Option<AbstractValueRef> {
        let next_inner = self.inner_aval.update_weak_type(weak_type);
        if next_inner.ptr_eq(&self.inner_aval) {
            return None;
        }
        self.update(Some(next_inner), None, None)
            .ok()
            .map(AbstractValueRef::new)
    }

    fn str_short(&self, short_dtypes: bool, mesh_axis_types: bool) -> Result<String, SourceError> {
        Self::str_short(self, short_dtypes, mesh_axis_types)
    }

    fn source_repr(&self) -> Result<String, SourceError> {
        Self::str_short(self, false, false)
    }
}

/// Source `AbstractLinVal`: linear value wrapper used when discharging stateful AD primitives.
#[derive(Clone, Debug)]
pub struct AbstractLinVal {
    pub inner_aval: AbstractValueRef,
}

impl AbstractLinVal {
    pub fn new(inner_aval: AbstractValueRef) -> Self {
        Self { inner_aval }
    }

    pub fn inner_aval(&self) -> &AbstractValueRef {
        &self.inner_aval
    }
}

impl AbstractValue for AbstractLinVal {
    fn as_any(&self) -> Option<&dyn Any> {
        Some(self)
    }

    fn concrete_type_id(&self) -> Option<TypeId> {
        Some(TypeId::of::<Self>())
    }

    fn str_short(&self, short_dtypes: bool, mesh_axis_types: bool) -> Result<String, SourceError> {
        let inner = self.inner_aval.str_short(short_dtypes, mesh_axis_types)?;
        Ok(format!("LinVal{{{inner}}}"))
    }

    fn source_repr(&self) -> Result<String, SourceError> {
        self.str_short(false, false)
    }
}

/// Source `Transform`: reference index/view transformation protocol.
pub trait Transform: Send + Sync {
    fn transform_type(&self, aval: &AbstractValueRef) -> Result<AbstractValueRef, SourceError>;
    fn pretty_print(&self) -> String;
}

/// Compute output shape when bitcasting an array from `src_dtype` to `dst_dtype`.
pub fn eval_bitcast_shape(
    shape: &[usize],
    src_dtype: DType,
    dst_dtype: DType,
) -> Result<Vec<usize>, SourceError> {
    let src_bits = src_dtype.bits().ok_or_else(|| {
        SourceError::new(
            SourceErrorClass::TypeError,
            format!("Bitcast source dtype {} has no bit width", src_dtype.name()),
        )
    })?;
    let dst_bits = dst_dtype.bits().ok_or_else(|| {
        SourceError::new(
            SourceErrorClass::TypeError,
            format!("Bitcast target dtype {} has no bit width", dst_dtype.name()),
        )
    })?;
    if src_bits == dst_bits {
        return Ok(shape.to_vec());
    }
    if src_bits > dst_bits && src_bits % dst_bits == 0 {
        let ratio = usize::from(src_bits / dst_bits);
        let mut next = shape.to_vec();
        next.push(ratio);
        return Ok(next);
    }
    if dst_bits > src_bits && dst_bits % src_bits == 0 {
        let ratio = usize::from(dst_bits / src_bits);
        match shape.split_last() {
            Some((&last, prefix)) if last == ratio => return Ok(prefix.to_vec()),
            Some((&last, _)) => {
                return Err(SourceError::new(
                    SourceErrorClass::ValueError,
                    format!(
                        "Cannot bitcast {} -> {}: trailing dim {last} != {ratio}",
                        src_dtype.name(),
                        dst_dtype.name()
                    ),
                ));
            }
            None => {
                return Err(SourceError::new(
                    SourceErrorClass::ValueError,
                    format!(
                        "Cannot bitcast scalar {} -> {} without trailing dim {ratio}",
                        src_dtype.name(),
                        dst_dtype.name()
                    ),
                ));
            }
        }
    }
    Err(SourceError::new(
        SourceErrorClass::ValueError,
        format!(
            "Incompatible bit widths {} and {} for bitcast",
            src_dtype.name(),
            dst_dtype.name()
        ),
    ))
}

/// Source `BitcastTransform`: view a reference or array under a different dtype.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct BitcastTransform {
    pub dtype: DType,
}

impl BitcastTransform {
    pub fn new(dtype: DType) -> Self {
        Self { dtype }
    }
}

impl Transform for BitcastTransform {
    fn transform_type(&self, aval: &AbstractValueRef) -> Result<AbstractValueRef, SourceError> {
        if let Some(ref_aval) = aval.downcast_ref::<AbstractRef>() {
            let next_inner = self.transform_type(&ref_aval.inner_aval)?;
            let updated = ref_aval.update(Some(next_inner), None, None)?;
            return Ok(AbstractValueRef::new(updated));
        }
        if let Some(shaped) = aval.downcast_ref::<ShapedArray>() {
            let next_shape = eval_bitcast_shape(shaped.shape(), shaped.dtype(), self.dtype)?;
            return Ok(AbstractValueRef::new(shaped.update(
                Some(next_shape),
                Some(self.dtype),
                None,
                None,
                None,
            )));
        }
        Err(SourceError::new(
            SourceErrorClass::TypeError,
            format!("Cannot bitcast abstract value to {}", self.dtype.name()),
        ))
    }

    fn pretty_print(&self) -> String {
        format!("{{bitcast({})}}", self.dtype.name())
    }
}

/// Source `_canonicalize_reshape`: validate `target_shape` and infer at most one `-1` dimension.
pub fn canonicalize_reshape(
    input_shape: &[usize],
    target_shape: &[isize],
) -> Result<Vec<usize>, SourceError> {
    if target_shape.iter().any(|&d| d < -1) {
        return Err(SourceError::new(
            SourceErrorClass::ValueError,
            format!("Invalid negative dimension in reshape {target_shape:?}"),
        ));
    }
    let num_elements: usize = if input_shape.contains(&0) {
        0
    } else {
        input_shape.iter().copied().product()
    };
    let num_neg_ones = target_shape.iter().filter(|&&d| d == -1).count();
    if num_neg_ones == 0 {
        let concrete: Vec<usize> = target_shape
            .iter()
            .map(|&d| usize::try_from(d).expect("validated >= 0"))
            .collect();
        let prod: usize = if concrete.contains(&0) {
            0
        } else {
            concrete.iter().copied().product()
        };
        if prod != num_elements {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                format!("cannot reshape shape {input_shape:?} into shape {target_shape:?}"),
            ));
        }
        return Ok(concrete);
    }
    if num_neg_ones != 1 {
        return Err(SourceError::new(
            SourceErrorClass::ValueError,
            format!("At most one dimension can be -1, but got {target_shape:?}"),
        ));
    }
    let defined: Vec<usize> = target_shape
        .iter()
        .filter(|&&d| d != -1)
        .map(|&d| usize::try_from(d).expect("validated >= 0"))
        .collect();
    let defined_prod: usize = if defined.contains(&0) {
        0
    } else {
        defined.iter().copied().product()
    };
    if defined_prod == 0 || !num_elements.is_multiple_of(defined_prod) {
        return Err(SourceError::new(
            SourceErrorClass::ValueError,
            format!(
                "Specified dims {target_shape:?} do not evenly divide the size of the ref ({num_elements})."
            ),
        ));
    }
    let inferred = num_elements / defined_prod;
    Ok(target_shape
        .iter()
        .map(|&d| {
            if d == -1 {
                inferred
            } else {
                usize::try_from(d).expect("validated >= 0")
            }
        })
        .collect())
}

/// Source `ReshapeTransform`: view a reference or array under a compatible shape.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct ReshapeTransform {
    pub shape: Vec<isize>,
}

impl ReshapeTransform {
    pub fn new(shape: impl IntoIterator<Item = isize>) -> Self {
        Self {
            shape: shape.into_iter().collect(),
        }
    }
}

impl Transform for ReshapeTransform {
    fn transform_type(&self, aval: &AbstractValueRef) -> Result<AbstractValueRef, SourceError> {
        if let Some(ref_aval) = aval.downcast_ref::<AbstractRef>() {
            let next_inner = self.transform_type(&ref_aval.inner_aval)?;
            let updated = ref_aval.update(Some(next_inner), None, None)?;
            return Ok(AbstractValueRef::new(updated));
        }
        if let Some(shaped) = aval.downcast_ref::<ShapedArray>() {
            let next_shape = canonicalize_reshape(shaped.shape(), &self.shape)?;
            return Ok(AbstractValueRef::new(shaped.update(
                Some(next_shape),
                None,
                None,
                None,
                None,
            )));
        }
        Err(SourceError::new(
            SourceErrorClass::TypeError,
            format!("Cannot reshape abstract value to {:?}", self.shape),
        ))
    }

    fn pretty_print(&self) -> String {
        format!("{{reshape({:?})}}", self.shape)
    }
}
