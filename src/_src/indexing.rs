//! Source `jax._src.indexing`: `Slice`, `dslice` and the `ds` alias.
//!
//! A `Slice` keeps a start and a size, each either a static Python integer or a
//! dynamic array value. Static fields flatten to `None` placeholders and live in
//! the auxiliary data, so the RustTree leaves are exactly the dynamic fields.

use std::any::{Any, TypeId};
use std::sync::{Arc, LazyLock, Once};

use num_bigint::BigInt;

use super::core::{self, CoreIrValue, PySliceSpec, SourceError, SourceErrorClass};
use super::tree_util::{self, RustTreeAuxValue, RustTreeValue, rusttree_none};

/// One slice bound: a static integer or a dynamic array value.
#[derive(Clone, Debug)]
pub enum DimValue {
    Static(BigInt),
    Dynamic(CoreIrValue),
}

impl DimValue {
    /// Source `core.is_dim`: only static integers are dimensions.
    pub const fn is_dim(&self) -> bool {
        matches!(self, Self::Static(_))
    }
}

impl PartialEq for DimValue {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Static(left), Self::Static(right)) => left == right,
            (Self::Dynamic(left), Self::Dynamic(right)) => Arc::ptr_eq(left, right),
            _ => false,
        }
    }
}

impl Eq for DimValue {}

/// Source `Slice`.
#[derive(Clone, Debug)]
pub struct Slice {
    pub start: DimValue,
    pub size: DimValue,
    pub stride: BigInt,
}

/// Source `Slice`'s auxiliary RustTree data.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct SliceAux {
    pub start: Option<BigInt>,
    pub size: Option<BigInt>,
    pub stride: BigInt,
}

static REGISTER_SLICE: Once = Once::new();

fn ensure_registered() {
    REGISTER_SLICE.call_once(|| {
        tree_util::register_rusttree_node(
            TypeId::of::<Slice>(),
            "Slice",
            Arc::new(|value: &RustTreeValue| {
                let slice = (&**value as &dyn Any)
                    .downcast_ref::<Slice>()
                    .ok_or_else(|| {
                        SourceError::new(
                            SourceErrorClass::TypeError,
                            "Slice flatten received a different value type",
                        )
                    })?;
                Ok(slice.tree_flatten())
            }),
            Arc::new(|aux: &RustTreeAuxValue, children: Vec<RustTreeValue>| {
                let aux = aux.downcast_ref::<SliceAux>().ok_or_else(|| {
                    SourceError::new(
                        SourceErrorClass::TypeError,
                        "Slice unflatten received different auxiliary data",
                    )
                })?;
                let slice = Slice::tree_unflatten(aux.clone(), children)?;
                Ok(Arc::new(slice) as RustTreeValue)
            }),
            None,
        )
        .expect("rusttree registration must be unique");
    });
}

impl Slice {
    /// Source `__post_init__`.
    pub fn new(start: DimValue, size: DimValue, stride: BigInt) -> Result<Self, SourceError> {
        if stride < BigInt::from(0) {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                "`stride` must be >= 0.",
            ));
        }
        ensure_registered();
        Ok(Self {
            start,
            size,
            stride,
        })
    }

    /// Source `is_dynamic_start`.
    pub const fn is_dynamic_start(&self) -> bool {
        !self.start.is_dim()
    }

    /// Source `is_dynamic_size`.
    pub const fn is_dynamic_size(&self) -> bool {
        !self.size.is_dim()
    }

    /// Source `tree_flatten`: static fields become `None` placeholders.
    pub fn tree_flatten(&self) -> (Vec<RustTreeValue>, RustTreeAuxValue) {
        let mut xs: Vec<RustTreeValue> = Vec::with_capacity(2);
        let mut start_aux = None;
        let mut size_aux = None;
        match &self.start {
            DimValue::Dynamic(value) => xs.push(Arc::clone(value)),
            DimValue::Static(value) => {
                xs.push(rusttree_none());
                start_aux = Some(value.clone());
            }
        }
        match &self.size {
            DimValue::Dynamic(value) => xs.push(Arc::clone(value)),
            DimValue::Static(value) => {
                xs.push(rusttree_none());
                size_aux = Some(value.clone());
            }
        }
        let aux = SliceAux {
            start: start_aux,
            size: size_aux,
            stride: self.stride.clone(),
        };
        (xs, RustTreeAuxValue::new(aux))
    }

    /// Source `tree_unflatten`.
    pub fn tree_unflatten(aux: SliceAux, children: Vec<CoreIrValue>) -> Result<Self, SourceError> {
        let mut children = children.into_iter();
        let start = match aux.start {
            Some(value) => DimValue::Static(value),
            None => DimValue::Dynamic(children.next().ok_or_else(|| {
                SourceError::new(
                    SourceErrorClass::ValueError,
                    "Slice unflatten is missing the dynamic start",
                )
            })?),
        };
        let size = match aux.size {
            Some(value) => DimValue::Static(value),
            None => DimValue::Dynamic(children.next().ok_or_else(|| {
                SourceError::new(
                    SourceErrorClass::ValueError,
                    "Slice unflatten is missing the dynamic size",
                )
            })?),
        };
        Self::new(start, size, aux.stride)
    }

    /// Source `from_slice`.
    pub fn from_slice(slc: &PySliceSpec, size: &BigInt) -> Result<Self, SourceError> {
        let (start, step, len) = core::canonicalize_slice(slc, size).map_err(|error| {
            SourceError::new(
                error.source_class().unwrap_or(SourceErrorClass::ValueError),
                error.to_string(),
            )
        })?;
        if step < BigInt::from(1) {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                format!("slice must have a step >= 1 (found: {step})"),
            ));
        }
        Self::new(DimValue::Static(start), DimValue::Static(len), step)
    }
}

/// The two source result shapes of `dslice`.
pub enum DsliceResult {
    /// The source builtin `slice` (returned by `dslice(None)`).
    Range(PySliceSpec),
    Slice(Slice),
}

/// Source `dslice`.
///
/// `size == None` is the source `_NotSpecified` sentinel.
pub fn dslice(
    start: Option<DimValue>,
    size: Option<DimValue>,
    stride: Option<isize>,
) -> Result<DsliceResult, SourceError> {
    let mut start = start;
    if start.is_none() {
        if size.is_none() {
            return Ok(DsliceResult::Range(PySliceSpec::new(
                None,
                None,
                stride.map(BigInt::from),
            )));
        }
        start = Some(DimValue::Static(BigInt::from(0)));
    }
    let stride = BigInt::from(stride.unwrap_or(1));
    let (start, size) = match size {
        Some(size) => (start.expect("start set above"), size),
        None => (
            DimValue::Static(BigInt::from(0)),
            start.expect("start set above"),
        ),
    };
    Ok(DsliceResult::Slice(Slice::new(start, size, stride)?))
}

/// Source `ds` alias.
pub fn ds(
    start: Option<DimValue>,
    size: Option<DimValue>,
    stride: Option<isize>,
) -> Result<DsliceResult, SourceError> {
    dslice(start, size, stride)
}

static ENSURE_REGISTRATION: LazyLock<()> = LazyLock::new(ensure_registered);

/// Register the `Slice` RustTree node eagerly (the source registers it at import).
pub fn ensure_slice_rusttree() {
    LazyLock::force(&ENSURE_REGISTRATION);
}
