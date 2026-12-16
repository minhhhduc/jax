//! Port of `jax/_src/state/indexing.py`: ref indexing transforms.
//!
//! Scope: `NDIndexer` construction/validation, indexer-shape computation,
//! `transform_type` over [`AbstractRef`]/`ShapedArray` and the dynamic-shape
//! `DShapedArray` aval, plus pretty printing.
//!
//! Provider boundaries: array-valued indexers carry their aval shape from the
//! caller (`IndexerValue::new`) or through the host-type registry
//! (`IndexerValue::from_value`); indexer broadcasting itself is delegated to
//! the state primitives (`broadcast_to`), which are not ported, so the port
//! records the computed broadcast shape instead of rewriting the indexers.
//! Explicit sharding specs are opaque handles, so the sharding-shape checks
//! report an unsupported provider instead of guessing partition metadata.

use std::any::Any;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use num_bigint::BigInt;

use super::super::core::{
    AbstractValue, AbstractValueRef, CoreIrError, CoreIrValue, JaxprPpContext, PySliceSpec,
    ShapedArray, SourceError, SourceErrorClass, typeof_value, value_source_repr,
};
use super::super::dtypes::DType;
use super::super::indexing::{DimValue, Slice};
use super::super::pretty_printer as pp;
use super::types::{AbstractRef, Transform};

fn value_error(message: impl Into<String>) -> SourceError {
    SourceError::new(SourceErrorClass::ValueError, message)
}

fn python_tuple_of_str(items: &[String]) -> String {
    match items {
        [] => "()".to_owned(),
        [single] => format!("({single},)"),
        items => format!("({})", items.join(", ")),
    }
}

fn dims_repr(dims: &[DimValue]) -> String {
    let items: Vec<String> = dims
        .iter()
        .map(|dim| match dim {
            DimValue::Static(value) => value.to_string(),
            DimValue::Dynamic(_) => "<dynamic>".to_owned(),
        })
        .collect();
    python_tuple_of_str(&items)
}

fn shape_repr(shape: &[BigInt]) -> String {
    let items: Vec<String> = shape.iter().map(ToString::to_string).collect();
    python_tuple_of_str(&items)
}

/// An integer/array indexer together with its aval shape.
#[derive(Clone, Debug)]
pub struct IndexerValue {
    value: CoreIrValue,
    shape: Vec<BigInt>,
}

impl IndexerValue {
    pub fn new(value: CoreIrValue, shape: Vec<BigInt>) -> Self {
        Self { value, shape }
    }

    /// Abstractify through the host-type registry.
    pub fn from_value(value: &CoreIrValue) -> Result<Self, SourceError> {
        let aval = typeof_value(value)?;
        let shape = aval
            .comparison()
            .map(|comparison| comparison.shape)
            .ok_or_else(|| {
                SourceError::new(
                    SourceErrorClass::TypeError,
                    format!(
                        "Cannot index with a value of unknown shape: {}",
                        value_source_repr(value)
                    ),
                )
            })?;
        Ok(Self {
            value: Arc::clone(value),
            shape,
        })
    }

    pub fn value(&self) -> &CoreIrValue {
        &self.value
    }

    pub fn shape(&self) -> &[BigInt] {
        &self.shape
    }

    fn repr(&self) -> String {
        value_source_repr(&self.value)
    }

    fn concrete_int(&self) -> Option<BigInt> {
        let any = &*self.value as &dyn Any;
        if let Some(value) = any.downcast_ref::<BigInt>() {
            return Some(value.clone());
        }
        if let Some(value) = any.downcast_ref::<i64>() {
            return Some(BigInt::from(*value));
        }
        if let Some(value) = any.downcast_ref::<i32>() {
            return Some(BigInt::from(*value));
        }
        if let Some(value) = any.downcast_ref::<u64>() {
            return Some(BigInt::from(*value));
        }
        if let Some(value) = any.downcast_ref::<usize>() {
            return Some(BigInt::from(*value));
        }
        None
    }
}

/// A user-supplied index component.
#[derive(Clone, Debug)]
pub enum DimIndexerInput {
    Ellipsis,
    Slice(PySliceSpec),
    DimSlice(Slice),
    Value(IndexerValue),
}

/// A concrete index component.
#[derive(Clone, Debug)]
pub enum DimIndexer {
    Int(IndexerValue),
    Slice(Slice),
}

impl DimIndexer {
    fn is_slice(&self) -> bool {
        matches!(self, Self::Slice(_))
    }
}

/// Source `unpack_ndindexer`.
pub fn unpack_ndindexer(indexer: &NDIndexer) -> (Vec<bool>, Vec<Slice>, Vec<IndexerValue>) {
    let mut is_int = Vec::with_capacity(indexer.indices.len());
    let mut slices = Vec::new();
    let mut ints = Vec::new();
    for index in &indexer.indices {
        match index {
            DimIndexer::Slice(slice) => {
                is_int.push(false);
                slices.push(slice.clone());
            }
            DimIndexer::Int(value) => {
                is_int.push(true);
                ints.push(value.clone());
            }
        }
    }
    (is_int, slices, ints)
}

fn static_dim(value: &DimValue) -> Option<BigInt> {
    match value {
        DimValue::Static(value) => Some(value.clone()),
        DimValue::Dynamic(_) => None,
    }
}

/// Source `_maybe_concretize` restricted to static dimensions and host
/// integers; dynamic values return `None` (the source returns `None` too).
fn maybe_concretize(value: &DimValue) -> Option<BigInt> {
    static_dim(value)
}

/// Source `NDIndexer`.
#[derive(Clone, Debug)]
pub struct NDIndexer {
    indices: Vec<DimIndexer>,
    shape: Vec<BigInt>,
    int_indexer_shape: Vec<DimValue>,
    validate: bool,
}

impl NDIndexer {
    /// Source `__post_init__` plus construction.
    pub fn new(
        indices: Vec<DimIndexer>,
        shape: Vec<BigInt>,
        int_indexer_shape: Vec<DimValue>,
        validate: bool,
    ) -> Result<Self, SourceError> {
        let indexer = Self {
            indices,
            shape,
            int_indexer_shape,
            validate,
        };
        if indexer.indices.len() != indexer.shape.len() {
            return Err(value_error(format!(
                "`indices` must be the same length as `Ref` shape.: {}.",
                indexer.repr()
            )));
        }
        if !validate {
            return Ok(indexer);
        }
        for (idx, dim) in indexer.indices.iter().zip(indexer.shape.iter()) {
            match idx {
                DimIndexer::Slice(slice) => {
                    if let Some(start) = maybe_concretize(&slice.start) {
                        if start >= *dim {
                            return Err(value_error(format!(
                                "Out of bound slice: start={start}, dim={dim}."
                            )));
                        }
                        if let Some(size) = maybe_concretize(&slice.size) {
                            let end = &start + (&size - BigInt::from(1)) * &slice.stride;
                            if end >= *dim {
                                return Err(value_error(format!(
                                    "Out of bound slice: start={start}, size={size}, \
                                     stride={}, dim={dim}.",
                                    slice.stride
                                )));
                            }
                        }
                    }
                }
                DimIndexer::Int(index_value) => {
                    let idx_shape = &index_value.shape;
                    if idx_shape.is_empty() {
                        if let Some(value) = index_value.concrete_int()
                            && value >= *dim
                        {
                            return Err(value_error(format!(
                                "Out of bound indexer: idx={value}, dim={dim}."
                            )));
                        }
                        continue;
                    }
                    if idx_shape.len() != indexer.int_indexer_shape.len() {
                        return Err(value_error(format!(
                            "Indexer must have rank {}: idx={} vs. int_indexer_shape={}",
                            idx_shape.len(),
                            index_value.repr(),
                            dims_repr(&indexer.int_indexer_shape)
                        )));
                    }
                    let static_shape: Option<Vec<usize>> = indexer
                        .int_indexer_shape
                        .iter()
                        .map(|dim| match dim {
                            DimValue::Static(value) => usize::try_from(value.clone()).ok(),
                            DimValue::Dynamic(_) => None,
                        })
                        .collect();
                    let static_idx: Option<Vec<usize>> = idx_shape
                        .iter()
                        .map(|dim| usize::try_from(dim.clone()).ok())
                        .collect();
                    if let (Some(left), Some(right)) = (static_idx, static_shape)
                        && broadcast_shapes_usize(&left, &right).is_none()
                    {
                        return Err(value_error(format!(
                            "Could not broadcast integer indexer: idx={} vs. int_indexer_shape={}",
                            index_value.repr(),
                            dims_repr(&indexer.int_indexer_shape)
                        )));
                    }
                }
            }
        }
        Ok(indexer)
    }

    /// Source dataclass `repr`.
    pub fn repr(&self) -> String {
        let indices: Vec<String> = self
            .indices
            .iter()
            .map(|index| match index {
                DimIndexer::Slice(slice) => format!(
                    "Slice(start={}, size={}, stride={})",
                    dim_repr(&slice.start),
                    dim_repr(&slice.size),
                    slice.stride
                ),
                DimIndexer::Int(value) => value.repr(),
            })
            .collect();
        format!(
            "NDIndexer(indices={}, shape={}, int_indexer_shape={})",
            python_tuple_of_str(&indices),
            shape_repr(&self.shape),
            dims_repr(&self.int_indexer_shape)
        )
    }

    pub fn indices(&self) -> &[DimIndexer] {
        &self.indices
    }

    pub fn shape(&self) -> &[BigInt] {
        &self.shape
    }

    pub fn int_indexer_shape(&self) -> &[DimValue] {
        &self.int_indexer_shape
    }

    pub fn validate(&self) -> bool {
        self.validate
    }

    /// Source `is_dynamic_size`.
    pub fn is_dynamic_size(&self) -> bool {
        self.indices.iter().any(|index| match index {
            DimIndexer::Slice(slice) => slice.is_dynamic_size(),
            DimIndexer::Int(_) => false,
        }) || self
            .int_indexer_shape
            .iter()
            .any(|dim| matches!(dim, DimValue::Dynamic(_)))
    }

    /// Source `from_indices_shape`.
    pub fn from_indices_shape(
        indices: &[DimIndexerInput],
        shape: &[BigInt],
    ) -> Result<Self, SourceError> {
        let mut indices: Vec<DimIndexerInput> = indices.to_vec();
        let ellipsis_positions: Vec<usize> = indices
            .iter()
            .enumerate()
            .filter(|(_, index)| matches!(index, DimIndexerInput::Ellipsis))
            .map(|(position, _)| position)
            .collect();
        if ellipsis_positions.len() > 1 {
            return Err(value_error("Only one ellipsis is supported."));
        }
        if let Some(position) = ellipsis_positions.first() {
            let fill = shape.len().saturating_sub(indices.len()) + 1;
            let replacement = vec![DimIndexerInput::Slice(PySliceSpec::default()); fill];
            indices.splice(*position..=*position, replacement);
        }
        if indices.len() > shape.len() {
            return Err(value_error(format!(
                "`indices` must not be longer than `shape`: indices={}, shape={}",
                indices.len(),
                shape_repr(shape)
            )));
        }
        while indices.len() < shape.len() {
            indices.push(DimIndexerInput::Slice(default_full_slice()));
        }

        let mut promoted = Vec::with_capacity(indices.len());
        for (index, dim) in indices.into_iter().zip(shape.iter()) {
            let promoted_index = match index {
                DimIndexerInput::Ellipsis => unreachable!("ellipsis expanded above"),
                DimIndexerInput::Slice(spec) => DimIndexer::Slice(Slice::from_slice(&spec, dim)?),
                DimIndexerInput::DimSlice(slice) => DimIndexer::Slice(slice),
                DimIndexerInput::Value(value) => DimIndexer::Int(value),
            };
            promoted.push(promoted_index);
        }

        if promoted.iter().all(DimIndexer::is_slice) {
            return Self::new(promoted, shape.to_vec(), Vec::new(), true);
        }

        let indexer_shapes: Vec<Vec<BigInt>> = promoted
            .iter()
            .filter_map(|index| match index {
                DimIndexer::Int(value) => Some(value.shape().to_vec()),
                DimIndexer::Slice(_) => None,
            })
            .collect();
        let int_indexer_shape = broadcast_indexer_shapes(&indexer_shapes).ok_or_else(|| {
            value_error(format!(
                "Cannot broadcast shapes for indexing: {}",
                python_tuple_of_str(
                    &indexer_shapes
                        .iter()
                        .map(|shape| shape_repr(shape))
                        .collect::<Vec<_>>()
                )
            ))
        })?;
        let int_indexer_shape: Vec<DimValue> = int_indexer_shape
            .into_iter()
            .map(DimValue::Static)
            .collect();
        Self::new(promoted, shape.to_vec(), int_indexer_shape, true)
    }

    /// Source `make_trivial_indexer`.
    pub fn make_trivial_indexer(shape: &[BigInt]) -> Result<Self, SourceError> {
        let indices: Vec<DimIndexerInput> = shape
            .iter()
            .map(|dim| {
                DimIndexerInput::Slice(PySliceSpec::new(
                    Some(BigInt::from(0)),
                    Some(dim.clone()),
                    None,
                ))
            })
            .collect();
        Self::from_indices_shape(&indices, shape)
    }

    /// Source `get_indexer_shape`.
    pub fn get_indexer_shape(&self) -> Vec<DimValue> {
        let (is_int, slice_indexers, _) = unpack_ndindexer(self);
        let slice_shape: Vec<DimValue> = slice_indexers
            .iter()
            .map(|slice| slice.size.clone())
            .collect();
        let contiguous = is_int
            .iter()
            .enumerate()
            .filter(|(_, flag)| **flag)
            .map(|(position, _)| position)
            .collect::<Vec<_>>()
            .windows(2)
            .all(|pair| pair[1] == pair[0] + 1);
        if !contiguous {
            let mut out = self.int_indexer_shape.clone();
            out.extend(slice_shape);
            return out;
        }
        if let Some(position) = is_int.iter().position(|flag| *flag) {
            let mut out = slice_shape[..position].to_vec();
            out.extend(self.int_indexer_shape.iter().cloned());
            out.extend(slice_shape[position..].iter().cloned());
            return out;
        }
        slice_shape
    }

    /// Source `get_indexer_shape_static`.
    pub fn get_indexer_shape_static(&self) -> Result<Vec<BigInt>, SourceError> {
        self.get_indexer_shape()
            .into_iter()
            .map(|dim| static_dim(&dim).ok_or_else(|| value_error("Indexer shape is not static")))
            .collect()
    }

    /// Source `_validate_sharding`.
    ///
    /// Explicit sharding specs are opaque handles in the port, so the source
    /// shape/spec comparison reports the provider boundary.
    fn validate_sharding(&self, sharding: &Option<CoreIrValue>) -> Result<(), CoreIrError> {
        if sharding.is_none() {
            return Ok(());
        }
        Err(CoreIrError::UnsupportedProvider {
            operation: "sharding spec indexing",
        })
    }
}

fn default_full_slice() -> PySliceSpec {
    PySliceSpec::default()
}

fn dim_repr(value: &DimValue) -> String {
    match value {
        DimValue::Static(value) => value.to_string(),
        DimValue::Dynamic(_) => "<dynamic>".to_owned(),
    }
}

fn broadcast_shapes_usize(left: &[usize], right: &[usize]) -> Option<Vec<usize>> {
    let rank = left.len().max(right.len());
    let mut out = vec![0usize; rank];
    for (offset, slot) in out.iter_mut().enumerate() {
        let left_index = offset + left.len();
        let right_index = offset + right.len();
        let a = if left_index < rank {
            1
        } else {
            left[left_index - rank]
        };
        let b = if right_index < rank {
            1
        } else {
            right[right_index - rank]
        };
        *slot = if a == b {
            a
        } else if a == 1 {
            b
        } else if b == 1 {
            a
        } else {
            return None;
        };
    }
    Some(out)
}

fn broadcast_indexer_shapes(shapes: &[Vec<BigInt>]) -> Option<Vec<BigInt>> {
    let mut result: Vec<BigInt> = Vec::new();
    for shape in shapes {
        let rank = shape.len().max(result.len());
        let mut out = vec![BigInt::from(1); rank];
        for (offset, slot) in out.iter_mut().enumerate() {
            let left_index = offset + result.len();
            let right_index = offset + shape.len();
            let a = if left_index < rank {
                BigInt::from(1)
            } else {
                result[left_index - rank].clone()
            };
            let b = if right_index < rank {
                BigInt::from(1)
            } else {
                shape[right_index - rank].clone()
            };
            *slot = if a == b {
                a
            } else if a == BigInt::from(1) {
                b
            } else if b == BigInt::from(1) {
                a
            } else {
                return None;
            };
        }
        result = out;
    }
    Some(result)
}

impl Transform for NDIndexer {
    fn transform_type(&self, x: &AbstractValueRef) -> Result<AbstractValueRef, CoreIrError> {
        let ref_kind = if x.concrete_type_id() == Some(std::any::TypeId::of::<AbstractRef>()) {
            x.ref_kind()
        } else {
            None
        };
        if let Some((inner, memory_space)) = x.ref_parts() {
            let transformed = self.transform_type(&inner)?;
            return AbstractRef::new(transformed, memory_space, ref_kind)
                .map(AbstractValueRef::new)
                .map_err(CoreIrError::Source);
        }
        if let Some(comparison) = x.comparison() {
            self.validate_sharding(&comparison.sharding)?;
            let out_shape = self.get_indexer_shape();
            if self.is_dynamic_size() {
                let aval = DShapedArray::new(out_shape, comparison.dtype, comparison.weak_type);
                return Ok(AbstractValueRef::new(aval));
            }
            let static_shape: Vec<BigInt> = out_shape
                .iter()
                .map(|dim| {
                    static_dim(dim).ok_or_else(|| CoreIrError::ValueError {
                        message: "Indexer shape is not static".to_owned(),
                    })
                })
                .collect::<Result<_, _>>()?;
            let updated = ShapedArray::new_with(
                static_shape,
                comparison.dtype,
                comparison.weak_type,
                comparison.sharding,
                comparison.manual_axis_type,
                comparison.memory_space,
                comparison.layout,
            );
            return Ok(AbstractValueRef::new(updated));
        }
        let repr = x
            .source_repr()
            .unwrap_or_else(|_| "<unavailable>".to_owned());
        Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            format!("Cannot transform type: {}", repr.trim()),
        )))
    }

    fn pretty_print(&self, context: &JaxprPpContext) -> pp::Doc {
        let docs: Vec<pp::Doc> = self
            .indices
            .iter()
            .zip(self.shape.iter())
            .map(|(index, dim)| match index {
                DimIndexer::Slice(slice) => pp_slice(context, dim, slice),
                DimIndexer::Int(value) => pp::text(value.repr(), None, None, None),
            })
            .collect();
        pp::concat(vec![
            pp::text("[", None, None, None),
            pp::join(pp::text(",", None, None, None), docs),
            pp::text("]", None, None, None),
        ])
    }
}

fn pp_slice(context: &JaxprPpContext, dim: &BigInt, slice: &Slice) -> pp::Doc {
    match (&slice.start, &slice.size) {
        (DimValue::Dynamic(start), size) => {
            let start_doc = pp::text(dynamic_repr(start), None, None, None);
            let size_doc = match size {
                DimValue::Dynamic(size) => pp::text(dynamic_repr(size), None, None, None),
                DimValue::Static(size) => pp::text(size.to_string(), None, None, None),
            };
            let _ = context;
            pp::concat(vec![
                start_doc.clone(),
                pp::text(":", None, None, None),
                start_doc,
                pp::text("+", None, None, None),
                size_doc,
            ])
        }
        (DimValue::Static(start), size) => {
            let start_str = if *start == BigInt::from(0) {
                String::new()
            } else {
                start.to_string()
            };
            match size {
                DimValue::Dynamic(size) => {
                    let _ = context;
                    let size_doc = pp::text(dynamic_repr(size), None, None, None);
                    if start_str.is_empty() {
                        pp::concat(vec![pp::text(":", None, None, None), size_doc])
                    } else {
                        pp::concat(vec![
                            pp::text(format!("{start_str}:{start_str}+"), None, None, None),
                            size_doc,
                        ])
                    }
                }
                DimValue::Static(size) => {
                    let end = start + size;
                    let end_str = if end == *dim {
                        String::new()
                    } else {
                        end.to_string()
                    };
                    pp::text(format!("{start_str}:{end_str}"), None, None, None)
                }
            }
        }
    }
}

fn dynamic_repr(value: &CoreIrValue) -> String {
    value_source_repr(value)
}

fn python_bool(value: bool) -> &'static str {
    if value { "True" } else { "False" }
}

/// Source `DShapedArray`: an aval with possibly-dynamic dimensions.
#[derive(Clone, Debug)]
pub struct DShapedArray {
    shape: Vec<DimValue>,
    dtype: DType,
    weak_type: bool,
}

impl DShapedArray {
    pub fn new(shape: Vec<DimValue>, dtype: DType, weak_type: bool) -> Self {
        Self {
            shape,
            dtype,
            weak_type,
        }
    }

    pub fn shape(&self) -> &[DimValue] {
        &self.shape
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn weak_type(&self) -> bool {
        self.weak_type
    }

    /// Source `update`.
    pub fn update(
        &self,
        shape: Option<Vec<DimValue>>,
        dtype: Option<DType>,
        weak_type: Option<bool>,
    ) -> Self {
        Self::new(
            shape.unwrap_or_else(|| self.shape.clone()),
            dtype.unwrap_or(self.dtype),
            weak_type.unwrap_or(self.weak_type),
        )
    }

    /// Source `ndim`.
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    /// Source `size`; dynamic dimensions make the size unavailable.
    pub fn size(&self) -> Option<BigInt> {
        if self
            .shape
            .iter()
            .any(|dim| matches!(dim, DimValue::Static(value) if *value == BigInt::from(0)))
        {
            return Some(BigInt::from(0));
        }
        self.shape
            .iter()
            .map(static_dim)
            .try_fold(BigInt::from(1), |product, dim| dim.map(|dim| product * dim))
    }

    /// Source `_len`.
    pub fn len(&self) -> Result<DimValue, SourceError> {
        self.shape
            .first()
            .cloned()
            .ok_or_else(|| SourceError::new(SourceErrorClass::TypeError, "len() of unsized object"))
    }

    /// Source `str_short`.
    pub fn str_short(&self) -> String {
        format!(
            "DShapedArray(shape={}, dtype={}, weak_type={})",
            dims_repr(&self.shape),
            self.dtype,
            python_bool(self.weak_type)
        )
    }

    /// Source `__repr__`.
    pub fn repr(&self) -> String {
        let weak = if self.weak_type {
            ", weak_type=True"
        } else {
            ""
        };
        format!("DShapedArray({}{weak})", self.str_short())
    }

    /// Source `__str__`.
    pub fn str_value(&self) -> String {
        let weak = if self.weak_type { "~" } else { "" };
        format!("{weak}{}", self.str_short())
    }
}

impl fmt::Display for DShapedArray {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.str_value())
    }
}

impl PartialEq for DShapedArray {
    fn eq(&self, other: &Self) -> bool {
        self.dtype == other.dtype
            && self.weak_type == other.weak_type
            && self.shape.len() == other.shape.len()
            && self
                .shape
                .iter()
                .zip(other.shape.iter())
                .all(|(left, right)| match (left, right) {
                    (DimValue::Static(a), DimValue::Static(b)) => a == b,
                    (DimValue::Dynamic(a), DimValue::Dynamic(b)) => Arc::ptr_eq(a, b),
                    _ => false,
                })
    }
}

impl Eq for DShapedArray {}

impl Hash for DShapedArray {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.dtype.hash(state);
        self.weak_type.hash(state);
        for dim in &self.shape {
            match dim {
                DimValue::Static(value) => value.hash(state),
                DimValue::Dynamic(value) => (Arc::as_ptr(value) as *const () as usize).hash(state),
            }
        }
    }
}

impl AbstractValue for DShapedArray {
    fn concrete_type_id(&self) -> Option<std::any::TypeId> {
        Some(std::any::TypeId::of::<DShapedArray>())
    }

    fn weak_type(&self) -> Option<bool> {
        Some(self.weak_type)
    }

    fn str_short(
        &self,
        _short_dtypes: bool,
        _mesh_axis_types: bool,
    ) -> Result<String, SourceError> {
        Ok(self.str_short())
    }

    fn source_repr(&self) -> Result<String, SourceError> {
        Ok(self.repr())
    }

    fn update(&self, kwargs: &[(String, CoreIrValue)]) -> Result<AbstractValueRef, CoreIrError> {
        let mut dtype = None;
        let mut weak_type = None;
        for (key, value) in kwargs {
            match key.as_str() {
                "dtype" => {
                    if let Some(value) = (&**value as &dyn Any).downcast_ref::<DType>() {
                        dtype = Some(*value);
                    }
                }
                "weak_type" => {
                    weak_type = (&**value as &dyn Any).downcast_ref::<bool>().copied();
                }
                other => {
                    return Err(CoreIrError::Source(SourceError::new(
                        SourceErrorClass::TypeError,
                        format!("unexpected update keyword: {other}"),
                    )));
                }
            }
        }
        Ok(AbstractValueRef::new(self.update(None, dtype, weak_type)))
    }

    fn update_weak_type(&self, weak_type: bool) -> Option<AbstractValueRef> {
        if self.weak_type == weak_type {
            return None;
        }
        Some(AbstractValueRef::new(self.update(
            None,
            None,
            Some(weak_type),
        )))
    }

    fn dynamic_shape(&self) -> Option<Vec<CoreIrValue>> {
        Some(
            self.shape
                .iter()
                .map(|dim| match dim {
                    DimValue::Static(value) => Arc::new(value.clone()) as CoreIrValue,
                    DimValue::Dynamic(value) => Arc::clone(value),
                })
                .collect(),
        )
    }

    fn lo_ty(&self) -> Option<Vec<AbstractValueRef>> {
        Some(vec![AbstractValueRef::new(self.clone())])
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
            _ => Err(CoreIrError::ValueError {
                message: "too many values to unpack (expected 1)".to_owned(),
            }),
        }
    }
}
