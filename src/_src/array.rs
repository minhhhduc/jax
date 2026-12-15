//! Concrete host/device `Array` runtime and unified [`ArrayRuntimeProvider`]
//! bridging concrete tensors cleanly across core IR, partial evaluation,
//! autodiff, batching (`vmap`), and stage lowering/execution.

use std::any::{Any, TypeId};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Once};

use super::abstract_arrays::AbstractifyHostValue;
use super::ad_util::{self, AdUtilProvider, SymbolicZero, Zero};
use super::api::ApiDiffProvider;
use super::core::{
    AbstractValueRef, CoreIrError, CoreIrValue, EvalOutput, Jaxpr, JaxprConstructionRuntime,
    JaxprEqn, JaxprEqnContext, JaxprEqnContextProvider, JaxprEvalProvider, JaxprParams, JaxprTuple,
    PrimitiveRef, ShapedArray, SourceError, SourceErrorClass, TraceRef,
};
use super::dtypes::{DType, DTypeKind, DtypeConfig};
use super::interpreters::ad::{self, AdProvider, JVPTracer, LinearizeTracer};
use super::interpreters::batching::{
    self, BatchProvider, BatchTrace, BatchTracer, bind_batch_primitive_with_parent,
};
use super::interpreters::partial_eval::{
    DynamicJaxprTracer, JaxprTracer, PartialEvalRuntime, PartialEvalValueProvider,
};
use super::stages::{CompilerOptions, Executable, Lowering, LoweringBackend, Traced};

static ARRAY_REGISTRATION_ONCE: Once = Once::new();

#[derive(Debug)]
struct DefaultEqnCtxProvider;

impl JaxprEqnContextProvider for DefaultEqnCtxProvider {
    fn current_xla_metadata(&self) -> Result<Option<Vec<(String, CoreIrValue)>>, SourceError> {
        Ok(None)
    }

    fn jaxpr_eqn_ctx_values(&self) -> Result<Vec<CoreIrValue>, SourceError> {
        Ok(Vec::new())
    }
}

/// Dense row-major backing buffer for [`Array`].
#[derive(Clone, Debug, PartialEq)]
pub enum ArrayData {
    Bool(Vec<bool>),
    Int8(Vec<i8>),
    Int16(Vec<i16>),
    Int32(Vec<i32>),
    Int64(Vec<i64>),
    Uint8(Vec<u8>),
    Uint16(Vec<u16>),
    Uint32(Vec<u32>),
    Uint64(Vec<u64>),
    Float32(Vec<f32>),
    Float64(Vec<f64>),
    Complex64(Vec<[f32; 2]>),
    Complex128(Vec<[f64; 2]>),
}

impl ArrayData {
    pub fn len(&self) -> usize {
        match self {
            Self::Bool(v) => v.len(),
            Self::Int8(v) => v.len(),
            Self::Int16(v) => v.len(),
            Self::Int32(v) => v.len(),
            Self::Int64(v) => v.len(),
            Self::Uint8(v) => v.len(),
            Self::Uint16(v) => v.len(),
            Self::Uint32(v) => v.len(),
            Self::Uint64(v) => v.len(),
            Self::Float32(v) => v.len(),
            Self::Float64(v) => v.len(),
            Self::Complex64(v) => v.len(),
            Self::Complex128(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn natural_dtype(&self) -> DType {
        match self {
            Self::Bool(_) => DType::Bool,
            Self::Int8(_) => DType::Int8,
            Self::Int16(_) => DType::Int16,
            Self::Int32(_) => DType::Int32,
            Self::Int64(_) => DType::Int64,
            Self::Uint8(_) => DType::Uint8,
            Self::Uint16(_) => DType::Uint16,
            Self::Uint32(_) => DType::Uint32,
            Self::Uint64(_) => DType::Uint64,
            Self::Float32(_) => DType::Float32,
            Self::Float64(_) => DType::Float64,
            Self::Complex64(_) => DType::Complex64,
            Self::Complex128(_) => DType::Complex128,
        }
    }

    fn zeros(len: usize, dtype: DType) -> Result<Self, SourceError> {
        Ok(match dtype {
            DType::Bool => Self::Bool(vec![false; len]),
            DType::Int1 | DType::Int2 | DType::Int4 | DType::Int8 => Self::Int8(vec![0; len]),
            DType::Int16 => Self::Int16(vec![0; len]),
            DType::Int32 => Self::Int32(vec![0; len]),
            DType::Int64 => Self::Int64(vec![0; len]),
            DType::Uint1 | DType::Uint2 | DType::Uint4 | DType::Uint8 => Self::Uint8(vec![0; len]),
            DType::Uint16 => Self::Uint16(vec![0; len]),
            DType::Uint32 => Self::Uint32(vec![0; len]),
            DType::Uint64 => Self::Uint64(vec![0; len]),
            DType::Bfloat16
            | DType::Float16
            | DType::Float32
            | DType::Float4E2M1Fn
            | DType::Float6E2M3Fn
            | DType::Float6E3M2Fn
            | DType::Float8E3M4
            | DType::Float8E4M3
            | DType::Float8E4M3B11Fnuz
            | DType::Float8E4M3Fn
            | DType::Float8E4M3Fnuz
            | DType::Float8E5M2
            | DType::Float8E5M2Fnuz
            | DType::Float8E5M3Fnu
            | DType::Float8E8M0Fnu => Self::Float32(vec![0.0; len]),
            DType::Float64 => Self::Float64(vec![0.0; len]),
            DType::Bcomplex32 | DType::Complex32 | DType::Complex64 => {
                Self::Complex64(vec![[0.0, 0.0]; len])
            }
            DType::Complex128 => Self::Complex128(vec![[0.0, 0.0]; len]),
            DType::Float0 | DType::String => {
                return Err(SourceError::new(
                    SourceErrorClass::TypeError,
                    format!("cannot allocate dense buffer for {dtype:?}"),
                ));
            }
        })
    }

    fn ones(len: usize, dtype: DType) -> Result<Self, SourceError> {
        Ok(match dtype {
            DType::Bool => Self::Bool(vec![true; len]),
            DType::Int1 | DType::Int2 | DType::Int4 | DType::Int8 => Self::Int8(vec![1; len]),
            DType::Int16 => Self::Int16(vec![1; len]),
            DType::Int32 => Self::Int32(vec![1; len]),
            DType::Int64 => Self::Int64(vec![1; len]),
            DType::Uint1 | DType::Uint2 | DType::Uint4 | DType::Uint8 => Self::Uint8(vec![1; len]),
            DType::Uint16 => Self::Uint16(vec![1; len]),
            DType::Uint32 => Self::Uint32(vec![1; len]),
            DType::Uint64 => Self::Uint64(vec![1; len]),
            DType::Bfloat16
            | DType::Float16
            | DType::Float32
            | DType::Float4E2M1Fn
            | DType::Float6E2M3Fn
            | DType::Float6E3M2Fn
            | DType::Float8E3M4
            | DType::Float8E4M3
            | DType::Float8E4M3B11Fnuz
            | DType::Float8E4M3Fn
            | DType::Float8E4M3Fnuz
            | DType::Float8E5M2
            | DType::Float8E5M2Fnuz
            | DType::Float8E5M3Fnu
            | DType::Float8E8M0Fnu => Self::Float32(vec![1.0; len]),
            DType::Float64 => Self::Float64(vec![1.0; len]),
            DType::Bcomplex32 | DType::Complex32 | DType::Complex64 => {
                Self::Complex64(vec![[1.0, 0.0]; len])
            }
            DType::Complex128 => Self::Complex128(vec![[1.0, 0.0]; len]),
            DType::Float0 | DType::String => {
                return Err(SourceError::new(
                    SourceErrorClass::TypeError,
                    format!("cannot allocate dense ones buffer for {dtype:?}"),
                ));
            }
        })
    }

    pub fn to_f64_vec(&self) -> Vec<f64> {
        match self {
            Self::Bool(v) => v.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect(),
            Self::Int8(v) => v.iter().map(|&x| f64::from(x)).collect(),
            Self::Int16(v) => v.iter().map(|&x| f64::from(x)).collect(),
            Self::Int32(v) => v.iter().map(|&x| f64::from(x)).collect(),
            Self::Int64(v) => v.iter().map(|&x| x as f64).collect(),
            Self::Uint8(v) => v.iter().map(|&x| f64::from(x)).collect(),
            Self::Uint16(v) => v.iter().map(|&x| f64::from(x)).collect(),
            Self::Uint32(v) => v.iter().map(|&x| f64::from(x)).collect(),
            Self::Uint64(v) => v.iter().map(|&x| x as f64).collect(),
            Self::Float32(v) => v.iter().map(|&x| f64::from(x)).collect(),
            Self::Float64(v) => v.clone(),
            Self::Complex64(v) => v.iter().map(|&[re, _]| f64::from(re)).collect(),
            Self::Complex128(v) => v.iter().map(|&[re, _]| re).collect(),
        }
    }

    pub fn to_c128_vec(&self) -> Vec<[f64; 2]> {
        match self {
            Self::Complex64(v) => v
                .iter()
                .map(|&[re, im]| [f64::from(re), f64::from(im)])
                .collect(),
            Self::Complex128(v) => v.clone(),
            other => other.to_f64_vec().into_iter().map(|re| [re, 0.0]).collect(),
        }
    }

    pub fn to_i64_vec(&self) -> Vec<i64> {
        match self {
            Self::Bool(v) => v.iter().map(|&b| i64::from(b)).collect(),
            Self::Int8(v) => v.iter().map(|&x| i64::from(x)).collect(),
            Self::Int16(v) => v.iter().map(|&x| i64::from(x)).collect(),
            Self::Int32(v) => v.iter().map(|&x| i64::from(x)).collect(),
            Self::Int64(v) => v.clone(),
            Self::Uint8(v) => v.iter().map(|&x| i64::from(x)).collect(),
            Self::Uint16(v) => v.iter().map(|&x| i64::from(x)).collect(),
            Self::Uint32(v) => v.iter().map(|&x| i64::from(x)).collect(),
            Self::Uint64(v) => v.iter().map(|&x| x as i64).collect(),
            Self::Float32(v) => v.iter().map(|&x| x as i64).collect(),
            Self::Float64(v) => v.iter().map(|&x| x as i64).collect(),
            Self::Complex64(v) => v.iter().map(|&[re, _]| re as i64).collect(),
            Self::Complex128(v) => v.iter().map(|&[re, _]| re as i64).collect(),
        }
    }

    pub fn to_u64_vec(&self) -> Vec<u64> {
        match self {
            Self::Bool(v) => v.iter().map(|&b| u64::from(b)).collect(),
            Self::Int8(v) => v.iter().map(|&x| x as u64).collect(),
            Self::Int16(v) => v.iter().map(|&x| x as u64).collect(),
            Self::Int32(v) => v.iter().map(|&x| x as u64).collect(),
            Self::Int64(v) => v.iter().map(|&x| x as u64).collect(),
            Self::Uint8(v) => v.iter().map(|&x| u64::from(x)).collect(),
            Self::Uint16(v) => v.iter().map(|&x| u64::from(x)).collect(),
            Self::Uint32(v) => v.iter().map(|&x| u64::from(x)).collect(),
            Self::Uint64(v) => v.clone(),
            Self::Float32(v) => v.iter().map(|&x| x as i64 as u64).collect(),
            Self::Float64(v) => v.iter().map(|&x| x as i64 as u64).collect(),
            Self::Complex64(v) => v.iter().map(|&[re, _]| re as i64 as u64).collect(),
            Self::Complex128(v) => v.iter().map(|&[re, _]| re as i64 as u64).collect(),
        }
    }

    pub fn to_bool_vec(&self) -> Vec<bool> {
        match self {
            Self::Bool(v) => v.clone(),
            Self::Int8(v) => v.iter().map(|&x| x != 0).collect(),
            Self::Int16(v) => v.iter().map(|&x| x != 0).collect(),
            Self::Int32(v) => v.iter().map(|&x| x != 0).collect(),
            Self::Int64(v) => v.iter().map(|&x| x != 0).collect(),
            Self::Uint8(v) => v.iter().map(|&x| x != 0).collect(),
            Self::Uint16(v) => v.iter().map(|&x| x != 0).collect(),
            Self::Uint32(v) => v.iter().map(|&x| x != 0).collect(),
            Self::Uint64(v) => v.iter().map(|&x| x != 0).collect(),
            Self::Float32(v) => v.iter().map(|&x| x != 0.0).collect(),
            Self::Float64(v) => v.iter().map(|&x| x != 0.0).collect(),
            Self::Complex64(v) => v.iter().map(|&[re, im]| re != 0.0 || im != 0.0).collect(),
            Self::Complex128(v) => v.iter().map(|&[re, im]| re != 0.0 || im != 0.0).collect(),
        }
    }

    pub fn from_c128_vec(values: &[[f64; 2]], dtype: DType) -> Result<Self, SourceError> {
        Ok(match dtype {
            DType::Bool => Self::Bool(values.iter().map(|&[r, i]| r != 0.0 || i != 0.0).collect()),
            DType::Int1 | DType::Int2 | DType::Int4 | DType::Int8 => {
                Self::Int8(values.iter().map(|&[r, _]| (r as i64) as i8).collect())
            }
            DType::Int16 => Self::Int16(values.iter().map(|&[r, _]| (r as i64) as i16).collect()),
            DType::Int32 => Self::Int32(values.iter().map(|&[r, _]| (r as i64) as i32).collect()),
            DType::Int64 => Self::Int64(values.iter().map(|&[r, _]| r as i64).collect()),
            DType::Uint1 | DType::Uint2 | DType::Uint4 | DType::Uint8 => {
                Self::Uint8(values.iter().map(|&[r, _]| (r as u64) as u8).collect())
            }
            DType::Uint16 => Self::Uint16(values.iter().map(|&[r, _]| (r as u64) as u16).collect()),
            DType::Uint32 => Self::Uint32(values.iter().map(|&[r, _]| (r as u64) as u32).collect()),
            DType::Uint64 => Self::Uint64(values.iter().map(|&[r, _]| r as u64).collect()),
            DType::Bfloat16
            | DType::Float16
            | DType::Float32
            | DType::Float4E2M1Fn
            | DType::Float6E2M3Fn
            | DType::Float6E3M2Fn
            | DType::Float8E3M4
            | DType::Float8E4M3
            | DType::Float8E4M3B11Fnuz
            | DType::Float8E4M3Fn
            | DType::Float8E4M3Fnuz
            | DType::Float8E5M2
            | DType::Float8E5M2Fnuz
            | DType::Float8E5M3Fnu
            | DType::Float8E8M0Fnu => {
                Self::Float32(values.iter().map(|&[r, _]| r as f32).collect())
            }
            DType::Float64 => Self::Float64(values.iter().map(|&[r, _]| r).collect()),
            DType::Bcomplex32 | DType::Complex32 | DType::Complex64 => {
                Self::Complex64(values.iter().map(|&[r, i]| [r as f32, i as f32]).collect())
            }
            DType::Complex128 => Self::Complex128(values.to_vec()),
            DType::Float0 | DType::String => {
                return Err(SourceError::new(
                    SourceErrorClass::TypeError,
                    format!("cannot construct ArrayData for {dtype:?}"),
                ));
            }
        })
    }

    pub fn from_f64_vec(values: &[f64], dtype: DType) -> Result<Self, SourceError> {
        let pairs: Vec<[f64; 2]> = values.iter().map(|&r| [r, 0.0]).collect();
        Self::from_c128_vec(&pairs, dtype)
    }

    pub fn from_i64_vec(values: &[i64], dtype: DType) -> Result<Self, SourceError> {
        Ok(match dtype {
            DType::Int1 | DType::Int2 | DType::Int4 | DType::Int8 => {
                Self::Int8(values.iter().map(|&x| x as i8).collect())
            }
            DType::Int16 => Self::Int16(values.iter().map(|&x| x as i16).collect()),
            DType::Int32 => Self::Int32(values.iter().map(|&x| x as i32).collect()),
            DType::Int64 => Self::Int64(values.to_vec()),
            DType::Uint1 | DType::Uint2 | DType::Uint4 | DType::Uint8 => {
                Self::Uint8(values.iter().map(|&x| x as u8).collect())
            }
            DType::Uint16 => Self::Uint16(values.iter().map(|&x| x as u16).collect()),
            DType::Uint32 => Self::Uint32(values.iter().map(|&x| x as u32).collect()),
            DType::Uint64 => Self::Uint64(values.iter().map(|&x| x as u64).collect()),
            DType::Bool => Self::Bool(values.iter().map(|&x| x != 0).collect()),
            other => {
                let floats: Vec<f64> = values.iter().map(|&x| x as f64).collect();
                Self::from_f64_vec(&floats, other)?
            }
        })
    }

    pub fn from_u64_vec(values: &[u64], dtype: DType) -> Result<Self, SourceError> {
        Ok(match dtype {
            DType::Uint1 | DType::Uint2 | DType::Uint4 | DType::Uint8 => {
                Self::Uint8(values.iter().map(|&x| x as u8).collect())
            }
            DType::Uint16 => Self::Uint16(values.iter().map(|&x| x as u16).collect()),
            DType::Uint32 => Self::Uint32(values.iter().map(|&x| x as u32).collect()),
            DType::Uint64 => Self::Uint64(values.to_vec()),
            DType::Int1 | DType::Int2 | DType::Int4 | DType::Int8 => {
                Self::Int8(values.iter().map(|&x| x as i8).collect())
            }
            DType::Int16 => Self::Int16(values.iter().map(|&x| x as i16).collect()),
            DType::Int32 => Self::Int32(values.iter().map(|&x| x as i32).collect()),
            DType::Int64 => Self::Int64(values.iter().map(|&x| x as i64).collect()),
            DType::Bool => Self::Bool(values.iter().map(|&x| x != 0).collect()),
            other => {
                let floats: Vec<f64> = values.iter().map(|&x| x as f64).collect();
                Self::from_f64_vec(&floats, other)?
            }
        })
    }

    fn copy_element(&self, src_idx: usize, out: &mut Self) {
        match (self, out) {
            (Self::Bool(s), Self::Bool(d)) => d.push(s[src_idx]),
            (Self::Int8(s), Self::Int8(d)) => d.push(s[src_idx]),
            (Self::Int16(s), Self::Int16(d)) => d.push(s[src_idx]),
            (Self::Int32(s), Self::Int32(d)) => d.push(s[src_idx]),
            (Self::Int64(s), Self::Int64(d)) => d.push(s[src_idx]),
            (Self::Uint8(s), Self::Uint8(d)) => d.push(s[src_idx]),
            (Self::Uint16(s), Self::Uint16(d)) => d.push(s[src_idx]),
            (Self::Uint32(s), Self::Uint32(d)) => d.push(s[src_idx]),
            (Self::Uint64(s), Self::Uint64(d)) => d.push(s[src_idx]),
            (Self::Float32(s), Self::Float32(d)) => d.push(s[src_idx]),
            (Self::Float64(s), Self::Float64(d)) => d.push(s[src_idx]),
            (Self::Complex64(s), Self::Complex64(d)) => d.push(s[src_idx]),
            (Self::Complex128(s), Self::Complex128(d)) => d.push(s[src_idx]),
            _ => unreachable!("mismatched ArrayData variants in copy_element"),
        }
    }

    fn empty_like(&self, cap: usize) -> Self {
        match self {
            Self::Bool(_) => Self::Bool(Vec::with_capacity(cap)),
            Self::Int8(_) => Self::Int8(Vec::with_capacity(cap)),
            Self::Int16(_) => Self::Int16(Vec::with_capacity(cap)),
            Self::Int32(_) => Self::Int32(Vec::with_capacity(cap)),
            Self::Int64(_) => Self::Int64(Vec::with_capacity(cap)),
            Self::Uint8(_) => Self::Uint8(Vec::with_capacity(cap)),
            Self::Uint16(_) => Self::Uint16(Vec::with_capacity(cap)),
            Self::Uint32(_) => Self::Uint32(Vec::with_capacity(cap)),
            Self::Uint64(_) => Self::Uint64(Vec::with_capacity(cap)),
            Self::Float32(_) => Self::Float32(Vec::with_capacity(cap)),
            Self::Float64(_) => Self::Float64(Vec::with_capacity(cap)),
            Self::Complex64(_) => Self::Complex64(Vec::with_capacity(cap)),
            Self::Complex128(_) => Self::Complex128(Vec::with_capacity(cap)),
        }
    }
}

fn shape_numel(shape: &[usize]) -> Result<usize, SourceError> {
    shape.iter().try_fold(1usize, |acc, &d| {
        acc.checked_mul(d).ok_or_else(|| {
            SourceError::new(SourceErrorClass::OverflowError, "array shape size overflow")
        })
    })
}

pub fn row_major_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1].saturating_mul(shape[i + 1]);
    }
    strides
}

pub fn flat_to_coords(mut idx: usize, shape: &[usize]) -> Vec<usize> {
    let mut coords = vec![0usize; shape.len()];
    for i in (0..shape.len()).rev() {
        let d = shape[i];
        coords[i] = idx.checked_rem(d).unwrap_or(0);
        idx = idx.checked_div(d).unwrap_or(0);
    }
    coords
}

fn sum_reduce_with_map<T: Copy>(
    vals: &[T],
    shape: &[usize],
    reduce_mask: &[bool],
    out_size: usize,
    out_strides: &[usize],
    zero: T,
    combine: impl Fn(T, T) -> T,
) -> Vec<T> {
    let mut acc = vec![zero; out_size];
    for (flat, &val) in vals.iter().enumerate() {
        let in_coords = flat_to_coords(flat, shape);
        let mut out_idx = 0usize;
        let mut k = 0usize;
        for (ax, &c) in in_coords.iter().enumerate() {
            if !reduce_mask[ax] {
                out_idx += c * out_strides[k];
                k += 1;
            }
        }
        acc[out_idx] = combine(acc[out_idx], val);
    }
    acc
}

/// Concrete immutable multi-dimensional array carrying dtype, weak_type, and lifetime state.
#[derive(Clone, Debug)]
pub struct Array {
    shape: Vec<usize>,
    dtype: DType,
    weak_type: bool,
    data: Arc<ArrayData>,
    deleted: Arc<AtomicBool>,
}

impl Array {
    pub fn from_data(
        shape: Vec<usize>,
        dtype: DType,
        weak_type: bool,
        data: ArrayData,
    ) -> Result<Self, SourceError> {
        let expected = shape_numel(&shape)?;
        if data.len() != expected {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                format!(
                    "cannot create Array of shape {shape:?} (size {expected}) from buffer of len {}",
                    data.len()
                ),
            ));
        }
        Ok(Self {
            shape,
            dtype,
            weak_type,
            data: Arc::new(data),
            deleted: Arc::new(AtomicBool::new(false)),
        })
    }

    pub fn from_scalar_f32(v: f32) -> Self {
        Self {
            shape: Vec::new(),
            dtype: DType::Float32,
            weak_type: false,
            data: Arc::new(ArrayData::Float32(vec![v])),
            deleted: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn from_scalar_f64(v: f64) -> Self {
        Self {
            shape: Vec::new(),
            dtype: DType::Float64,
            weak_type: false,
            data: Arc::new(ArrayData::Float64(vec![v])),
            deleted: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn from_scalar_i32(v: i32) -> Self {
        Self {
            shape: Vec::new(),
            dtype: DType::Int32,
            weak_type: false,
            data: Arc::new(ArrayData::Int32(vec![v])),
            deleted: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn from_scalar_i64(v: i64) -> Self {
        Self {
            shape: Vec::new(),
            dtype: DType::Int64,
            weak_type: false,
            data: Arc::new(ArrayData::Int64(vec![v])),
            deleted: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn from_scalar_u32(v: u32) -> Self {
        Self {
            shape: Vec::new(),
            dtype: DType::Uint32,
            weak_type: false,
            data: Arc::new(ArrayData::Uint32(vec![v])),
            deleted: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn from_scalar_u64(v: u64) -> Self {
        Self {
            shape: Vec::new(),
            dtype: DType::Uint64,
            weak_type: false,
            data: Arc::new(ArrayData::Uint64(vec![v])),
            deleted: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn from_scalar_bool(v: bool) -> Self {
        Self {
            shape: Vec::new(),
            dtype: DType::Bool,
            weak_type: false,
            data: Arc::new(ArrayData::Bool(vec![v])),
            deleted: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn from_scalar_c64(re: f32, im: f32) -> Self {
        Self {
            shape: Vec::new(),
            dtype: DType::Complex64,
            weak_type: false,
            data: Arc::new(ArrayData::Complex64(vec![[re, im]])),
            deleted: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn from_scalar_c128(re: f64, im: f64) -> Self {
        Self {
            shape: Vec::new(),
            dtype: DType::Complex128,
            weak_type: false,
            data: Arc::new(ArrayData::Complex128(vec![[re, im]])),
            deleted: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn from_vec_f32(shape: Vec<usize>, data: Vec<f32>) -> Result<Self, SourceError> {
        Self::from_data(shape, DType::Float32, false, ArrayData::Float32(data))
    }

    pub fn from_vec_f64(shape: Vec<usize>, data: Vec<f64>) -> Result<Self, SourceError> {
        Self::from_data(shape, DType::Float64, false, ArrayData::Float64(data))
    }

    pub fn from_vec_i32(shape: Vec<usize>, data: Vec<i32>) -> Result<Self, SourceError> {
        Self::from_data(shape, DType::Int32, false, ArrayData::Int32(data))
    }

    pub fn from_vec_i64(shape: Vec<usize>, data: Vec<i64>) -> Result<Self, SourceError> {
        Self::from_data(shape, DType::Int64, false, ArrayData::Int64(data))
    }

    pub fn from_vec_u32(shape: Vec<usize>, data: Vec<u32>) -> Result<Self, SourceError> {
        Self::from_data(shape, DType::Uint32, false, ArrayData::Uint32(data))
    }

    pub fn from_vec_u64(shape: Vec<usize>, data: Vec<u64>) -> Result<Self, SourceError> {
        Self::from_data(shape, DType::Uint64, false, ArrayData::Uint64(data))
    }

    pub fn from_vec_bool(shape: Vec<usize>, data: Vec<bool>) -> Result<Self, SourceError> {
        Self::from_data(shape, DType::Bool, false, ArrayData::Bool(data))
    }

    pub fn from_vec_c64(shape: Vec<usize>, data: Vec<[f32; 2]>) -> Result<Self, SourceError> {
        Self::from_data(shape, DType::Complex64, false, ArrayData::Complex64(data))
    }

    pub fn from_vec_c128(shape: Vec<usize>, data: Vec<[f64; 2]>) -> Result<Self, SourceError> {
        Self::from_data(shape, DType::Complex128, false, ArrayData::Complex128(data))
    }

    pub fn zeros(shape: &[usize], dtype: DType) -> Result<Self, SourceError> {
        let n = shape_numel(shape)?;
        let data = ArrayData::zeros(n, dtype)?;
        Self::from_data(shape.to_vec(), dtype, false, data)
    }

    pub fn ones(shape: &[usize], dtype: DType) -> Result<Self, SourceError> {
        let n = shape_numel(shape)?;
        let data = ArrayData::ones(n, dtype)?;
        Self::from_data(shape.to_vec(), dtype, false, data)
    }

    pub fn full_f64(shape: &[usize], value: f64, dtype: DType) -> Result<Self, SourceError> {
        let n = shape_numel(shape)?;
        let data = ArrayData::from_f64_vec(&vec![value; n], dtype)?;
        Self::from_data(shape.to_vec(), dtype, false, data)
    }

    pub fn with_weak_type(mut self, weak_type: bool) -> Self {
        self.weak_type = weak_type;
        self
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    pub fn size(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn weak_type(&self) -> bool {
        self.weak_type
    }

    pub fn aval(&self) -> ShapedArray {
        ShapedArray::new(self.shape.clone(), self.dtype, self.weak_type)
    }

    pub fn data(&self) -> &ArrayData {
        &self.data
    }

    pub fn delete(&self) {
        self.deleted.store(true, Ordering::SeqCst);
    }

    pub fn is_deleted(&self) -> bool {
        self.deleted.load(Ordering::SeqCst)
    }

    pub fn check_live(&self) -> Result<(), SourceError> {
        if self.is_deleted() {
            return Err(SourceError::new(
                SourceErrorClass::RuntimeError,
                "Array has been deleted.",
            ));
        }
        Ok(())
    }

    pub fn to_f64_vec(&self) -> Result<Vec<f64>, SourceError> {
        self.check_live()?;
        Ok(self.data.to_f64_vec())
    }

    pub fn to_i64_vec(&self) -> Result<Vec<i64>, SourceError> {
        self.check_live()?;
        Ok(self.data.to_i64_vec())
    }

    pub fn to_u64_vec(&self) -> Result<Vec<u64>, SourceError> {
        self.check_live()?;
        Ok(self.data.to_u64_vec())
    }

    pub fn to_bool_vec(&self) -> Result<Vec<bool>, SourceError> {
        self.check_live()?;
        Ok(self.data.to_bool_vec())
    }

    pub fn to_c128_vec(&self) -> Result<Vec<[f64; 2]>, SourceError> {
        self.check_live()?;
        Ok(self.data.to_c128_vec())
    }

    pub fn item_f64(&self) -> Result<f64, SourceError> {
        self.check_live()?;
        if self.size() != 1 {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                format!(
                    "can only convert size-1 Array to scalar, got shape {:?}",
                    self.shape
                ),
            ));
        }
        Ok(self.data.to_f64_vec()[0])
    }

    pub fn item_i64(&self) -> Result<i64, SourceError> {
        self.check_live()?;
        if self.size() != 1 {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                format!(
                    "can only convert size-1 Array to scalar, got shape {:?}",
                    self.shape
                ),
            ));
        }
        Ok(self.data.to_i64_vec()[0])
    }

    pub fn item_bool(&self) -> Result<bool, SourceError> {
        self.check_live()?;
        if self.size() != 1 {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                format!(
                    "can only convert size-1 Array to scalar, got shape {:?}",
                    self.shape
                ),
            ));
        }
        Ok(self.data.to_bool_vec()[0])
    }

    pub fn cast(&self, target_dtype: DType, weak_type: bool) -> Result<Self, SourceError> {
        self.check_live()?;
        if self.dtype == target_dtype && self.data.natural_dtype() == target_dtype {
            return Ok(Self {
                shape: self.shape.clone(),
                dtype: target_dtype,
                weak_type,
                data: Arc::clone(&self.data),
                deleted: Arc::new(AtomicBool::new(false)),
            });
        }
        let data = match (self.dtype.kind(), target_dtype.kind()) {
            (DTypeKind::SignedInteger, DTypeKind::SignedInteger | DTypeKind::UnsignedInteger) => {
                ArrayData::from_i64_vec(&self.data.to_i64_vec(), target_dtype)?
            }
            (DTypeKind::UnsignedInteger, DTypeKind::SignedInteger | DTypeKind::UnsignedInteger) => {
                ArrayData::from_u64_vec(&self.data.to_u64_vec(), target_dtype)?
            }
            _ => ArrayData::from_c128_vec(&self.data.to_c128_vec(), target_dtype)?,
        };
        Self::from_data(self.shape.clone(), target_dtype, weak_type, data)
    }

    pub fn reshape_host(&self, new_shape: Vec<usize>) -> Result<Self, SourceError> {
        self.check_live()?;
        let new_len = shape_numel(&new_shape)?;
        if new_len != self.size() {
            return Err(SourceError::new(
                SourceErrorClass::TypeError,
                format!(
                    "cannot reshape Array of shape {:?} (size {}) into {:?}",
                    self.shape,
                    self.size(),
                    new_shape
                ),
            ));
        }
        Ok(Self {
            shape: new_shape,
            dtype: self.dtype,
            weak_type: self.weak_type,
            data: Arc::clone(&self.data),
            deleted: Arc::new(AtomicBool::new(false)),
        })
    }

    pub fn transpose_host(&self, permutation: &[usize]) -> Result<Self, SourceError> {
        self.check_live()?;
        if permutation.len() != self.ndim() {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                format!(
                    "transpose permutation {:?} does not match ndim {}",
                    permutation,
                    self.ndim()
                ),
            ));
        }
        let mut seen = vec![false; self.ndim()];
        for &axis in permutation {
            if axis >= self.ndim() || seen[axis] {
                return Err(SourceError::new(
                    SourceErrorClass::ValueError,
                    format!("invalid transpose permutation {permutation:?}"),
                ));
            }
            seen[axis] = true;
        }
        let out_shape: Vec<usize> = permutation.iter().map(|&ax| self.shape[ax]).collect();
        let out_size = shape_numel(&out_shape)?;
        let in_strides = row_major_strides(&self.shape);
        let mut out_data = self.data.empty_like(out_size);
        for flat in 0..out_size {
            let out_coords = flat_to_coords(flat, &out_shape);
            let mut src_idx = 0usize;
            for (out_dim, &in_dim) in permutation.iter().enumerate() {
                src_idx += out_coords[out_dim] * in_strides[in_dim];
            }
            self.data.copy_element(src_idx, &mut out_data);
        }
        Self::from_data(out_shape, self.dtype, self.weak_type, out_data)
    }

    pub fn broadcast_in_dim_host(
        &self,
        out_shape: Vec<usize>,
        broadcast_dimensions: &[usize],
    ) -> Result<Self, SourceError> {
        self.check_live()?;
        if broadcast_dimensions.len() != self.ndim() {
            return Err(SourceError::new(
                SourceErrorClass::TypeError,
                format!(
                    "broadcast_dimensions {:?} length does not match input rank {}",
                    broadcast_dimensions,
                    self.ndim()
                ),
            ));
        }
        let mut prev: Option<usize> = None;
        for (in_ax, &out_ax) in broadcast_dimensions.iter().enumerate() {
            if out_ax >= out_shape.len() {
                return Err(SourceError::new(
                    SourceErrorClass::ValueError,
                    format!(
                        "broadcast dimension {out_ax} out of bounds for rank {}",
                        out_shape.len()
                    ),
                ));
            }
            if let Some(p) = prev
                && out_ax <= p
            {
                return Err(SourceError::new(
                    SourceErrorClass::ValueError,
                    format!(
                        "broadcast_dimensions must be strictly increasing, got {broadcast_dimensions:?}"
                    ),
                ));
            }
            prev = Some(out_ax);
            let in_d = self.shape[in_ax];
            let out_d = out_shape[out_ax];
            if in_d != out_d && in_d != 1 {
                return Err(SourceError::new(
                    SourceErrorClass::TypeError,
                    format!("cannot broadcast axis {in_ax} size {in_d} into {out_d}"),
                ));
            }
        }
        let out_size = shape_numel(&out_shape)?;
        let in_strides = row_major_strides(&self.shape);
        let mut out_data = self.data.empty_like(out_size);
        for flat in 0..out_size {
            let out_coords = flat_to_coords(flat, &out_shape);
            let mut src_idx = 0usize;
            for (in_ax, &out_ax) in broadcast_dimensions.iter().enumerate() {
                if self.shape[in_ax] != 1 {
                    src_idx += out_coords[out_ax] * in_strides[in_ax];
                }
            }
            self.data.copy_element(src_idx, &mut out_data);
        }
        Self::from_data(out_shape, self.dtype, self.weak_type, out_data)
    }

    pub fn slice_host(
        &self,
        start_indices: &[usize],
        limit_indices: &[usize],
        strides: &[usize],
    ) -> Result<Self, SourceError> {
        self.check_live()?;
        if start_indices.len() != self.ndim()
            || limit_indices.len() != self.ndim()
            || strides.len() != self.ndim()
        {
            return Err(SourceError::new(
                SourceErrorClass::TypeError,
                "slice indices and strides must match array rank",
            ));
        }
        let mut out_shape = Vec::with_capacity(self.ndim());
        for i in 0..self.ndim() {
            if strides[i] == 0 {
                return Err(SourceError::new(
                    SourceErrorClass::ValueError,
                    "slice stride must be >= 1",
                ));
            }
            if start_indices[i] > limit_indices[i] || limit_indices[i] > self.shape[i] {
                return Err(SourceError::new(
                    SourceErrorClass::ValueError,
                    format!(
                        "invalid slice bounds {}..{} for axis {i} of size {}",
                        start_indices[i], limit_indices[i], self.shape[i]
                    ),
                ));
            }
            let span = limit_indices[i] - start_indices[i];
            out_shape.push(span.div_ceil(strides[i]));
        }
        let out_size = shape_numel(&out_shape)?;
        let in_strides = row_major_strides(&self.shape);
        let mut out_data = self.data.empty_like(out_size);
        for flat in 0..out_size {
            let out_coords = flat_to_coords(flat, &out_shape);
            let mut src_idx = 0usize;
            for i in 0..self.ndim() {
                let in_coord = start_indices[i] + out_coords[i] * strides[i];
                src_idx += in_coord * in_strides[i];
            }
            self.data.copy_element(src_idx, &mut out_data);
        }
        Self::from_data(out_shape, self.dtype, self.weak_type, out_data)
    }

    pub fn concatenate_host(operands: &[&Array], dimension: usize) -> Result<Self, SourceError> {
        if operands.is_empty() {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                "concatenate requires at least one operand",
            ));
        }
        let first = operands[0];
        first.check_live()?;
        if dimension >= first.ndim() {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                format!(
                    "concatenate dimension {dimension} out of bounds for rank {}",
                    first.ndim()
                ),
            ));
        }
        let mut out_shape = first.shape.clone();
        out_shape[dimension] = 0;
        let weak_type = operands.iter().all(|a| a.weak_type);
        for op in operands {
            op.check_live()?;
            if op.dtype != first.dtype || op.ndim() != first.ndim() {
                return Err(SourceError::new(
                    SourceErrorClass::TypeError,
                    "concatenate operands must share dtype and rank",
                ));
            }
            for ax in 0..first.ndim() {
                if ax != dimension && op.shape[ax] != first.shape[ax] {
                    return Err(SourceError::new(
                        SourceErrorClass::TypeError,
                        format!(
                            "concatenate non-concat axis {ax} mismatch: {} vs {}",
                            first.shape[ax], op.shape[ax]
                        ),
                    ));
                }
            }
            out_shape[dimension] += op.shape[dimension];
        }
        let out_size = shape_numel(&out_shape)?;
        let outer: usize = out_shape[..dimension].iter().product();
        let inner: usize = out_shape[dimension + 1..].iter().product();
        let mut out_data = first.data.empty_like(out_size);
        for o in 0..outer {
            for op in operands {
                let cat_dim = op.shape[dimension];
                let chunk = cat_dim * inner;
                let base = o * chunk;
                for idx in base..base + chunk {
                    op.data.copy_element(idx, &mut out_data);
                }
            }
        }
        Self::from_data(out_shape, first.dtype, weak_type, out_data)
    }

    pub fn rev_host(&self, dimensions: &[usize]) -> Result<Self, SourceError> {
        self.check_live()?;
        let mut rev_mask = vec![false; self.ndim()];
        for &d in dimensions {
            if d >= self.ndim() {
                return Err(SourceError::new(
                    SourceErrorClass::ValueError,
                    format!("rev dimension {d} out of bounds for rank {}", self.ndim()),
                ));
            }
            rev_mask[d] = true;
        }
        let n = self.size();
        let strides = row_major_strides(&self.shape);
        let mut out_data = self.data.empty_like(n);
        for flat in 0..n {
            let coords = flat_to_coords(flat, &self.shape);
            let mut src_idx = 0usize;
            for i in 0..self.ndim() {
                let c = if rev_mask[i] {
                    self.shape[i] - 1 - coords[i]
                } else {
                    coords[i]
                };
                src_idx += c * strides[i];
            }
            self.data.copy_element(src_idx, &mut out_data);
        }
        Self::from_data(self.shape.clone(), self.dtype, self.weak_type, out_data)
    }

    pub fn pad_host(
        &self,
        padding_value: &Array,
        padding_config: &[(isize, isize, isize)],
    ) -> Result<Self, SourceError> {
        self.check_live()?;
        padding_value.check_live()?;
        if padding_value.ndim() != 0 || padding_value.dtype != self.dtype {
            return Err(SourceError::new(
                SourceErrorClass::TypeError,
                "pad padding_value must be scalar matching operand dtype",
            ));
        }
        if padding_config.len() != self.ndim() {
            return Err(SourceError::new(
                SourceErrorClass::TypeError,
                "pad padding_config length must match array rank",
            ));
        }
        let mut out_shape = Vec::with_capacity(self.ndim());
        for (ax, &(low, high, interior)) in padding_config.iter().enumerate() {
            if interior < 0 {
                return Err(SourceError::new(
                    SourceErrorClass::ValueError,
                    format!("interior padding must be >= 0, got {interior}"),
                ));
            }
            let dim = self.shape[ax] as isize;
            let interior_total = if dim <= 1 { 0 } else { (dim - 1) * interior };
            let out_dim = dim + low + high + interior_total;
            if out_dim < 0 {
                return Err(SourceError::new(
                    SourceErrorClass::ValueError,
                    format!("negative padded output dimension {out_dim} on axis {ax}"),
                ));
            }
            out_shape.push(out_dim as usize);
        }
        let out_size = shape_numel(&out_shape)?;
        let mut out_data = self.data.empty_like(out_size);
        let in_strides = row_major_strides(&self.shape);
        for flat in 0..out_size {
            let out_coords = flat_to_coords(flat, &out_shape);
            let mut in_idx_opt = Some(0usize);
            for (ax, &(low, _, interior)) in padding_config.iter().enumerate() {
                let c = out_coords[ax] as isize - low;
                let step = 1 + interior;
                if c < 0 || c % step != 0 {
                    in_idx_opt = None;
                    break;
                }
                let in_c = (c / step) as usize;
                if in_c >= self.shape[ax] {
                    in_idx_opt = None;
                    break;
                }
                if let Some(ref mut acc) = in_idx_opt {
                    *acc += in_c * in_strides[ax];
                }
            }
            if let Some(src_idx) = in_idx_opt {
                self.data.copy_element(src_idx, &mut out_data);
            } else {
                padding_value.data.copy_element(0, &mut out_data);
            }
        }
        Self::from_data(
            out_shape,
            self.dtype,
            self.weak_type && padding_value.weak_type,
            out_data,
        )
    }

    pub fn add_host(&self, other: &Array) -> Result<Self, SourceError> {
        self.check_live()?;
        other.check_live()?;
        if self.shape != other.shape || self.dtype != other.dtype {
            return Err(SourceError::new(
                SourceErrorClass::TypeError,
                format!(
                    "Array::add_host shape/dtype mismatch: {:?}/{:?} vs {:?}/{:?}",
                    self.shape, self.dtype, other.shape, other.dtype
                ),
            ));
        }
        let weak = self.weak_type && other.weak_type;
        let data = match (&*self.data, &*other.data) {
            (ArrayData::Int8(a), ArrayData::Int8(b)) => {
                ArrayData::Int8(a.iter().zip(b).map(|(x, y)| x.wrapping_add(*y)).collect())
            }
            (ArrayData::Int16(a), ArrayData::Int16(b)) => {
                ArrayData::Int16(a.iter().zip(b).map(|(x, y)| x.wrapping_add(*y)).collect())
            }
            (ArrayData::Int32(a), ArrayData::Int32(b)) => {
                ArrayData::Int32(a.iter().zip(b).map(|(x, y)| x.wrapping_add(*y)).collect())
            }
            (ArrayData::Int64(a), ArrayData::Int64(b)) => {
                ArrayData::Int64(a.iter().zip(b).map(|(x, y)| x.wrapping_add(*y)).collect())
            }
            (ArrayData::Uint8(a), ArrayData::Uint8(b)) => {
                ArrayData::Uint8(a.iter().zip(b).map(|(x, y)| x.wrapping_add(*y)).collect())
            }
            (ArrayData::Uint16(a), ArrayData::Uint16(b)) => {
                ArrayData::Uint16(a.iter().zip(b).map(|(x, y)| x.wrapping_add(*y)).collect())
            }
            (ArrayData::Uint32(a), ArrayData::Uint32(b)) => {
                ArrayData::Uint32(a.iter().zip(b).map(|(x, y)| x.wrapping_add(*y)).collect())
            }
            (ArrayData::Uint64(a), ArrayData::Uint64(b)) => {
                ArrayData::Uint64(a.iter().zip(b).map(|(x, y)| x.wrapping_add(*y)).collect())
            }
            (ArrayData::Float32(a), ArrayData::Float32(b)) => {
                ArrayData::Float32(a.iter().zip(b).map(|(x, y)| x + y).collect())
            }
            (ArrayData::Float64(a), ArrayData::Float64(b)) => {
                ArrayData::Float64(a.iter().zip(b).map(|(x, y)| x + y).collect())
            }
            (ArrayData::Complex64(a), ArrayData::Complex64(b)) => ArrayData::Complex64(
                a.iter()
                    .zip(b)
                    .map(|(x, y)| [x[0] + y[0], x[1] + y[1]])
                    .collect(),
            ),
            (ArrayData::Complex128(a), ArrayData::Complex128(b)) => ArrayData::Complex128(
                a.iter()
                    .zip(b)
                    .map(|(x, y)| [x[0] + y[0], x[1] + y[1]])
                    .collect(),
            ),
            (ArrayData::Bool(a), ArrayData::Bool(b)) => {
                ArrayData::Bool(a.iter().zip(b).map(|(x, y)| *x || *y).collect())
            }
            _ => {
                let fa = self.data.to_c128_vec();
                let fb = other.data.to_c128_vec();
                let summed: Vec<[f64; 2]> = fa
                    .into_iter()
                    .zip(fb)
                    .map(|(x, y)| [x[0] + y[0], x[1] + y[1]])
                    .collect();
                ArrayData::from_c128_vec(&summed, self.dtype)?
            }
        };
        Self::from_data(self.shape.clone(), self.dtype, weak, data)
    }

    pub fn sum_axis_host(&self, axes: &[usize]) -> Result<Self, SourceError> {
        self.check_live()?;
        let mut reduce_mask = vec![false; self.ndim()];
        for &ax in axes {
            if ax >= self.ndim() {
                return Err(SourceError::new(
                    SourceErrorClass::ValueError,
                    format!("reduce axis {ax} out of bounds for rank {}", self.ndim()),
                ));
            }
            reduce_mask[ax] = true;
        }
        let mut out_shape = Vec::new();
        for (ax, &d) in self.shape.iter().enumerate() {
            if !reduce_mask[ax] {
                out_shape.push(d);
            }
        }
        let out_size = shape_numel(&out_shape)?;
        let out_strides = row_major_strides(&out_shape);
        let data = match self.dtype.kind() {
            DTypeKind::SignedInteger => {
                let vals = self.data.to_i64_vec();
                let acc = sum_reduce_with_map(
                    &vals,
                    &self.shape,
                    &reduce_mask,
                    out_size,
                    &out_strides,
                    0_i64,
                    i64::wrapping_add,
                );
                ArrayData::from_i64_vec(&acc, self.dtype)?
            }
            DTypeKind::UnsignedInteger => {
                let vals = self.data.to_u64_vec();
                let acc = sum_reduce_with_map(
                    &vals,
                    &self.shape,
                    &reduce_mask,
                    out_size,
                    &out_strides,
                    0_u64,
                    u64::wrapping_add,
                );
                ArrayData::from_u64_vec(&acc, self.dtype)?
            }
            _ => {
                let vals = self.data.to_c128_vec();
                let acc = sum_reduce_with_map(
                    &vals,
                    &self.shape,
                    &reduce_mask,
                    out_size,
                    &out_strides,
                    [0.0_f64, 0.0_f64],
                    |a, b| [a[0] + b[0], a[1] + b[1]],
                );
                ArrayData::from_c128_vec(&acc, self.dtype)?
            }
        };
        Self::from_data(out_shape, self.dtype, self.weak_type, data)
    }

    pub fn moveaxis_host(&self, src: usize, dst: usize) -> Result<Self, SourceError> {
        self.check_live()?;
        if src >= self.ndim() || dst >= self.ndim() {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                format!(
                    "moveaxis ({src} -> {dst}) out of bounds for rank {}",
                    self.ndim()
                ),
            ));
        }
        if src == dst {
            return Ok(self.clone());
        }
        let mut perm: Vec<usize> = (0..self.ndim()).collect();
        let moved = perm.remove(src);
        perm.insert(dst, moved);
        self.transpose_host(&perm)
    }

    pub fn expand_dims_host(&self, dims: &[usize]) -> Result<Self, SourceError> {
        self.check_live()?;
        let out_rank = self.ndim() + dims.len();
        let mut is_new = vec![false; out_rank];
        for &d in dims {
            if d >= out_rank || is_new[d] {
                return Err(SourceError::new(
                    SourceErrorClass::ValueError,
                    format!("invalid expand_dims {dims:?} for output rank {out_rank}"),
                ));
            }
            is_new[d] = true;
        }
        let mut out_shape = Vec::with_capacity(out_rank);
        let mut in_idx = 0usize;
        for &new_flag in &is_new {
            if new_flag {
                out_shape.push(1);
            } else {
                out_shape.push(self.shape[in_idx]);
                in_idx += 1;
            }
        }
        self.reshape_host(out_shape)
    }

    pub fn squeeze_host(&self, dims: &[usize]) -> Result<Self, SourceError> {
        self.check_live()?;
        let mut drop_mask = vec![false; self.ndim()];
        for &d in dims {
            if d >= self.ndim() {
                return Err(SourceError::new(
                    SourceErrorClass::ValueError,
                    format!("squeeze dim {d} out of bounds for rank {}", self.ndim()),
                ));
            }
            if self.shape[d] != 1 {
                return Err(SourceError::new(
                    SourceErrorClass::ValueError,
                    format!(
                        "cannot select an axis to squeeze out which has size not equal to one (axis {d} size {})",
                        self.shape[d]
                    ),
                ));
            }
            if drop_mask[d] {
                return Err(SourceError::new(
                    SourceErrorClass::ValueError,
                    format!("duplicate squeeze axis {d}"),
                ));
            }
            drop_mask[d] = true;
        }
        let out_shape: Vec<usize> = self
            .shape
            .iter()
            .enumerate()
            .filter_map(|(i, &d)| (!drop_mask[i]).then_some(d))
            .collect();
        self.reshape_host(out_shape)
    }

    pub fn stack_host(arrays: &[&Array], axis: usize) -> Result<Self, SourceError> {
        if arrays.is_empty() {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                "stack requires at least one array",
            ));
        }
        let mut expanded = Vec::with_capacity(arrays.len());
        for &arr in arrays {
            expanded.push(arr.expand_dims_host(&[axis])?);
        }
        let refs: Vec<&Array> = expanded.iter().collect();
        Self::concatenate_host(&refs, axis)
    }
}

impl AbstractifyHostValue for Array {
    fn abstractify(&self, _config: &DtypeConfig) -> Result<ShapedArray, SourceError> {
        self.check_live()?;
        Ok(self.aval())
    }
}

/// Box a concrete [`Array`] into a [`CoreIrValue`].
pub fn array_val(array: Array) -> CoreIrValue {
    Arc::new(array)
}

/// Downcast a [`CoreIrValue`] to `&Array`.
pub fn as_array(val: &CoreIrValue) -> Result<&Array, SourceError> {
    val.downcast_ref::<Array>().ok_or_else(|| {
        SourceError::new(SourceErrorClass::TypeError, "expected concrete Array value")
    })
}

/// Convert either an [`Array`] or a Rust primitive scalar boxed in [`CoreIrValue`] into an [`Array`].
pub fn host_value_to_array(val: &CoreIrValue) -> Result<Array, SourceError> {
    if let Some(arr) = val.downcast_ref::<Array>() {
        arr.check_live()?;
        return Ok(arr.clone());
    }
    let any_ref: &dyn Any = &**val;
    if let Some(&v) = any_ref.downcast_ref::<f64>() {
        return Ok(Array::from_scalar_f64(v));
    }
    if let Some(&v) = any_ref.downcast_ref::<f32>() {
        return Ok(Array::from_scalar_f32(v));
    }
    if let Some(&v) = any_ref.downcast_ref::<i64>() {
        return Ok(Array::from_scalar_i64(v));
    }
    if let Some(&v) = any_ref.downcast_ref::<i32>() {
        return Ok(Array::from_scalar_i32(v));
    }
    if let Some(&v) = any_ref.downcast_ref::<u64>() {
        return Ok(Array::from_scalar_u64(v));
    }
    if let Some(&v) = any_ref.downcast_ref::<u32>() {
        return Ok(Array::from_scalar_u32(v));
    }
    if let Some(&v) = any_ref.downcast_ref::<bool>() {
        return Ok(Array::from_scalar_bool(v));
    }
    Err(SourceError::new(
        SourceErrorClass::TypeError,
        "expected concrete Array or numeric scalar value",
    ))
}

/// Register idempotent runtime handlers for `Array` (adder and `ShapedArray` zeros).
pub fn ensure_array_registrations() {
    ARRAY_REGISTRATION_ONCE.call_once(|| {
        ad_util::register_raw_jaxval_adder(
            TypeId::of::<Array>(),
            Arc::new(|lhs, rhs| {
                let a = as_array(lhs).map_err(CoreIrError::Source)?;
                let b = as_array(rhs).map_err(CoreIrError::Source)?;
                a.add_host(b).map(array_val).map_err(CoreIrError::Source)
            }),
        );
        ad_util::register_aval_zeros_liker(
            TypeId::of::<ShapedArray>(),
            Arc::new(|aval| {
                let shaped = aval.downcast_ref::<ShapedArray>().ok_or_else(|| {
                    CoreIrError::Source(SourceError::new(
                        SourceErrorClass::TypeError,
                        "expected ShapedArray in Array zeros_like hook",
                    ))
                })?;
                Array::zeros(shaped.shape(), shaped.dtype())
                    .map(|arr| array_val(arr.with_weak_type(shaped.weak_type())))
                    .map_err(CoreIrError::Source)
            }),
        );
    });
}

/// Return the default [`ArrayRuntimeProvider`] after ensuring runtime, AD, and batching
/// built-in rules are registered.
pub fn default_array_provider() -> Arc<ArrayRuntimeProvider> {
    ensure_array_registrations();
    ad::ensure_ad_builtin_rules();
    batching::ensure_batching_builtin_rules();
    Arc::new(ArrayRuntimeProvider)
}

/// Unified host/runtime provider supporting [`Array`] across partial evaluation, AD,
/// `vmap`, differential APIs, `eval_jaxpr`, and `jit` lowering/execution.
#[derive(Clone, Copy, Debug, Default)]
pub struct ArrayRuntimeProvider;

impl ArrayRuntimeProvider {
    pub fn typeof_host_or_tracer(
        &self,
        val: &CoreIrValue,
    ) -> Result<AbstractValueRef, CoreIrError> {
        let any_ref: &dyn Any = &**val;
        if let Some(arr) = any_ref.downcast_ref::<Array>() {
            arr.check_live().map_err(CoreIrError::Source)?;
            return Ok(AbstractValueRef::new(arr.aval()));
        }
        if let Some(t) = any_ref.downcast_ref::<DynamicJaxprTracer>() {
            return Ok(t.aval());
        }
        if let Some(t) = any_ref.downcast_ref::<JaxprTracer>() {
            return Ok(t.aval());
        }
        if let Some(t) = any_ref.downcast_ref::<BatchTracer>() {
            return Ok(t.aval().clone());
        }
        if let Some(t) = any_ref.downcast_ref::<JVPTracer>() {
            return Ok(t.aval().clone());
        }
        if let Some(t) = any_ref.downcast_ref::<LinearizeTracer>() {
            return Ok(t.aval().clone());
        }
        if let Some(z) = any_ref.downcast_ref::<Zero>() {
            return Ok(z.aval.clone());
        }
        if let Some(sz) = any_ref.downcast_ref::<SymbolicZero>() {
            return Ok(sz.aval.clone());
        }
        let cfg = DtypeConfig::default();
        if let Some(v) = any_ref.downcast_ref::<bool>() {
            return v
                .abstractify(&cfg)
                .map(AbstractValueRef::new)
                .map_err(CoreIrError::Source);
        }
        if let Some(v) = any_ref.downcast_ref::<i8>() {
            return v
                .abstractify(&cfg)
                .map(AbstractValueRef::new)
                .map_err(CoreIrError::Source);
        }
        if let Some(v) = any_ref.downcast_ref::<i16>() {
            return v
                .abstractify(&cfg)
                .map(AbstractValueRef::new)
                .map_err(CoreIrError::Source);
        }
        if let Some(v) = any_ref.downcast_ref::<i32>() {
            return v
                .abstractify(&cfg)
                .map(AbstractValueRef::new)
                .map_err(CoreIrError::Source);
        }
        if let Some(v) = any_ref.downcast_ref::<i64>() {
            return v
                .abstractify(&cfg)
                .map(AbstractValueRef::new)
                .map_err(CoreIrError::Source);
        }
        if let Some(v) = any_ref.downcast_ref::<u8>() {
            return v
                .abstractify(&cfg)
                .map(AbstractValueRef::new)
                .map_err(CoreIrError::Source);
        }
        if let Some(v) = any_ref.downcast_ref::<u16>() {
            return v
                .abstractify(&cfg)
                .map(AbstractValueRef::new)
                .map_err(CoreIrError::Source);
        }
        if let Some(v) = any_ref.downcast_ref::<u32>() {
            return v
                .abstractify(&cfg)
                .map(AbstractValueRef::new)
                .map_err(CoreIrError::Source);
        }
        if let Some(v) = any_ref.downcast_ref::<u64>() {
            return v
                .abstractify(&cfg)
                .map(AbstractValueRef::new)
                .map_err(CoreIrError::Source);
        }
        if let Some(v) = any_ref.downcast_ref::<f32>() {
            return v
                .abstractify(&cfg)
                .map(AbstractValueRef::new)
                .map_err(CoreIrError::Source);
        }
        if let Some(v) = any_ref.downcast_ref::<f64>() {
            return v
                .abstractify(&cfg)
                .map(AbstractValueRef::new)
                .map_err(CoreIrError::Source);
        }
        Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            "Argument has unsupported type for JAX ArrayRuntimeProvider",
        )))
    }
}

impl JaxprConstructionRuntime for ArrayRuntimeProvider {
    fn enable_checks(&self) -> bool {
        false
    }
}

impl PartialEvalRuntime for ArrayRuntimeProvider {
    fn current_jaxpr_eqn_context(&self) -> Result<JaxprEqnContext, SourceError> {
        JaxprEqnContext::new(&DefaultEqnCtxProvider)
    }
}

impl PartialEvalValueProvider for ArrayRuntimeProvider {
    fn typeof_val(&self, val: &CoreIrValue) -> Result<AbstractValueRef, CoreIrError> {
        self.typeof_host_or_tracer(val)
    }

    fn valid_jaxtype(&self, val: &CoreIrValue) -> bool {
        self.typeof_host_or_tracer(val).is_ok()
    }

    fn is_literalable(&self, _val: &CoreIrValue) -> bool {
        false
    }
}

impl AdUtilProvider for ArrayRuntimeProvider {
    fn typeof_val(&self, val: &CoreIrValue) -> Result<AbstractValueRef, CoreIrError> {
        self.typeof_host_or_tracer(val)
    }

    fn valid_jaxtype(&self, val: &CoreIrValue) -> bool {
        self.typeof_host_or_tracer(val).is_ok()
    }
}

impl AdProvider for ArrayRuntimeProvider {
    fn eval_primitive(
        &self,
        primitive: &PrimitiveRef,
        args: &[CoreIrValue],
        params: &JaxprParams,
    ) -> Result<CoreIrValue, CoreIrError> {
        if let Some(bt) = super::api::detect_parent_trace(args)
            .and_then(|p| p.downcast_ref::<TraceRef<BatchTrace>>().cloned())
        {
            return bind_batch_primitive_with_parent(
                Some(&(Arc::new(bt) as CoreIrValue)),
                primitive,
                args,
                params,
                self,
            );
        }
        let concrete = primitive.as_primitive().ok_or_else(|| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::NotImplementedError,
                format!(
                    "primitive '{}' is not backed by a concrete Primitive implementation",
                    primitive.name().unwrap_or_else(|_| "<unknown>".to_owned())
                ),
            ))
        })?;
        concrete.call_impl(args, params)
    }

    fn custom_bind_with_parent(
        &self,
        parent_trace: &CoreIrValue,
        primitive: &PrimitiveRef,
        args: &[CoreIrValue],
        params: &JaxprParams,
    ) -> Option<Result<CoreIrValue, CoreIrError>> {
        if parent_trace
            .downcast_ref::<TraceRef<BatchTrace>>()
            .is_some()
        {
            return Some(bind_batch_primitive_with_parent(
                Some(parent_trace),
                primitive,
                args,
                params,
                self,
            ));
        }
        None
    }
}

impl ApiDiffProvider for ArrayRuntimeProvider {
    fn ones_like(&self, aval: &AbstractValueRef) -> Result<CoreIrValue, SourceError> {
        let shaped = aval.downcast_ref::<ShapedArray>().ok_or_else(|| {
            SourceError::new(
                SourceErrorClass::TypeError,
                "ArrayRuntimeProvider::ones_like expects ShapedArray",
            )
        })?;
        Array::ones(shaped.shape(), shaped.dtype())
            .map(|a| array_val(a.with_weak_type(shaped.weak_type())))
    }

    fn standard_basis(
        &self,
        leaves: &[CoreIrValue],
    ) -> Result<Option<Vec<Vec<CoreIrValue>>>, SourceError> {
        let mut avals = Vec::with_capacity(leaves.len());
        let mut zeros = Vec::with_capacity(leaves.len());
        for leaf in leaves {
            let aval = ad::typeof_core(self, leaf)
                .map_err(|e| SourceError::new(SourceErrorClass::RuntimeError, e.to_string()))?;
            let shaped = aval.downcast_ref::<ShapedArray>().ok_or_else(|| {
                SourceError::new(
                    SourceErrorClass::TypeError,
                    "ArrayRuntimeProvider::standard_basis expects ShapedArray leaves",
                )
            })?;
            zeros.push(array_val(
                Array::zeros(shaped.shape(), shaped.dtype())?.with_weak_type(shaped.weak_type()),
            ));
            avals.push(shaped.clone());
        }
        let mut basis = Vec::new();
        for (leaf_idx, shaped) in avals.iter().enumerate() {
            let n = shaped.size();
            for elem_idx in 0..n {
                let mut vec_i = zeros.clone();
                let mut one_vals = vec![0.0_f64; n];
                one_vals[elem_idx] = 1.0;
                let data = ArrayData::from_f64_vec(&one_vals, shaped.dtype())?;
                vec_i[leaf_idx] = array_val(Array::from_data(
                    shaped.shape().to_vec(),
                    shaped.dtype(),
                    shaped.weak_type(),
                    data,
                )?);
                basis.push(vec_i);
            }
        }
        Ok(Some(basis))
    }

    fn stack_vectors(&self, vectors: Vec<CoreIrValue>) -> Result<CoreIrValue, SourceError> {
        if vectors.is_empty() {
            return Ok(Arc::new(vectors));
        }
        let mut arrs = Vec::with_capacity(vectors.len());
        for v in &vectors {
            let Some(a) = v.downcast_ref::<Array>() else {
                return Ok(Arc::new(vectors));
            };
            arrs.push(a);
        }
        let first = arrs[0];
        if arrs
            .iter()
            .any(|a| a.shape() != first.shape() || a.dtype() != first.dtype())
        {
            return Ok(Arc::new(vectors));
        }
        Array::stack_host(&arrs, 0).map(array_val)
    }
}

impl BatchProvider for ArrayRuntimeProvider {
    fn typeof_val(&self, val: &CoreIrValue) -> Result<AbstractValueRef, CoreIrError> {
        self.typeof_host_or_tracer(val)
    }

    fn aval_shape(&self, aval: &AbstractValueRef) -> Result<Vec<usize>, CoreIrError> {
        let shaped = aval.downcast_ref::<ShapedArray>().ok_or_else(|| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                "ArrayRuntimeProvider::aval_shape expected ShapedArray",
            ))
        })?;
        Ok(shaped.shape().to_vec())
    }

    fn valid_jaxtype(&self, val: &CoreIrValue) -> bool {
        self.typeof_host_or_tracer(val).is_ok()
    }

    fn is_literalable(&self, _val: &CoreIrValue) -> bool {
        false
    }

    fn mapped_aval(
        &self,
        size: usize,
        bdim: usize,
        aval: &AbstractValueRef,
    ) -> Result<AbstractValueRef, CoreIrError> {
        if bdim == 0 {
            return aval.dec_rank(size, &());
        }
        let Some(shaped) = aval.downcast_ref::<ShapedArray>() else {
            return aval.dec_rank(size, &());
        };
        let mut next = shaped.shape().to_vec();
        if bdim >= next.len() {
            return Err(CoreIrError::ValueError {
                message: format!("mapped axis {bdim} out of bounds for rank {}", next.len()),
            });
        }
        let found = next.remove(bdim);
        if found != size {
            return Err(CoreIrError::ValueError {
                message: format!("mapped axis size {size} does not match dim {found}"),
            });
        }
        Ok(AbstractValueRef::new(shaped.update(
            Some(next),
            None,
            None,
            None,
            None,
        )))
    }

    fn unmapped_aval(
        &self,
        size: usize,
        bdim: usize,
        aval: &AbstractValueRef,
        _explicit_mesh_axis: Option<&[String]>,
    ) -> Result<AbstractValueRef, CoreIrError> {
        if bdim == 0 {
            return aval.inc_rank(size, &());
        }
        let Some(shaped) = aval.downcast_ref::<ShapedArray>() else {
            return aval.inc_rank(size, &());
        };
        let mut next = shaped.shape().to_vec();
        if bdim > next.len() {
            return Err(CoreIrError::ValueError {
                message: format!("unmapped axis {bdim} out of bounds for rank {}", next.len()),
            });
        }
        next.insert(bdim, size);
        Ok(AbstractValueRef::new(shaped.update(
            Some(next),
            None,
            None,
            None,
            None,
        )))
    }

    fn moveaxis(
        &self,
        _parent: Option<&CoreIrValue>,
        x: CoreIrValue,
        src: usize,
        dst: usize,
    ) -> Result<CoreIrValue, CoreIrError> {
        let arr = host_value_to_array(&x).map_err(CoreIrError::Source)?;
        arr.moveaxis_host(src, dst)
            .map(array_val)
            .map_err(CoreIrError::Source)
    }

    fn broadcast(
        &self,
        _parent: Option<&CoreIrValue>,
        x: CoreIrValue,
        size: usize,
        axis: usize,
        _mesh_axis: Option<&[String]>,
    ) -> Result<CoreIrValue, CoreIrError> {
        let arr = host_value_to_array(&x).map_err(CoreIrError::Source)?;
        let out_rank = arr.ndim() + 1;
        if axis > arr.ndim() {
            return Err(CoreIrError::ValueError {
                message: format!(
                    "broadcast axis {axis} out of bounds for rank {}",
                    arr.ndim()
                ),
            });
        }
        let mut out_shape = Vec::with_capacity(out_rank);
        let mut bdims = Vec::with_capacity(arr.ndim());
        let mut k = 0usize;
        for out_ax in 0..out_rank {
            if out_ax == axis {
                out_shape.push(size);
            } else {
                out_shape.push(arr.shape()[k]);
                bdims.push(out_ax);
                k += 1;
            }
        }
        arr.broadcast_in_dim_host(out_shape, &bdims)
            .map(array_val)
            .map_err(CoreIrError::Source)
    }

    fn sum_axis(
        &self,
        _parent: Option<&CoreIrValue>,
        x: CoreIrValue,
        axis: usize,
    ) -> Result<CoreIrValue, CoreIrError> {
        let arr = host_value_to_array(&x).map_err(CoreIrError::Source)?;
        arr.sum_axis_host(&[axis])
            .map(array_val)
            .map_err(CoreIrError::Source)
    }

    fn expand_dims(
        &self,
        _parent: Option<&CoreIrValue>,
        x: CoreIrValue,
        dims: &[usize],
    ) -> Result<CoreIrValue, CoreIrError> {
        let arr = host_value_to_array(&x).map_err(CoreIrError::Source)?;
        arr.expand_dims_host(dims)
            .map(array_val)
            .map_err(CoreIrError::Source)
    }

    fn eval_primitive(
        &self,
        primitive: &PrimitiveRef,
        args: &[CoreIrValue],
        params: &JaxprParams,
    ) -> Result<CoreIrValue, CoreIrError> {
        let concrete = primitive.as_primitive().ok_or_else(|| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::NotImplementedError,
                "BatchProvider::eval_primitive requires concrete Primitive",
            ))
        })?;
        concrete.call_impl(args, params)
    }

    fn current_jaxpr_eqn_context(&self) -> Result<JaxprEqnContext, SourceError> {
        JaxprEqnContext::new(&DefaultEqnCtxProvider)
    }
}

impl JaxprEvalProvider for ArrayRuntimeProvider {
    fn bind_primitive(
        &mut self,
        eqn: &JaxprEqn,
        args: &[CoreIrValue],
        bind_params: JaxprParams,
        _source_info: &super::source_info_util::SourceInfo,
    ) -> Result<EvalOutput, CoreIrError> {
        let prim = eqn.primitive();
        let concrete = prim.as_primitive().ok_or_else(|| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::NotImplementedError,
                "JaxprEvalProvider requires concrete Primitive",
            ))
        })?;
        let out = concrete.call_impl(args, &bind_params)?;
        if prim.multiple_results() {
            if let Some(tuple) = out.downcast_ref::<JaxprTuple>() {
                Ok(EvalOutput::Multiple(tuple.items().to_vec()))
            } else {
                Ok(EvalOutput::Single(out))
            }
        } else {
            Ok(EvalOutput::Single(out))
        }
    }
}

struct JaxprLowering {
    jaxpr: Jaxpr,
    consts: Vec<CoreIrValue>,
}

struct JaxprExecutable {
    jaxpr: Jaxpr,
    consts: Vec<CoreIrValue>,
}

impl LoweringBackend for ArrayRuntimeProvider {
    fn lower(&self, traced: &Traced) -> Result<Arc<dyn Lowering>, SourceError> {
        Ok(Arc::new(JaxprLowering {
            jaxpr: traced.jaxpr.clone(),
            consts: traced.consts.clone(),
        }))
    }
}

impl Lowering for JaxprLowering {
    fn compile(
        &self,
        _options: Option<&CompilerOptions>,
    ) -> Result<Arc<dyn Executable>, SourceError> {
        Ok(Arc::new(JaxprExecutable {
            jaxpr: self.jaxpr.clone(),
            consts: self.consts.clone(),
        }))
    }

    fn as_text(&self, _dialect: Option<&str>) -> Result<String, SourceError> {
        Ok(format!("{:?}", self.jaxpr))
    }
}

impl Executable for JaxprExecutable {
    fn call(&self, args_flat: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, SourceError> {
        let mut prov = ArrayRuntimeProvider;
        super::core::eval_jaxpr(&self.jaxpr, &self.consts, args_flat, false, &mut prov).map_err(
            |err| {
                SourceError::new(
                    SourceErrorClass::RuntimeError,
                    format!("JaxprExecutable evaluation failed: {err}"),
                )
            },
        )
    }

    fn as_text(&self) -> Result<String, SourceError> {
        Ok(format!("{:?}", self.jaxpr))
    }
}
