//! Textual StableHLO lowering for JAX `Jaxpr` programs
//! (upstream `jax/_src/interpreters/mlir.py`).
//!
//! Produces valid textual StableHLO MLIR modules suitable for passing directly
//! to PJRT's `PJRT_Client_Compile` with format `"mlir"`. Primitives and literal
//! kinds without a lowering rule return an explicit `NotImplementedError`.

use std::any::Any;

use num_bigint::BigInt;

use crate::_src::core::{value_error, 
    AbstractValueRef, Atom, CoreIrError, CoreIrValue, Jaxpr, JaxprEqn, SourceError,
    SourceErrorClass, Var,
};
use crate::_src::dtypes::DType;
use crate::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
use crate::_src::literals::{TypedFloat, TypedInt, TypedNdArray};

pub(super) fn not_implemented(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::NotImplementedError,
        message,
    ))
}

mod array_ops;
mod conditionals;
mod elementwise;
mod indexing;
mod lapack;


/// Convert a JAX [`DType`] to its StableHLO MLIR element type spelling.
pub fn dtype_to_ir_type(dtype: DType) -> Result<&'static str, CoreIrError> {
    Ok(match dtype {
        DType::Bool | DType::Int1 => "i1",
        DType::Int2 => "i2",
        DType::Int4 => "i4",
        DType::Int8 => "i8",
        DType::Int16 => "i16",
        DType::Int32 => "i32",
        DType::Int64 => "i64",
        DType::Uint1 => "ui1",
        DType::Uint2 => "ui2",
        DType::Uint4 => "ui4",
        DType::Uint8 => "ui8",
        DType::Uint16 => "ui16",
        DType::Uint32 => "ui32",
        DType::Uint64 => "ui64",
        DType::Bfloat16 => "bf16",
        DType::Float16 => "f16",
        DType::Float32 => "f32",
        DType::Float64 => "f64",
        DType::Complex64 => "complex<f32>",
        DType::Complex128 => "complex<f64>",
        other => {
            return Err(not_implemented(format!(
                "mlir lowering: unsupported dtype {other:?}"
            )));
        }
    })
}

/// Format an [`AbstractValueRef`] as a StableHLO ranked tensor type.
pub fn aval_to_ir_type(aval: &AbstractValueRef) -> Result<String, CoreIrError> {
    let cmp = aval
        .comparison()
        .ok_or_else(|| value_error("mlir lowering requires shaped abstract values"))?;
    let elem = dtype_to_ir_type(cmp.dtype)?;
    Ok(format_tensor_type(&cmp.shape, elem))
}

fn lookup_var(env: &[(Var, String)], target: &Var) -> Option<String> {
    env.iter()
        .rev()
        .find(|(var, _)| var.same_identity(target))
        .map(|(_, name)| name.clone())
}

const MAX_INLINE_LITERAL_ELEMENTS: usize = 64;

fn format_f32_mlir(value: f32) -> String {
    if !value.is_finite() {
        return format!("0x{:08X}", value.to_bits());
    }
    let s = value.to_string();
    if s.contains('.') || s.contains('e') || s.contains('E') {
        s
    } else {
        format!("{s}.0")
    }
}

fn format_f64_mlir(value: f64) -> String {
    if !value.is_finite() {
        return format!("0x{:016X}", value.to_bits());
    }
    let s = value.to_string();
    if s.contains('.') || s.contains('e') || s.contains('E') {
        s
    } else {
        format!("{s}.0")
    }
}

fn format_float_for_dtype(value: f64, dtype: DType) -> Result<String, CoreIrError> {
    match dtype {
        DType::Float32 => Ok(format_f32_mlir(value as f32)),
        DType::Float64 => Ok(format_f64_mlir(value)),
        DType::Float16 | DType::Bfloat16 => {
            if value.is_nan() {
                Ok(if dtype == DType::Float16 {
                    "0x7E00".to_owned()
                } else {
                    "0x7FC0".to_owned()
                })
            } else if value.is_infinite()
                || (dtype == DType::Float16 && value.abs() >= 65520.0)
                || (dtype == DType::Bfloat16
                    && value.abs() >= f64::from(f32::from_bits(0x7F7F_8000)))
            {
                Ok(match (dtype, value.is_sign_negative()) {
                    (DType::Float16, false) => "0x7C00".to_owned(),
                    (DType::Float16, true) => "0xFC00".to_owned(),
                    (DType::Bfloat16, false) => "0x7F80".to_owned(),
                    (DType::Bfloat16, true) => "0xFF80".to_owned(),
                    _ => unreachable!(),
                })
            } else {
                Ok(format_f64_mlir(value))
            }
        }
        other if matches!(other, DType::Complex64 | DType::Complex128) => Err(not_implemented(
            format!("mlir lowering: literal constants for dtype {other:?} are not yet implemented"),
        )),
        other => Err(value_error(format!(
            "mlir lowering: floating literal does not match abstract dtype {other:?}"
        ))),
    }
}

fn format_int_for_dtype(value: &BigInt, dtype: DType) -> Result<String, CoreIrError> {
    if dtype == DType::Int1 {
        return match i128::try_from(value) {
            Ok(0) => Ok("false".to_owned()),
            Ok(1 | -1) => Ok("true".to_owned()),
            _ => Err(value_error(format!(
                "mlir lowering: integer literal {value} is out of range for dtype {dtype:?}"
            ))),
        };
    }
    let (signed, bits): (bool, u32) = match dtype {
        DType::Int1 => (true, 1),
        DType::Int2 => (true, 2),
        DType::Int4 => (true, 4),
        DType::Int8 => (true, 8),
        DType::Int16 => (true, 16),
        DType::Int32 => (true, 32),
        DType::Int64 => (true, 64),
        DType::Uint1 => (false, 1),
        DType::Uint2 => (false, 2),
        DType::Uint4 => (false, 4),
        DType::Uint8 => (false, 8),
        DType::Uint16 => (false, 16),
        DType::Uint32 => (false, 32),
        DType::Uint64 => (false, 64),
        _ => {
            return Err(value_error(format!(
                "mlir lowering: integer literal does not match abstract dtype {dtype:?}"
            )));
        }
    };
    if signed {
        let min = -(1i128 << (bits - 1));
        let max = (1i128 << (bits - 1)) - 1;
        let in_range = i128::try_from(value).is_ok_and(|n| (min..=max).contains(&n));
        if !in_range {
            return Err(value_error(format!(
                "mlir lowering: integer literal {value} is out of range for dtype {dtype:?}"
            )));
        }
    } else {
        if value.sign() == num_bigint::Sign::Minus {
            return Err(value_error(format!(
                "mlir lowering: negative integer literal {value} is invalid for unsigned dtype {dtype:?}"
            )));
        }
        let max = (1u128 << bits) - 1;
        let in_range = u128::try_from(value).is_ok_and(|n| n <= max);
        if !in_range {
            return Err(value_error(format!(
                "mlir lowering: integer literal {value} is out of range for dtype {dtype:?}"
            )));
        }
    }
    Ok(value.to_string())
}

pub(super) fn format_host_splat(storage: &NdArrayStorage) -> Result<Option<String>, CoreIrError> {
    fn all_same<T: Copy>(slice: &[T], eq: impl Fn(T, T) -> bool) -> bool {
        let first = slice[0];
        slice[1..].iter().all(|&v| eq(first, v))
    }
    Ok(match storage {
        NdArrayStorage::Bool(vs) => all_same(vs, |a, b| a == b)
            .then(|| if vs[0] { "true" } else { "false" }.to_owned()),
        NdArrayStorage::I8(vs) => all_same(vs, |a, b| a == b).then(|| vs[0].to_string()),
        NdArrayStorage::I16(vs) => all_same(vs, |a, b| a == b).then(|| vs[0].to_string()),
        NdArrayStorage::I32(vs) => all_same(vs, |a, b| a == b).then(|| vs[0].to_string()),
        NdArrayStorage::I64(vs) => all_same(vs, |a, b| a == b).then(|| vs[0].to_string()),
        NdArrayStorage::U8(vs) => all_same(vs, |a, b| a == b).then(|| vs[0].to_string()),
        NdArrayStorage::U16(vs) => all_same(vs, |a, b| a == b).then(|| vs[0].to_string()),
        NdArrayStorage::U32(vs) => all_same(vs, |a, b| a == b).then(|| vs[0].to_string()),
        NdArrayStorage::U64(vs) => all_same(vs, |a, b| a == b).then(|| vs[0].to_string()),
        NdArrayStorage::F32(vs) => {
            all_same(vs, |a, b| a.to_bits() == b.to_bits()).then(|| format_f32_mlir(vs[0]))
        }
        NdArrayStorage::F64(vs) => {
            all_same(vs, |a, b| a.to_bits() == b.to_bits()).then(|| format_f64_mlir(vs[0]))
        }
        NdArrayStorage::C64(_) | NdArrayStorage::C128(_) => {
            return Err(not_implemented(format!(
                "mlir lowering: literal constants for dtype {:?} are not yet implemented",
                storage.dtype()
            )));
        }
    })
}

fn format_host_storage_elements(storage: &NdArrayStorage) -> Result<Vec<String>, CoreIrError> {
    Ok(match storage {
        NdArrayStorage::Bool(vs) => vs
            .iter()
            .map(|&v| if v { "true" } else { "false" }.to_owned())
            .collect(),
        NdArrayStorage::I8(vs) => vs.iter().map(ToString::to_string).collect(),
        NdArrayStorage::I16(vs) => vs.iter().map(ToString::to_string).collect(),
        NdArrayStorage::I32(vs) => vs.iter().map(ToString::to_string).collect(),
        NdArrayStorage::I64(vs) => vs.iter().map(ToString::to_string).collect(),
        NdArrayStorage::U8(vs) => vs.iter().map(ToString::to_string).collect(),
        NdArrayStorage::U16(vs) => vs.iter().map(ToString::to_string).collect(),
        NdArrayStorage::U32(vs) => vs.iter().map(ToString::to_string).collect(),
        NdArrayStorage::U64(vs) => vs.iter().map(ToString::to_string).collect(),
        NdArrayStorage::F32(vs) => vs.iter().map(|&v| format_f32_mlir(v)).collect(),
        NdArrayStorage::F64(vs) => vs.iter().map(|&v| format_f64_mlir(v)).collect(),
        NdArrayStorage::C64(_) | NdArrayStorage::C128(_) => {
            return Err(not_implemented(format!(
                "mlir lowering: literal constants for dtype {:?} are not yet implemented",
                storage.dtype()
            )));
        }
    })
}

fn format_nested(elems: &[String], shape: &[usize]) -> String {
    if shape.is_empty() {
        return elems[0].clone();
    }
    let chunk = shape[1..].iter().product::<usize>();
    let items: Vec<String> = (0..shape[0])
        .map(|i| format_nested(&elems[i * chunk..(i + 1) * chunk], &shape[1..]))
        .collect();
    format!("[{}]", items.join(", "))
}

fn ndarray_host_to_dense(
    array: &NdArrayValue,
    shape: &[usize],
    dtype: DType,
) -> Result<String, CoreIrError> {
    if array.dtype() != dtype {
        return Err(value_error(format!(
            "mlir lowering: literal dtype {:?} does not match abstract dtype {dtype:?}",
            array.dtype()
        )));
    }
    if matches!(dtype, DType::Complex64 | DType::Complex128) {
        return Err(not_implemented(format!(
            "mlir lowering: literal constants for dtype {dtype:?} are not yet implemented"
        )));
    }
    if !array.is_scalar() && array.shape() != shape {
        return Err(value_error(format!(
            "mlir lowering: literal shape {:?} does not match abstract shape {shape:?}",
            array.shape()
        )));
    }
    let storage = array.storage();
    if storage.is_empty() || shape.contains(&0) {
        return Ok("dense<>".to_owned());
    }
    if let Some(splat) = format_host_splat(storage)? {
        return Ok(format!("dense<{splat}>"));
    }
    if storage.len() > MAX_INLINE_LITERAL_ELEMENTS {
        return Err(not_implemented(format!(
            "mlir lowering: literal tensor with {} elements exceeds inline constant limit ({MAX_INLINE_LITERAL_ELEMENTS})",
            storage.len()
        )));
    }
    let elems = format_host_storage_elements(storage)?;
    Ok(format!("dense<{}>", format_nested(&elems, array.shape())))
}

fn format_literal_dense(value: &CoreIrValue, aval: &AbstractValueRef) -> Result<String, CoreIrError> {
    let cmp = aval
        .comparison()
        .ok_or_else(|| value_error("mlir lowering requires shaped abstract values"))?;
    let dtype = cmp.dtype;
    let shape: Vec<usize> = cmp
        .shape
        .iter()
        .map(|d| {
            usize::try_from(d)
                .map_err(|_| value_error("mlir lowering: literal dimension overflows usize"))
        })
        .collect::<Result<_, _>>()?;

    let any = &**value as &dyn Any;
    if let Some(array) = any.downcast_ref::<NdArrayValue>() {
        return ndarray_host_to_dense(array, &shape, dtype);
    }
    if let Some(typed) = any.downcast_ref::<TypedNdArray>() {
        return ndarray_host_to_dense(typed.val(), &shape, dtype);
    }

    // JAX _array_mlir_constant_handler materializes scalar literals at lowering.
    let scalar = if let Some(array) = any.downcast_ref::<crate::_src::array::Array>() {
        if !shape.is_empty() || !array.shape().is_empty() {
            return Err(not_implemented("non-scalar device constants require runtime operands"));
        }
        let index = ndarray::IxDyn(&[]);
        match dtype {
            DType::Bool => array.to_host::<bool>()?[index].to_string(),
            DType::Int8 => array.to_host::<i8>()?[index].to_string(),
            DType::Int16 => array.to_host::<i16>()?[index].to_string(),
            DType::Int32 => array.to_host::<i32>()?[index].to_string(),
            DType::Int64 => array.to_host::<i64>()?[index].to_string(),
            DType::Uint8 => array.to_host::<u8>()?[index].to_string(),
            DType::Uint16 => array.to_host::<u16>()?[index].to_string(),
            DType::Uint32 => array.to_host::<u32>()?[index].to_string(),
            DType::Uint64 => array.to_host::<u64>()?[index].to_string(),
            DType::Float32 => format_f32_mlir(array.to_host::<f32>()?[index]),
            DType::Float64 => format_f64_mlir(array.to_host::<f64>()?[index]),
            _ => return Err(not_implemented(format!("unsupported scalar constant dtype {dtype:?}"))),
        }
    } else if let Some(&v) = any.downcast_ref::<bool>() {
        if dtype != DType::Bool {
            return Err(value_error(format!(
                "mlir lowering: bool literal does not match abstract dtype {dtype:?}"
            )));
        }
        if v { "true" } else { "false" }.to_owned()
    } else if let Some(&v) = any.downcast_ref::<f32>() {
        if dtype == DType::Float32 {
            format_f32_mlir(v)
        } else {
            format_float_for_dtype(f64::from(v), dtype)?
        }
    } else if let Some(&v) = any.downcast_ref::<f64>() {
        format_float_for_dtype(v, dtype)?
    } else if let Some(v) = any.downcast_ref::<TypedFloat>() {
        format_float_for_dtype(v.value(), dtype)?
    } else if let Some(&v) = any.downcast_ref::<i32>() {
        format_int_for_dtype(&BigInt::from(v), dtype)?
    } else if let Some(&v) = any.downcast_ref::<i64>() {
        format_int_for_dtype(&BigInt::from(v), dtype)?
    } else if let Some(&v) = any.downcast_ref::<u64>() {
        format_int_for_dtype(&BigInt::from(v), dtype)?
    } else if let Some(&v) = any.downcast_ref::<usize>() {
        format_int_for_dtype(&BigInt::from(v), dtype)?
    } else if let Some(v) = any.downcast_ref::<BigInt>() {
        format_int_for_dtype(v, dtype)?
    } else if let Some(v) = any.downcast_ref::<TypedInt>() {
        format_int_for_dtype(v.value(), dtype)?
    } else {
        return Err(not_implemented(
            "mlir lowering: literal constant kind is not yet implemented",
        ));
    };

    if shape.contains(&0) {
        return Ok("dense<>".to_owned());
    }
    Ok(format!("dense<{scalar}>"))
}

pub(super) fn resolve_atom(
    atom: &Atom,
    env: &[(Var, String)],
    body: &mut Vec<String>,
    next_ssa: &mut usize,
) -> Result<(String, String), CoreIrError> {
    let aval = atom.aval();
    let ty = aval_to_ir_type(&aval)?;
    match atom {
        Atom::Var(var) => {
            let name = lookup_var(env, var)
                .ok_or_else(|| value_error("mlir lowering: unbound variable in Jaxpr equation"))?;
            Ok((name, ty))
        }
        Atom::Literal(lit) => {
            let dense = format_literal_dense(&lit.val(), &aval)?;
            let name = format!("%v{}", *next_ssa);
            *next_ssa += 1;
            body.push(format!("    {name} = stablehlo.constant {dense} : {ty}"));
            Ok((name, ty))
        }
    }
}

pub(super) fn format_tensor_type<T: std::fmt::Display>(dims: &[T], elem: &str) -> String {
    if dims.is_empty() {
        format!("tensor<{elem}>")
    } else {
        let shape = dims
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("x");
        format!("tensor<{shape}x{elem}>")
    }
}

pub(super) fn parse_tensor_type(ty: &str) -> Result<(Vec<i64>, &str), CoreIrError> {
    let inner = ty
        .strip_prefix("tensor<")
        .and_then(|s| s.strip_suffix('>'))
        .ok_or_else(|| value_error(format!("mlir lowering: invalid tensor type {ty}")))?;
    let mut dims = Vec::new();
    let mut rest = inner;
    while let Some((head, tail)) = rest.split_once('x') {
        let Ok(dim) = head.parse::<i64>() else {
            break;
        };
        dims.push(dim);
        rest = tail;
    }
    Ok((dims, rest))
}

fn broadcast_shape(lhs: &[i64], rhs: &[i64]) -> Result<Vec<i64>, CoreIrError> {
    let out_rank = lhs.len().max(rhs.len());
    let mut out = Vec::with_capacity(out_rank);
    for i in 0..out_rank {
        let l = i
            .checked_sub(out_rank - lhs.len())
            .map_or(1, |idx| lhs[idx]);
        let r = i
            .checked_sub(out_rank - rhs.len())
            .map_or(1, |idx| rhs[idx]);
        if l == r {
            out.push(l);
        } else if l == 1 {
            out.push(r);
        } else if r == 1 {
            out.push(l);
        } else {
            return Err(value_error(format!(
                "mlir lowering: incompatible broadcast shapes {lhs:?} and {rhs:?}"
            )));
        }
    }
    Ok(out)
}

fn emit_broadcast_if_needed(
    name: String,
    in_ty: &str,
    target_shape: &[i64],
    body: &mut Vec<String>,
    next_ssa: &mut usize,
) -> Result<(String, String), CoreIrError> {
    let (in_shape, elem) = parse_tensor_type(in_ty)?;
    if in_shape == target_shape {
        return Ok((name, in_ty.to_owned()));
    }
    if in_shape.len() > target_shape.len() {
        return Err(value_error(format!(
            "mlir lowering: cannot broadcast shape {in_shape:?} to {target_shape:?}"
        )));
    }
    let offset = target_shape.len() - in_shape.len();
    let mut dims = Vec::with_capacity(in_shape.len());
    for (i, &in_dim) in in_shape.iter().enumerate() {
        let out_dim = target_shape[offset + i];
        if in_dim != out_dim && in_dim != 1 {
            return Err(value_error(format!(
                "mlir lowering: cannot broadcast shape {in_shape:?} to {target_shape:?}"
            )));
        }
        dims.push((offset + i).to_string());
    }
    let target_ty = format_tensor_type(target_shape, elem);
    let bcast_name = format!("%v{}", *next_ssa);
    *next_ssa += 1;
    body.push(format!(
        "    {bcast_name} = stablehlo.broadcast_in_dim {name}, dims = [{}] : ({in_ty}) -> {target_ty}",
        dims.join(", ")
    ));
    Ok((bcast_name, target_ty))
}

fn multi_broadcast_in_dim(
    lhs: String,
    lty: String,
    rhs: String,
    rty: String,
    body: &mut Vec<String>,
    next_ssa: &mut usize,
) -> Result<(String, String, String), CoreIrError> {
    let (lshape, _) = parse_tensor_type(&lty)?;
    let (rshape, _) = parse_tensor_type(&rty)?;
    if lshape == rshape {
        return Ok((lhs, rhs, lty));
    }
    let target = broadcast_shape(&lshape, &rshape)?;
    let (lhs, lty) = emit_broadcast_if_needed(lhs, &lty, &target, body, next_ssa)?;
    let (rhs, _) = emit_broadcast_if_needed(rhs, &rty, &target, body, next_ssa)?;
    Ok((lhs, rhs, lty))
}

fn format_i64_array(values: &[i64]) -> String {
    if values.is_empty() {
        "array<i64>".to_owned()
    } else {
        format!(
            "array<i64: {}>",
            values
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        )
    }
}

fn emit_select_tree(
    which: &str,
    pty: &str,
    wshape: &[i64],
    welem: &str,
    cmp_type: &str,
    offset: usize,
    cases: &[(String, String)],
    body: &mut Vec<String>,
    next_ssa: &mut usize,
    final_out: Option<&str>,
) -> String {
    if cases.len() == 1 {
        return cases[0].0.clone();
    }
    let mid = cases.len() / 2;
    let threshold = offset + mid;
    let scalar_ty = format!("tensor<{welem}>");
    let thresh_scalar = format!("%v{}", *next_ssa);
    *next_ssa += 1;
    body.push(format!(
        "    {thresh_scalar} = stablehlo.constant dense<{threshold}> : {scalar_ty}"
    ));
    let thresh = if wshape.is_empty() {
        thresh_scalar
    } else {
        let thresh_b = format!("%v{}", *next_ssa);
        *next_ssa += 1;
        body.push(format!(
            "    {thresh_b} = stablehlo.broadcast_in_dim {thresh_scalar}, dims = [] : ({scalar_ty}) -> {pty}"
        ));
        thresh_b
    };
    let pred_ty = format_tensor_type(&wshape, "i1");
    let pred = format!("%v{}", *next_ssa);
    *next_ssa += 1;
    body.push(format!(
        "    {pred} = stablehlo.compare LT, {which}, {thresh}, {cmp_type} : ({pty}, {pty}) -> {pred_ty}"
    ));
    let left = emit_select_tree(
        which,
        pty,
        wshape,
        welem,
        cmp_type,
        offset,
        &cases[..mid],
        body,
        next_ssa,
        None,
    );
    let right = emit_select_tree(
        which,
        pty,
        wshape,
        welem,
        cmp_type,
        offset + mid,
        &cases[mid..],
        body,
        next_ssa,
        None,
    );
    let case_ty = &cases[0].1;
    let out = match final_out {
        Some(name) => name.to_owned(),
        None => {
            let name = format!("%v{}", *next_ssa);
            *next_ssa += 1;
            name
        }
    };
    let line = format!(
        "    {out} = stablehlo.select {pred}, {left}, {right} : {pred_ty}, {case_ty}"
    );
    body.push(line);
    out
}

fn emit_binary_same_type(
    op: &str,
    out: &str,
    lhs: &str,
    rhs: &str,
    ty: &str,
) -> String {
    format!("    {out} = stablehlo.{op} {lhs}, {rhs} : {ty}")
}

fn emit_chlo_binary(
    op: &str,
    out: &str,
    lhs: &str,
    rhs: &str,
    ty: &str,
) -> String {
    format!("    {out} = \"chlo.{op}\"({lhs}, {rhs}) : ({ty}, {ty}) -> {ty}")
}

fn emit_unary_same_type(op: &str, out: &str, arg: &str, ty: &str) -> String {
    format!("    {out} = stablehlo.{op} {arg} : {ty}")
}

fn emit_chlo_unary(op: &str, out: &str, arg: &str, ty: &str) -> String {
    format!("    {out} = \"chlo.{op}\"({arg}) : ({ty}) -> {ty}")
}

fn extract_string(eqn: &JaxprEqn, key: &str) -> Result<String, CoreIrError> {
    let params = eqn.params();
    let guard = params.read().expect("params lock poisoned");
    guard
        .get(key)
        .and_then(|value| (&**value as &dyn Any).downcast_ref::<String>())
        .cloned()
        .ok_or_else(|| value_error(format!("mlir lowering: parameter '{key}' must be a string")))
}

fn extract_bool(eqn: &JaxprEqn, key: &str, default: bool) -> Result<bool, CoreIrError> {
    let params = eqn.params();
    let guard = params.read().expect("params lock poisoned");
    Ok(guard
        .get(key)
        .and_then(|value| (&**value as &dyn Any).downcast_ref::<bool>())
        .copied()
        .unwrap_or(default))
}

fn complex_component_type(ty: &str) -> String {
    ty.replace("complex<f32>", "f32")
        .replace("complex<f64>", "f64")
}


/// Lowering target: CPU adds the LAPACK FFI custom calls (`jax/_src/lax/linalg.py` CPU
/// lowerings); other targets keep the portable StableHLO operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoweringPlatform {
    Generic,
    Cpu,
}

pub fn lowering_platform_for_name(name: &str) -> LoweringPlatform {
    if name.eq_ignore_ascii_case("cpu") || name.eq_ignore_ascii_case("host") {
        LoweringPlatform::Cpu
    } else {
        LoweringPlatform::Generic
    }
}

/// Lower a nested jaxpr (cond branch, while cond/body) into its own line buffer and return the
/// `stablehlo.return` operands.
pub(super) fn lower_region(
    jaxpr: &crate::_src::core::Jaxpr,
    block_args: &[(String, String)],
    outer_env: &[(crate::_src::core::Var, String)],
    lines: &mut Vec<String>,
    next_ssa: &mut usize,
    platform: LoweringPlatform,
) -> Result<Vec<(String, String)>, CoreIrError> {
    let mut env = outer_env.to_vec();
    // Region-local constants (`constvars`) become literal constants in the region.
    let constvars = jaxpr.constvars().read().expect("constvars lock poisoned").clone();
    let consts = jaxpr.consts().read().expect("consts lock poisoned").clone();
    if constvars.len() != consts.len() {
        return Err(value_error(
            "mlir lowering: region constvars and consts disagree",
        ));
    }
    for (var, value) in constvars.into_iter().zip(consts.iter()) {
        let aval = var.aval();
        let ty = aval_to_ir_type(&aval)?;
        let dense = format_literal_dense(value, &aval)?;
        let name = format!("%v{}", *next_ssa);
        *next_ssa += 1;
        lines.push(format!("    {name} = stablehlo.constant {dense} : {ty}"));
        env.push((var, name));
    }
    let invars = jaxpr.invars().read().expect("invars lock poisoned").clone();
    if invars.len() != block_args.len() {
        return Err(value_error(format!(
            "mlir lowering: region expects {} operands, got {}",
            invars.len(),
            block_args.len()
        )));
    }
    for (var, (name, _)) in invars.iter().zip(block_args) {
        env.push((var.clone(), name.clone()));
    }
    let eqns = jaxpr.eqns().read().expect("eqns lock poisoned").clone();
    for eqn in eqns {
        emit_eqn(&eqn, &mut env, lines, next_ssa, platform)?;
    }
    let mut returns = Vec::new();
    for atom in jaxpr.outvars().read().expect("outvars lock poisoned").clone() {
        returns.push(resolve_atom(&atom, &env, lines, next_ssa)?);
    }
    Ok(returns)
}

/// `(%a: T)` / `(%a: T, %b: U)` block-argument signature.
pub(super) fn block_signature(args: &[(String, String)]) -> String {
    args.iter()
        .map(|(name, ty)| format!("{name}: {ty}"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// `(T, U)` result signature for nested regions.
pub(super) fn tuple_signature(types: &[String]) -> String {
    if types.len() == 1 {
        types[0].clone()
    } else {
        format!("({})", types.join(", "))
    }
}

/// Indent nested region lines so the module stays readable.
pub(super) fn indent_lines(lines: &[String]) -> String {
    lines
        .iter()
        .map(|line| format!("      {line}"))
        .collect::<Vec<_>>()
        .join("\n")
}


/// `_column_major_matrix_layout(dim)` from `jax/_src/lax/linalg.py`.
fn column_major_matrix_layout(dim: usize) -> Vec<i64> {
    let mut layout = Vec::with_capacity(dim);
    if dim >= 2 {
        layout.push(dim as i64 - 2);
        layout.push(dim as i64 - 1);
        for d in (0..dim.saturating_sub(2)).rev() {
            layout.push(d as i64);
        }
    } else {
        for d in 0..dim {
            layout.push(d as i64);
        }
    }
    layout
}

/// XLA's default row-major layout: minor_to_major descending.
fn row_major_layout(rank: usize) -> Vec<i64> {
    (0..rank).rev().map(|d| d as i64).collect()
}

/// MLIR text for an `operand_layouts`/`result_layouts` entry.
fn layout_attr_text(layout: &[i64]) -> String {
    let rank = layout.len();
    if rank == 0 {
        "dense<> : tensor<0xindex>".to_owned()
    } else if rank == 1 {
        format!("dense<{}> : tensor<1xindex>", layout[0])
    } else {
        let values = layout
            .iter()
            .map(|v| v.to_string())
            .collect::<Vec<_>>()
            .join(", ");
        format!("dense<[{values}]> : tensor<{rank}xindex>")
    }
}

fn fresh_ssa(next_ssa: &mut usize) -> String {
    let name = format!("%v{}", *next_ssa);
    *next_ssa += 1;
    name
}

fn nan_literal_for(dtype: DType) -> &'static str {
    match dtype {
        DType::Float32 => "0x7FC00000",
        DType::Float64 => "0x7FF8000000000000",
        DType::Complex64 => "(0x7FC00000,0x7FC00000)",
        _ => "(0x7FF8000000000000,0x7FF8000000000000)",
    }
}


fn emit_eqn(
    eqn: &JaxprEqn,
    env: &mut Vec<(Var, String)>,
    body: &mut Vec<String>,
    next_ssa: &mut usize,
    platform: LoweringPlatform,
) -> Result<(), CoreIrError> {
    let name = eqn.primitive().name().map_err(CoreIrError::Source)?;
    let invars = eqn.invars().read().expect("invars lock poisoned").clone();
    let outvars = eqn.outvars().read().expect("outvars lock poisoned").clone();

    if name == "lu" {
        return lapack::lower_lu_eqn(&invars, &outvars, env, body, next_ssa, platform);
    }
    if name == "geqrf" {
        return lapack::lower_geqrf_eqn(&invars, &outvars, env, body, next_ssa, platform);
    }
    if name == "qr" {
        return lapack::lower_qr_eqn(eqn, &invars, &outvars, env, body, next_ssa, platform);
    }
    if name == "geqp3" {
        return lapack::lower_geqp3_eqn(&invars, &outvars, env, body, next_ssa, platform);
    }
    if name == "eigh" {
        return lapack::lower_eigh_eqn(eqn, &invars, &outvars, env, body, next_ssa, platform);
    }
    if name == "eig" {
        return lapack::lower_eig_eqn(eqn, &invars, &outvars, env, body, next_ssa, platform);
    }
    if name == "svd" {
        return lapack::lower_svd_eqn(eqn, &invars, &outvars, env, body, next_ssa, platform);
    }
    if name == "schur" {
        return lapack::lower_schur_eqn(eqn, &invars, &outvars, env, body, next_ssa, platform);
    }

    if matches!(name.as_str(), "sort" | "top_k") {
        let out_names: Vec<String> = (0..outvars.len())
            .map(|_| {
                let name = format!("%v{}", *next_ssa);
                *next_ssa += 1;
                name
            })
            .collect();
        if outvars.is_empty() || invars.is_empty() {
            return Err(value_error(format!("{name} requires operands and outputs")));
        }
        let operands: Vec<(String, String)> = invars
            .iter()
            .map(|atom| resolve_atom(atom, env, body, next_ssa))
            .collect::<Result<_, _>>()?;
        let out_types: Vec<String> = outvars
            .iter()
            .map(|var| aval_to_ir_type(&var.aval()))
            .collect::<Result<_, _>>()?;
        let line = if name == "top_k" {
            if invars.len() != 1 || outvars.len() != 2 {
                return Err(value_error("top_k expects one operand and two outputs"));
            }
            let k = extract_int(eqn, "k")?;
            format!(
                "    {} = chlo.top_k {} {{k = {k} : i64}} : ({}) -> ({})",
                out_names.join(", "),
                operands[0].0,
                operands[0].1,
                out_types.join(", ")
            )
        } else {
            let dimension = extract_int(eqn, "dimension")?;
            let is_stable = extract_bool(eqn, "is_stable", true)?;
            let num_keys = extract_int(eqn, "num_keys")
                .map(|n| usize::try_from(n).unwrap_or(1))
                .unwrap_or(1)
                .clamp(1, operands.len());
            let mut block_args = Vec::with_capacity(operands.len() * 2);
            let mut key_info = Vec::with_capacity(num_keys);
            for (idx, (_, ty)) in operands.iter().enumerate() {
                let (_, elem) = parse_tensor_type(ty)?;
                let scalar_ty = format!("tensor<{elem}>");
                if idx < num_keys {
                    let cmp_type = if elem == "i1" || elem.starts_with("ui") {
                        "UNSIGNED"
                    } else if elem.starts_with('i') {
                        "SIGNED"
                    } else {
                        "FLOAT"
                    };
                    key_info.push((idx, scalar_ty.clone(), cmp_type));
                }
                block_args.push(format!("%sort_lhs{idx}: {scalar_ty}"));
                block_args.push(format!("%sort_rhs{idx}: {scalar_ty}"));
            }
            // Lexicographic comparator over the first `num_keys` operands (lax.py:11058).
            let mut cmp_lines = Vec::new();
            let mut pred_var = String::new();
            for (idx, scalar_ty, cmp_type) in key_info.into_iter().rev() {
                let lhs = format!("%sort_lhs{idx}");
                let rhs = format!("%sort_rhs{idx}");
                let lt = if num_keys == 1 {
                    "%sort_cmp".to_owned()
                } else {
                    format!("%sort_lt{idx}")
                };
                cmp_lines.push(format!(
                    "      {lt} = stablehlo.compare LT, {lhs}, {rhs}, {cmp_type} : ({scalar_ty}, {scalar_ty}) -> tensor<i1>"
                ));
                if pred_var.is_empty() {
                    pred_var = lt;
                } else {
                    let eq = format!("%sort_eq{idx}");
                    let tie = format!("%sort_tie{idx}");
                    let next = format!("%sort_cmp{idx}");
                    cmp_lines.push(format!(
                        "      {eq} = stablehlo.compare EQ, {lhs}, {rhs}, {cmp_type} : ({scalar_ty}, {scalar_ty}) -> tensor<i1>"
                    ));
                    cmp_lines.push(format!(
                        "      {tie} = stablehlo.and {eq}, {pred_var} : tensor<i1>"
                    ));
                    cmp_lines.push(format!(
                        "      {next} = stablehlo.or {lt}, {tie} : tensor<i1>"
                    ));
                    pred_var = next;
                }
            }
            let out_sig = if out_types.len() == 1 {
                out_types[0].clone()
            } else {
                format!("({})", out_types.join(", "))
            };
            format!(
                "    {} = \"stablehlo.sort\"({}) ({{\n    ^bb0({}):\n{}\n      stablehlo.return {pred_var} : tensor<i1>\n    }}) {{dimension = {dimension} : i64, is_stable = {is_stable}}} : ({}) -> {out_sig}",
                out_names.join(", "),
                operands
                    .iter()
                    .map(|(name, _)| name.as_str())
                    .collect::<Vec<_>>()
                    .join(", "),
                block_args.join(", "),
                cmp_lines.join("\n"),
                operands
                    .iter()
                    .map(|(_, ty)| ty.as_str())
                    .collect::<Vec<_>>()
                    .join(", "),
            )
        };
        for (var, name) in outvars.into_iter().zip(out_names) {
            env.push((var, name));
        }
        body.push(line);
        return Ok(());
    }

    // Source `jax/_src/lax/lax.py:9156-9168` (`_split_lower`): one `stablehlo.slice` per output.
    if name == "split" {
        if invars.len() != 1 {
            return Err(value_error("split expects 1 operand"));
        }
        let (arg, aty) = resolve_atom(&invars[0], env, body, next_ssa)?;
        let (in_dims, _) = parse_tensor_type(&aty)?;
        let sizes = extract_int_list(eqn, "sizes")?;
        let axis_raw = extract_int(eqn, "axis")?;
        let rank = in_dims.len() as i64;
        if axis_raw < 0 || axis_raw >= rank {
            return Err(value_error(format!(
                "split axis {axis_raw} out of bounds for rank {rank}"
            )));
        }
        if outvars.len() != sizes.len() {
            return Err(value_error(format!(
                "split output count {} does not match sizes length {}",
                outvars.len(),
                sizes.len()
            )));
        }
        let axis = axis_raw as usize;
        let mut offset = 0_i64;
        for (var, size) in outvars.into_iter().zip(sizes) {
            if size < 0 {
                return Err(value_error(format!(
                    "split sizes must be non-negative, got {size}"
                )));
            }
            let out_name = format!("%v{}", *next_ssa);
            *next_ssa += 1;
            let out_ty = aval_to_ir_type(&var.aval())?;
            let limit = offset + size;
            let spec = in_dims
                .iter()
                .enumerate()
                .map(|(d, &dim)| {
                    if d == axis {
                        format!("{offset}:{limit}:1")
                    } else {
                        format!("0:{dim}:1")
                    }
                })
                .collect::<Vec<_>>()
                .join(", ");
            body.push(format!(
                "    {out_name} = stablehlo.slice {arg} [{spec}] : ({aty}) -> {out_ty}"
            ));
            env.push((var, out_name));
            offset = limit;
        }
        if offset != in_dims[axis] {
            return Err(value_error(format!(
                "split sizes sum ({offset}) does not match dimension size {}",
                in_dims[axis]
            )));
        }
        return Ok(());
    }

    // Source `jax/_src/ad_checkpoint.py:821-851` (`_remat_lowering`): inline sub-jaxpr,
    // inserting one `stablehlo.optimization_barrier` over marked inputs when differentiated.
    if matches!(name.as_str(), "remat" | "remat2") {
        let jaxpr = eqn
            .params()
            .read()
            .expect("JaxprParams lock poisoned")
            .get("jaxpr")
            .and_then(|v| (&**v as &dyn Any).downcast_ref::<Jaxpr>().cloned())
            .ok_or_else(|| value_error("remat requires a jaxpr parameter"))?;
        let mut operands: Vec<(String, String)> = invars
            .iter()
            .map(|atom| resolve_atom(atom, env, body, next_ssa))
            .collect::<Result<_, _>>()?;
        let differentiated = extract_bool(eqn, "differentiated", false)?;
        if differentiated {
            let flags: Vec<bool> = {
                let params = eqn.params();
                let guard = params.read().expect("params lock poisoned");
                match guard.get("prevent_cse") {
                    Some(v) if v.downcast_ref::<bool>().is_some() => {
                        vec![*v.downcast_ref::<bool>().unwrap(); operands.len()]
                    }
                    Some(v)
                        if v.downcast_ref::<crate::_src::tree_util::RustTreeTuple>()
                            .is_some() =>
                    {
                        let tuple = &v
                            .downcast_ref::<crate::_src::tree_util::RustTreeTuple>()
                            .unwrap()
                            .0;
                        if tuple.len() != operands.len() {
                            return Err(value_error(format!(
                                "remat prevent_cse tuple length {} does not match operand count {}",
                                tuple.len(),
                                operands.len()
                            )));
                        }
                        tuple
                            .iter()
                            .map(|item| {
                                item.downcast_ref::<bool>().copied().ok_or_else(|| {
                                    value_error("remat prevent_cse elements must be booleans")
                                })
                            })
                            .collect::<Result<Vec<_>, _>>()?
                    }
                    None => vec![true; operands.len()],
                    Some(_) => {
                        return Err(value_error(
                            "remat prevent_cse must be a bool or tuple of bools",
                        ));
                    }
                }
            };
            let barrier_indices: Vec<usize> = flags
                .iter()
                .enumerate()
                .filter_map(|(idx, &flag)| flag.then_some(idx))
                .collect();
            if barrier_indices.len() == 1 {
                let idx = barrier_indices[0];
                let barrier = format!("%v{}", *next_ssa);
                *next_ssa += 1;
                body.push(format!(
                    "    {barrier} = stablehlo.optimization_barrier {} : {}",
                    operands[idx].0, operands[idx].1
                ));
                operands[idx].0 = barrier;
            } else if barrier_indices.len() > 1 {
                let barrier_names: Vec<String> = barrier_indices
                    .iter()
                    .map(|_| {
                        let name = format!("%v{}", *next_ssa);
                        *next_ssa += 1;
                        name
                    })
                    .collect();
                let in_names: Vec<&str> = barrier_indices
                    .iter()
                    .map(|&idx| operands[idx].0.as_str())
                    .collect();
                let in_tys: Vec<&str> = barrier_indices
                    .iter()
                    .map(|&idx| operands[idx].1.as_str())
                    .collect();
                let tys_str = in_tys.join(", ");
                body.push(format!(
                    "    {} = \"stablehlo.optimization_barrier\"({}) : ({tys_str}) -> ({tys_str})",
                    barrier_names.join(", "),
                    in_names.join(", ")
                ));
                for (idx, name) in barrier_indices.into_iter().zip(barrier_names) {
                    operands[idx].0 = name;
                }
            }
        }
        let returns = lower_region(&jaxpr, &operands, &[], body, next_ssa, platform)?;
        if returns.len() != outvars.len() {
            return Err(value_error(format!(
                "remat jaxpr returned {} outputs but equation expects {}",
                returns.len(),
                outvars.len()
            )));
        }
        for (var, (ret_name, _)) in outvars.into_iter().zip(returns) {
            env.push((var, ret_name));
        }
        return Ok(());
    }

    if matches!(name.as_str(), "cond" | "while") {
        return conditionals::lower_cond_or_while(
            eqn, &name, &invars, &outvars, env, body, next_ssa, platform,
        );
    }

    if name == "reduce_window" {
        return indexing::lower_reduce_window(eqn, &invars, &outvars, env, body, next_ssa, platform);
    }

    if outvars.len() != 1 {
        return Err(not_implemented(format!(
            "mlir lowering: primitive '{name}' with {} outputs is not yet supported",
            outvars.len()
        )));
    }

    // Source `jax/_src/interpreters/mlir.py:3261`: stop_gradient lowers to identity.
    if name == "stop_gradient" {
        if invars.len() != 1 {
            return Err(value_error("stop_gradient expects 1 operand"));
        }
        let (src, _) = resolve_atom(&invars[0], env, body, next_ssa)?;
        env.push((outvars[0].clone(), src));
        return Ok(());
    }

    let out_name = format!("%v{}", *next_ssa);
    *next_ssa += 1;
    let out_ty = aval_to_ir_type(&outvars[0].aval())?;

    if let Some(line) = elementwise::lower(
        eqn, &name, &invars, &outvars, env, body, next_ssa, platform, &out_name, &out_ty,
    )? {
        env.push((outvars[0].clone(), out_name));
        if !line.is_empty() {
            body.push(line);
        }
        return Ok(());
    }
    if let Some(line) = array_ops::lower(
        eqn, &name, &invars, &outvars, env, body, next_ssa, platform, &out_name, &out_ty,
    )? {
        env.push((outvars[0].clone(), out_name));
        if !line.is_empty() {
            body.push(line);
        }
        return Ok(());
    }
    if let Some(line) = indexing::lower(
        eqn, &name, &invars, &outvars, env, body, next_ssa, platform, &out_name, &out_ty,
    )? {
        env.push((outvars[0].clone(), out_name));
        if !line.is_empty() {
            body.push(line);
        }
        return Ok(());
    }
    Err(not_implemented(format!(
        "mlir lowering: primitive '{name}' is not yet implemented"
    )))
}

fn reduction_op_and_init(reducer: &str, elem_ty: &str) -> Result<(&'static str, &'static str), CoreIrError> {
    let floating = matches!(elem_ty, "f16" | "bf16" | "f32" | "f64");
    let signed_int = matches!(elem_ty, "i2" | "i4" | "i8" | "i16" | "i32" | "i64");
    let unsigned_int = matches!(elem_ty, "ui1" | "ui2" | "ui4" | "ui8" | "ui16" | "ui32" | "ui64");
    let is_int = signed_int || unsigned_int;
    match reducer {
        "sum" => {
            if floating {
                Ok(("add", "0.0"))
            } else if elem_ty.starts_with("complex") {
                Ok(("add", "(0.0, 0.0)"))
            } else if elem_ty == "i1" {
                Ok(("add", "false"))
            } else if is_int {
                Ok(("add", "0"))
            } else {
                Err(not_implemented(format!(
                    "mlir lowering: reduce_sum unsupported dtype {elem_ty}"
                )))
            }
        }
        "prod" => {
            if floating {
                Ok(("multiply", "1.0"))
            } else if elem_ty.starts_with("complex") {
                Ok(("multiply", "(1.0, 0.0)"))
            } else if elem_ty == "i1" {
                Ok(("multiply", "true"))
            } else if is_int {
                Ok(("multiply", "1"))
            } else {
                Err(not_implemented(format!(
                    "mlir lowering: reduce_prod unsupported dtype {elem_ty}"
                )))
            }
        }
        "and" => {
            let init = match elem_ty {
                "i1" => "true",
                "i2" | "i4" | "i8" | "i16" | "i32" | "i64" => "-1",
                "ui1" => "1",
                "ui2" => "3",
                "ui4" => "15",
                "ui8" => "255",
                "ui16" => "65535",
                "ui32" => "4294967295",
                "ui64" => "18446744073709551615",
                _ => {
                    return Err(not_implemented(format!(
                        "mlir lowering: reduce_and unsupported dtype {elem_ty}"
                    )));
                }
            };
            Ok(("and", init))
        }
        "or" | "xor" => {
            let op = if reducer == "or" { "or" } else { "xor" };
            if elem_ty == "i1" {
                Ok((op, "false"))
            } else if is_int {
                Ok((op, "0"))
            } else {
                Err(not_implemented(format!(
                    "mlir lowering: reduce_{reducer} unsupported dtype {elem_ty}"
                )))
            }
        }
        "max" => {
            let init = match elem_ty {
                "f16" => "0xFC00",
                "bf16" => "0xFF80",
                "f32" => "0xFF800000",
                "f64" => "0xFFF0000000000000",
                "i1" => "false",
                "i8" => "-128",
                "i16" => "-32768",
                "i32" => "-2147483648",
                "i64" => "-9223372036854775808",
                "ui8" | "ui16" | "ui32" | "ui64" => "0",
                _ => {
                    return Err(not_implemented(format!(
                        "mlir lowering: reduce_max unsupported dtype {elem_ty}"
                    )));
                }
            };
            Ok(("maximum", init))
        }
        "min" => {
            let init = match elem_ty {
                "f16" => "0x7C00",
                "bf16" => "0x7F80",
                "f32" => "0x7F800000",
                "f64" => "0x7FF0000000000000",
                "i1" => "true",
                "i8" => "127",
                "i16" => "32767",
                "i32" => "2147483647",
                "i64" => "9223372036854775807",
                "ui8" => "255",
                "ui16" => "65535",
                "ui32" => "4294967295",
                "ui64" => "18446744073709551615",
                _ => {
                    return Err(not_implemented(format!(
                        "mlir lowering: reduce_min unsupported dtype {elem_ty}"
                    )));
                }
            };
            Ok(("minimum", init))
        }
        other => Err(not_implemented(format!(
            "mlir lowering: unsupported reducer '{other}'"
        ))),
    }
}

pub(super) fn extract_int(eqn: &JaxprEqn, key: &str) -> Result<i64, CoreIrError> {
    let prim_name = eqn.primitive().name().map_err(CoreIrError::Source)?;
    let params = eqn.params();
    let guard = params.read().expect("params lock poisoned");
    let Some(value) = guard.get(key) else {
        return Err(value_error(format!(
            "mlir lowering: missing required parameter '{key}' on '{prim_name}'"
        )));
    };
    if let Some(&n) = (&**value as &dyn Any).downcast_ref::<i64>() {
        return Ok(n);
    }
    if let Some(n) = (&**value as &dyn Any).downcast_ref::<BigInt>() {
        return i64::try_from(n)
            .map_err(|_| value_error(format!("parameter '{key}' overflows i64")));
    }
    Err(value_error(format!(
        "mlir lowering: parameter '{key}' must be an integer"
    )))
}

/// Decode one integer sequence stored as `Vec<i64>`, `Vec<BigInt>`, or a `RustTreeTuple` of
/// `BigInt`/`i64` scalars (what `lax::usizes` builds).
fn ints_from_value(any: &dyn Any) -> Option<Vec<i64>> {
    if let Some(ints) = any.downcast_ref::<Vec<i64>>() {
        return Some(ints.clone());
    }
    if let Some(ints) = any.downcast_ref::<Vec<BigInt>>() {
        return ints.iter().map(|n| i64::try_from(n).ok()).collect();
    }
    let tuple = any.downcast_ref::<crate::_src::tree_util::RustTreeTuple>()?;
    tuple
        .0
        .iter()
        .map(|item| {
            let item = &**item as &dyn Any;
            if let Some(&n) = item.downcast_ref::<i64>() {
                Some(n)
            } else {
                item.downcast_ref::<BigInt>()
                    .and_then(|n| i64::try_from(n).ok())
            }
        })
        .collect()
}

/// Read a tuple of integer sequences (gather/scatter `dimension_numbers`).
fn extract_int_tuple(eqn: &JaxprEqn, key: &str) -> Result<Vec<Vec<i64>>, CoreIrError> {
    let prim_name = eqn.primitive().name().map_err(CoreIrError::Source)?;
    let params = eqn.params();
    let guard = params.read().expect("params lock poisoned");
    let Some(value) = guard.get(key) else {
        return Err(value_error(format!(
            "mlir lowering: missing required parameter '{key}' on '{prim_name}'"
        )));
    };
    let Some(tuple) = (&**value as &dyn Any).downcast_ref::<crate::_src::tree_util::RustTreeTuple>()
    else {
        return Err(value_error(format!(
            "mlir lowering: parameter '{key}' must be a tuple of integer sequences"
        )));
    };
    tuple
        .0
        .iter()
        .map(|item| {
            ints_from_value(&**item as &dyn Any).ok_or_else(|| {
                value_error(format!(
                    "mlir lowering: parameter '{key}' must be a tuple of integer sequences"
                ))
            })
        })
        .collect()
}

fn extract_int_list(eqn: &JaxprEqn, key: &str) -> Result<Vec<i64>, CoreIrError> {
    let prim_name = eqn.primitive().name().map_err(CoreIrError::Source)?;
    let params = eqn.params();
    let guard = params.read().expect("params lock poisoned");
    let Some(value) = guard.get(key) else {
        return Err(value_error(format!(
            "mlir lowering: missing required parameter '{key}' on '{prim_name}'"
        )));
    };
    if let Some(ints) = (&**value as &dyn Any).downcast_ref::<Vec<i64>>() {
        return Ok(ints.clone());
    }
    if let Some(ints) = (&**value as &dyn Any).downcast_ref::<Vec<BigInt>>() {
        return ints
            .iter()
            .map(|n| {
                i64::try_from(n)
                    .map_err(|_| value_error(format!("parameter '{key}' overflows i64")))
            })
            .collect();
    }
    if let Some(tuple) = (&**value as &dyn Any).downcast_ref::<crate::_src::tree_util::RustTreeTuple>()
    {
        return tuple
            .0
            .iter()
            .map(|item| {
                let any = &**item as &dyn Any;
                if let Some(&n) = any.downcast_ref::<i64>() {
                    Ok(n)
                } else if let Some(n) = any.downcast_ref::<BigInt>() {
                    i64::try_from(n)
                        .map_err(|_| value_error(format!("parameter '{key}' overflows i64")))
                } else {
                    Err(value_error(format!(
                        "mlir lowering: parameter '{key}' must be an integer sequence"
                    )))
                }
            })
            .collect();
    }
    Err(value_error(format!(
        "mlir lowering: parameter '{key}' must be an integer sequence"
    )))
}

/// Lower a [`Jaxpr`] to a textual StableHLO MLIR module string.
pub fn lower_jaxpr_to_stablehlo(module_name: &str, jaxpr: &Jaxpr) -> Result<String, CoreIrError> {
    lower_jaxpr_to_stablehlo_with_consts(module_name, jaxpr, &[]).map(|(mlir, _)| mlir)
}

/// Lower a [`Jaxpr`] to StableHLO MLIR, inlining literalable `constvars` when
/// `consts.len() == jaxpr.constvars().len()`.
///
/// Returns `(mlir, remaining_const_indices)` where `remaining_const_indices`
/// lists the `constvars` indices that stayed as runtime `%arg` parameters.
pub fn lower_jaxpr_to_stablehlo_with_consts(
    module_name: &str,
    jaxpr: &Jaxpr,
    consts: &[CoreIrValue],
) -> Result<(String, Vec<usize>), CoreIrError> {
    lower_jaxpr_to_stablehlo_with_consts_for_platform(
        module_name,
        jaxpr,
        consts,
        LoweringPlatform::Generic,
    )
}

/// Lower a [`Jaxpr`] for a specific platform (CPU uses the LAPACK FFI custom calls).
pub fn lower_jaxpr_to_stablehlo_with_consts_for_platform(
    module_name: &str,
    jaxpr: &Jaxpr,
    consts: &[CoreIrValue],
    platform: LoweringPlatform,
) -> Result<(String, Vec<usize>), CoreIrError> {
    if module_name.is_empty() {
        return Err(value_error("StableHLO module name must not be empty"));
    }
    let mut env: Vec<(Var, String)> = Vec::new();
    let mut args: Vec<String> = Vec::new();
    let mut body: Vec<String> = Vec::new();
    let mut remaining_const_indices: Vec<usize> = Vec::new();
    let mut next_arg = 0usize;

    let constvars = jaxpr
        .constvars()
        .read()
        .expect("constvars lock poisoned")
        .clone();
    let inline_consts = consts.len() == constvars.len();
    for (i, var) in constvars.into_iter().enumerate() {
        let aval = var.aval();
        let ty = aval_to_ir_type(&aval)?;
        if inline_consts {
            if let Ok(dense) = format_literal_dense(&consts[i], &aval) {
                let name = format!("%c{i}");
                body.push(format!("    {name} = stablehlo.constant {dense} : {ty}"));
                env.push((var, name));
                continue;
            }
        }
        let name = format!("%arg{next_arg}");
        next_arg += 1;
        env.push((var, name.clone()));
        args.push(format!("{name}: {ty}"));
        remaining_const_indices.push(i);
    }

    let invars = jaxpr.invars().read().expect("invars lock poisoned").clone();
    for var in invars {
        let ty = aval_to_ir_type(&var.aval())?;
        let name = format!("%arg{next_arg}");
        next_arg += 1;
        env.push((var, name.clone()));
        args.push(format!("{name}: {ty}"));
    }

    let mut next_ssa = 0usize;
    let eqns = jaxpr.eqns().read().expect("eqns lock poisoned").clone();
    for eqn in eqns {
        emit_eqn(&eqn, &mut env, &mut body, &mut next_ssa, platform)?;
    }

    let mut ret_vals: Vec<String> = Vec::new();
    let mut ret_tys: Vec<String> = Vec::new();
    let outvars = jaxpr
        .outvars()
        .read()
        .expect("outvars lock poisoned")
        .clone();
    for atom in outvars {
        let (name, ty) = resolve_atom(&atom, &env, &mut body, &mut next_ssa)?;
        ret_vals.push(name);
        ret_tys.push(ty);
    }

    let ret_sig = if ret_tys.len() == 1 {
        ret_tys[0].clone()
    } else {
        format!("({})", ret_tys.join(", "))
    };
    let ret_line = if ret_vals.is_empty() {
        "    return".to_owned()
    } else {
        format!(
            "    return {} : {}",
            ret_vals.join(", "),
            ret_tys.join(", ")
        )
    };

    let mut lines = Vec::with_capacity(body.len() + 5);
    lines.push(format!("module @{module_name} {{"));
    lines.push(format!(
        "  func.func public @main({}) -> {ret_sig} {{",
        args.join(", ")
    ));
    lines.extend(body);
    lines.push(ret_line);
    lines.push("  }".to_owned());
    lines.push("}".to_owned());
    Ok((lines.join("\n"), remaining_const_indices))
}
