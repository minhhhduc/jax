//! Textual StableHLO lowering for JAX `Jaxpr` programs
//! (upstream `jax/_src/interpreters/mlir.py`).
//!
//! Produces valid textual StableHLO MLIR modules suitable for passing directly
//! to PJRT's `PJRT_Client_Compile` with format `"mlir"`. Primitives and literal
//! kinds without a lowering rule return an explicit `NotImplementedError`.

use std::any::Any;

use num_bigint::BigInt;

use crate::_src::core::{value_error, 
    AbstractValueRef, Atom, CoreIrError, CoreIrValue, Jaxpr, JaxprEqn, ShapedArray, SourceError,
    SourceErrorClass, Var,
};
use crate::_src::dtypes::DType;
use crate::_src::host_array::{HostArray, HostStorage};
use crate::_src::literals::{TypedFloat, TypedInt, TypedNdArray};

fn not_implemented(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::NotImplementedError,
        message,
    ))
}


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
    if cmp.shape.is_empty() {
        return Ok(format!("tensor<{elem}>"));
    }
    let dims: Vec<String> = cmp.shape.iter().map(|d| d.to_string()).collect();
    Ok(format!("tensor<{}x{elem}>", dims.join("x")))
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

fn format_host_splat(storage: &HostStorage) -> Result<Option<String>, CoreIrError> {
    fn all_same<T: Copy>(slice: &[T], eq: impl Fn(T, T) -> bool) -> bool {
        let first = slice[0];
        slice[1..].iter().all(|&v| eq(first, v))
    }
    Ok(match storage {
        HostStorage::Bool(vs) => all_same(vs, |a, b| a == b)
            .then(|| if vs[0] { "true" } else { "false" }.to_owned()),
        HostStorage::I8(vs) => all_same(vs, |a, b| a == b).then(|| vs[0].to_string()),
        HostStorage::I16(vs) => all_same(vs, |a, b| a == b).then(|| vs[0].to_string()),
        HostStorage::I32(vs) => all_same(vs, |a, b| a == b).then(|| vs[0].to_string()),
        HostStorage::I64(vs) => all_same(vs, |a, b| a == b).then(|| vs[0].to_string()),
        HostStorage::U8(vs) => all_same(vs, |a, b| a == b).then(|| vs[0].to_string()),
        HostStorage::U16(vs) => all_same(vs, |a, b| a == b).then(|| vs[0].to_string()),
        HostStorage::U32(vs) => all_same(vs, |a, b| a == b).then(|| vs[0].to_string()),
        HostStorage::U64(vs) => all_same(vs, |a, b| a == b).then(|| vs[0].to_string()),
        HostStorage::F32(vs) => {
            all_same(vs, |a, b| a.to_bits() == b.to_bits()).then(|| format_f32_mlir(vs[0]))
        }
        HostStorage::F64(vs) => {
            all_same(vs, |a, b| a.to_bits() == b.to_bits()).then(|| format_f64_mlir(vs[0]))
        }
        HostStorage::C64(_) | HostStorage::C128(_) => {
            return Err(not_implemented(format!(
                "mlir lowering: literal constants for dtype {:?} are not yet implemented",
                storage.dtype()
            )));
        }
    })
}

fn format_host_storage_elements(storage: &HostStorage) -> Result<Vec<String>, CoreIrError> {
    Ok(match storage {
        HostStorage::Bool(vs) => vs
            .iter()
            .map(|&v| if v { "true" } else { "false" }.to_owned())
            .collect(),
        HostStorage::I8(vs) => vs.iter().map(ToString::to_string).collect(),
        HostStorage::I16(vs) => vs.iter().map(ToString::to_string).collect(),
        HostStorage::I32(vs) => vs.iter().map(ToString::to_string).collect(),
        HostStorage::I64(vs) => vs.iter().map(ToString::to_string).collect(),
        HostStorage::U8(vs) => vs.iter().map(ToString::to_string).collect(),
        HostStorage::U16(vs) => vs.iter().map(ToString::to_string).collect(),
        HostStorage::U32(vs) => vs.iter().map(ToString::to_string).collect(),
        HostStorage::U64(vs) => vs.iter().map(ToString::to_string).collect(),
        HostStorage::F32(vs) => vs.iter().map(|&v| format_f32_mlir(v)).collect(),
        HostStorage::F64(vs) => vs.iter().map(|&v| format_f64_mlir(v)).collect(),
        HostStorage::C64(_) | HostStorage::C128(_) => {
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

fn host_array_to_dense(
    array: &HostArray,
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
    if let Some(array) = any.downcast_ref::<HostArray>() {
        return host_array_to_dense(array, &shape, dtype);
    }
    if let Some(typed) = any.downcast_ref::<TypedNdArray>() {
        return host_array_to_dense(typed.val(), &shape, dtype);
    }

    let scalar = if let Some(&v) = any.downcast_ref::<bool>() {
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

fn resolve_atom(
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

fn parse_tensor_type(ty: &str) -> Result<(Vec<i64>, &str), CoreIrError> {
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
    let target_ty = if target_shape.is_empty() {
        format!("tensor<{elem}>")
    } else {
        let shape_str = target_shape
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("x");
        format!("tensor<{shape_str}x{elem}>")
    };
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
    let pred_ty = if wshape.is_empty() {
        "tensor<i1>".to_owned()
    } else {
        let shape_str = wshape
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("x");
        format!("tensor<{shape_str}xi1>")
    };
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
    let line = if pred_ty == *case_ty {
        format!("    {out} = stablehlo.select {pred}, {left}, {right} : {case_ty}")
    } else {
        format!("    {out} = stablehlo.select {pred}, {left}, {right} : {pred_ty}, {case_ty}")
    };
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
    emit_binary_dialect("stablehlo", op, out, lhs, rhs, ty)
}

fn emit_binary_dialect(
    dialect: &str,
    op: &str,
    out: &str,
    lhs: &str,
    rhs: &str,
    ty: &str,
) -> String {
    format!("    {out} = {dialect}.{op} {lhs}, {rhs} : {ty}")
}

fn emit_unary_same_type(op: &str, out: &str, arg: &str, ty: &str) -> String {
    emit_unary_dialect("stablehlo", op, out, arg, ty)
}

fn emit_unary_dialect(dialect: &str, op: &str, out: &str, arg: &str, ty: &str) -> String {
    // Non-StableHLO dialects (chlo) must use the generic custom-operation form; the
    // bare `chlo.asin %x : ty` spelling is not valid MLIR and fails to parse.
    if dialect == "stablehlo" {
        format!("    {out} = {dialect}.{op} {arg} : {ty}")
    } else {
        format!("    {out} = \"{dialect}.{op}\"({arg}) : ({ty}) -> {ty}")
    }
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
fn lower_region(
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
fn block_signature(args: &[(String, String)]) -> String {
    args.iter()
        .map(|(name, ty)| format!("{name}: {ty}"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// `(T, U)` result signature for nested regions.
fn tuple_signature(types: &[String]) -> String {
    if types.len() == 1 {
        types[0].clone()
    } else {
        format!("({})", types.join(", "))
    }
}

/// Indent nested region lines so the module stays readable.
fn indent_lines(lines: &[String]) -> String {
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

/// CPU lowering for `schur_p`: `stablehlo.custom_call @lapack_<p>gees_ffi`.
fn lower_schur_eqn(
    eqn: &JaxprEqn,
    invars: &[Atom],
    outvars: &[Var],
    env: &mut Vec<(Var, String)>,
    body: &mut Vec<String>,
    next_ssa: &mut usize,
    platform: LoweringPlatform,
) -> Result<(), CoreIrError> {
    if invars.len() != 1 {
        return Err(value_error("schur expects 1 operand"));
    }
    let compute_vectors = extract_bool(eqn, "compute_schur_vectors", true)?;
    let expected_outvars = if compute_vectors { 2 } else { 1 };
    if outvars.len() != expected_outvars {
        return Err(value_error("schur output count does not match compute_schur_vectors"));
    }
    let (arg, aty) = resolve_atom(&invars[0], env, body, next_ssa)?;
    let dtype = outvars[0]
        .aval()
        .comparison()
        .map(|comparison| comparison.dtype)
        .ok_or_else(|| value_error("schur output must be a shaped array"))?;
    if platform != LoweringPlatform::Cpu
        || !matches!(
            dtype,
            DType::Float32 | DType::Float64 | DType::Complex64 | DType::Complex128
        )
    {
        return Err(not_implemented(
            "mlir lowering: schur supports the CPU LAPACK custom call for float/complex dtypes only",
        ));
    }
    let (dims, _elem) = parse_tensor_type(&aty)?;
    let rank = dims.len();
    if rank < 2 {
        return Err(value_error("schur operand must have rank >= 2"));
    }
    let shape: Vec<usize> = dims.iter().map(|&d| d.max(0) as usize).collect();
    let n = shape[rank - 1];
    let batch_shape = &shape[..rank - 2];
    let batch_rank = rank - 2;
    let batch_big: Vec<BigInt> = batch_shape.iter().map(|&d| BigInt::from(d)).collect();
    let complex = matches!(dtype, DType::Complex64 | DType::Complex128);
    let prefix = match dtype {
        DType::Float32 => 's',
        DType::Float64 => 'd',
        DType::Complex64 => 'c',
        _ => 'z',
    };
    let target = format!("lapack_{prefix}gees_ffi");
    let mode_u8: u8 = if compute_vectors { b'V' } else { b'N' };
    let mut eig_shape: Vec<BigInt> = batch_big.clone();
    eig_shape.push(BigInt::from(n));
    let eig_ty = aval_to_ir_type(&AbstractValueRef::new(ShapedArray::new(
        eig_shape,
        dtype,
        false,
    )))?;
    let sel_ty = aval_to_ir_type(&AbstractValueRef::new(ShapedArray::new(
        batch_big.clone(),
        DType::Int32,
        false,
    )))?;
    let info_ty = sel_ty.clone();
    let info_pred_ty = aval_to_ir_type(&AbstractValueRef::new(ShapedArray::new(
        batch_big.clone(),
        DType::Bool,
        false,
    )))?;
    let result_count = if complex { 5 } else { 6 };
    let result_types = if complex {
        format!("{aty}, {aty}, {eig_ty}, {sel_ty}, {info_ty}")
    } else {
        format!("{aty}, {aty}, {eig_ty}, {eig_ty}, {sel_ty}, {info_ty}")
    };
    let col = layout_attr_text(&column_major_matrix_layout(rank));
    let row_eig = layout_attr_text(&row_major_layout(rank - 1));
    let row_info = layout_attr_text(&row_major_layout(batch_rank));
    let result_layouts = if complex {
        format!("{col}, {col}, {row_eig}, {row_info}, {row_info}")
    } else {
        format!("{col}, {col}, {row_eig}, {row_eig}, {row_info}, {row_info}")
    };
    let out_names: Vec<String> = (0..outvars.len()).map(|_| fresh_ssa(next_ssa)).collect();
    let mut lines: Vec<String> = Vec::new();
    let call = fresh_ssa(next_ssa);
    lines.push(format!(
        "    {call}:{result_count} = stablehlo.custom_call @{target}({arg}) {{backend_config = \"\", mhlo.backend_config = {{mode = {mode_u8} : ui8, sort = {sort_u8} : ui8}}, mhlo.frontend_attributes = {{num_batch_dims = \"{batch_rank}\"}}, operand_layouts = [{col}], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 0, operand_tuple_indices = []>], result_layouts = [{result_layouts}]}} : ({aty}) -> ({result_types})",
        sort_u8 = b'N',
    ));
    let t_ref = format!("{call}#0");
    let z_ref = format!("{call}#1");
    let info_ref = format!("{call}#{}", result_count - 1);
    let zero = fresh_ssa(next_ssa);
    lines.push(format!(
        "    {zero} = stablehlo.constant dense<0> : tensor<i32>"
    ));
    let zero_info = if info_ty == "tensor<i32>" {
        zero.clone()
    } else {
        let b = fresh_ssa(next_ssa);
        lines.push(format!(
            "    {b} = stablehlo.broadcast_in_dim {zero}, dims = [] : (tensor<i32>) -> {info_ty}"
        ));
        b
    };
    let ok = fresh_ssa(next_ssa);
    lines.push(format!(
        "    {ok} = stablehlo.compare EQ, {info_ref}, {zero_info}, SIGNED : ({info_ty}, {info_ty}) -> {info_pred_ty}"
    ));
    let batch_dims_attr = (0..batch_rank)
        .map(|d| d.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    let mut select_pred_shape: Vec<BigInt> = batch_big.clone();
    select_pred_shape.push(BigInt::from(1));
    select_pred_shape.push(BigInt::from(1));
    let select_pred_ty = aval_to_ir_type(&AbstractValueRef::new(ShapedArray::new(
        select_pred_shape,
        DType::Bool,
        false,
    )))?;
    let ok_select = fresh_ssa(next_ssa);
    lines.push(format!(
        "    {ok_select} = stablehlo.broadcast_in_dim {ok}, dims = [{batch_dims_attr}] : ({info_pred_ty}) -> {select_pred_ty}"
    ));
    let nan_literal = nan_literal_for(dtype);
    let scalar_ty = aval_to_ir_type(&AbstractValueRef::new(ShapedArray::new(
        Vec::new(),
        dtype,
        false,
    )))?;
    let nan = fresh_ssa(next_ssa);
    lines.push(format!(
        "    {nan} = stablehlo.constant dense<{nan_literal}> : {scalar_ty}"
    ));
    let nan_b = fresh_ssa(next_ssa);
    lines.push(format!(
        "    {nan_b} = stablehlo.broadcast_in_dim {nan}, dims = [] : ({scalar_ty}) -> {aty}"
    ));
    let out_pred_ty = aval_to_ir_type(&AbstractValueRef::new(ShapedArray::new(
        shape.iter().map(|&d| BigInt::from(d)).collect(),
        DType::Bool,
        false,
    )))?;
    let out_dims_attr = (0..rank)
        .map(|d| d.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    let ok_out = if out_pred_ty == select_pred_ty {
        ok_select.clone()
    } else {
        let b = fresh_ssa(next_ssa);
        lines.push(format!(
            "    {b} = stablehlo.broadcast_in_dim {ok_select}, dims = [{out_dims_attr}] : ({select_pred_ty}) -> {out_pred_ty}"
        ));
        b
    };
    lines.push(format!(
        "    {} = stablehlo.select {ok_out}, {t_ref}, {nan_b} : {out_pred_ty}, {aty}",
        out_names[0]
    ));
    if compute_vectors {
        lines.push(format!(
            "    {} = stablehlo.select {ok_out}, {z_ref}, {nan_b} : {out_pred_ty}, {aty}",
            out_names[1]
        ));
    }
    body.extend(lines);
    for (var, name) in outvars.iter().cloned().zip(out_names) {
        env.push((var, name));
    }
    Ok(())
}

/// CPU lowering for `svd_p`: `stablehlo.custom_call @lapack_<p>gesdd_ffi`.
fn lower_svd_eqn(
    eqn: &JaxprEqn,
    invars: &[Atom],
    outvars: &[Var],
    env: &mut Vec<(Var, String)>,
    body: &mut Vec<String>,
    next_ssa: &mut usize,
    platform: LoweringPlatform,
) -> Result<(), CoreIrError> {
    if invars.len() != 1 {
        return Err(value_error("svd expects 1 operand"));
    }
    let full_matrices = extract_bool(eqn, "full_matrices", true)?;
    let compute_uv = extract_bool(eqn, "compute_uv", true)?;
    let expected_outvars = if compute_uv { 3 } else { 1 };
    if outvars.len() != expected_outvars {
        return Err(value_error("svd output count does not match compute_uv"));
    }
    let (arg, aty) = resolve_atom(&invars[0], env, body, next_ssa)?;
    let s_ty = aval_to_ir_type(&outvars[0].aval())?;
    let s_dtype = outvars[0]
        .aval()
        .comparison()
        .map(|comparison| comparison.dtype)
        .ok_or_else(|| value_error("svd singular values must be a shaped array"))?;
    let (dims, elem) = parse_tensor_type(&aty)?;
    let v_dtype = match elem {
        "f32" => DType::Float32,
        "f64" => DType::Float64,
        "complex<f32>" => DType::Complex64,
        "complex<f64>" => DType::Complex128,
        _ => {
            return Err(not_implemented(format!(
                "mlir lowering: svd unsupported operand element type {elem}"
            )));
        }
    };
    if platform != LoweringPlatform::Cpu {
        return Err(not_implemented(
            "mlir lowering: svd supports the CPU LAPACK custom call only",
        ));
    }
    let rank = dims.len();
    if rank < 2 {
        return Err(value_error("svd operand must have rank >= 2"));
    }
    let shape: Vec<usize> = dims.iter().map(|&d| d.max(0) as usize).collect();
    let m = shape[rank - 2];
    let n = shape[rank - 1];
    let k = m.min(n);
    let batch_shape = &shape[..rank - 2];
    let batch_rank = rank - 2;
    let batch_big: Vec<BigInt> = batch_shape.iter().map(|&d| BigInt::from(d)).collect();
    let prefix = match v_dtype {
        DType::Float32 => 's',
        DType::Float64 => 'd',
        DType::Complex64 => 'c',
        _ => 'z',
    };
    let target = format!("lapack_{prefix}gesdd_ffi");
    let mode_u8: u8 = if !compute_uv {
        78
    } else if !full_matrices {
        83
    } else {
        65
    };
    let u_cols = if full_matrices { m } else { k };
    let vt_rows = if full_matrices { n } else { k };
    let (u_ty, vt_ty) = if compute_uv {
        (
            aval_to_ir_type(&outvars[1].aval())?,
            aval_to_ir_type(&outvars[2].aval())?,
        )
    } else {
        let mut u_shape: Vec<BigInt> = batch_big.clone();
        u_shape.push(BigInt::from(m));
        u_shape.push(BigInt::from(u_cols));
        let mut vt_shape: Vec<BigInt> = batch_big.clone();
        vt_shape.push(BigInt::from(vt_rows));
        vt_shape.push(BigInt::from(n));
        (
            aval_to_ir_type(&AbstractValueRef::new(ShapedArray::new(
                u_shape,
                v_dtype,
                false,
            )))?,
            aval_to_ir_type(&AbstractValueRef::new(ShapedArray::new(
                vt_shape,
                v_dtype,
                false,
            )))?,
        )
    };
    let info_ty = aval_to_ir_type(&AbstractValueRef::new(ShapedArray::new(
        batch_big.clone(),
        DType::Int32,
        false,
    )))?;
    let info_pred_ty = aval_to_ir_type(&AbstractValueRef::new(ShapedArray::new(
        batch_big.clone(),
        DType::Bool,
        false,
    )))?;
    let out_names: Vec<String> = (0..outvars.len()).map(|_| fresh_ssa(next_ssa)).collect();
    let mut lines: Vec<String> = Vec::new();
    let call = fresh_ssa(next_ssa);
    lines.push(format!(
        "    {call}:5 = stablehlo.custom_call @{target}({arg}) {{backend_config = \"\", mhlo.backend_config = {{mode = {mode_u8} : ui8}}, mhlo.frontend_attributes = {{num_batch_dims = \"{batch_rank}\"}}, operand_layouts = [{}], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 0, operand_tuple_indices = []>], result_layouts = [{}, {}, {}, {}, {}]}} : ({aty}) -> ({aty}, {s_ty}, {u_ty}, {vt_ty}, {info_ty})",
        layout_attr_text(&column_major_matrix_layout(rank)),
        layout_attr_text(&column_major_matrix_layout(rank)),
        layout_attr_text(&row_major_layout(rank - 1)),
        layout_attr_text(&column_major_matrix_layout(rank)),
        layout_attr_text(&column_major_matrix_layout(rank)),
        layout_attr_text(&row_major_layout(batch_rank)),
    ));
    let s_ref = format!("{call}#1");
    let u_ref = format!("{call}#2");
    let vt_ref = format!("{call}#3");
    let info_ref = format!("{call}#4");

    let zero = fresh_ssa(next_ssa);
    lines.push(format!(
        "    {zero} = stablehlo.constant dense<0> : tensor<i32>"
    ));
    let zero_info = if info_ty == "tensor<i32>" {
        zero.clone()
    } else {
        let b = fresh_ssa(next_ssa);
        lines.push(format!(
            "    {b} = stablehlo.broadcast_in_dim {zero}, dims = [] : (tensor<i32>) -> {info_ty}"
        ));
        b
    };
    let ok = fresh_ssa(next_ssa);
    lines.push(format!(
        "    {ok} = stablehlo.compare EQ, {info_ref}, {zero_info}, SIGNED : ({info_ty}, {info_ty}) -> {info_pred_ty}"
    ));
    let batch_dims_attr = (0..batch_rank)
        .map(|d| d.to_string())
        .collect::<Vec<_>>()
        .join(", ");

    // Mask s (batch + [k]).
    let mut s_pred_shape: Vec<BigInt> = batch_big.clone();
    s_pred_shape.push(BigInt::from(k));
    let s_pred_ty = aval_to_ir_type(&AbstractValueRef::new(ShapedArray::new(
        s_pred_shape,
        DType::Bool,
        false,
    )))?;
    let ok_s = fresh_ssa(next_ssa);
    lines.push(format!(
        "    {ok_s} = stablehlo.broadcast_in_dim {ok}, dims = [{batch_dims_attr}] : ({info_pred_ty}) -> {s_pred_ty}"
    ));
    let scalar_s_ty = aval_to_ir_type(&AbstractValueRef::new(ShapedArray::new(
        Vec::new(),
        s_dtype,
        false,
    )))?;
    let nan_s = fresh_ssa(next_ssa);
    lines.push(format!(
        "    {nan_s} = stablehlo.constant dense<{}> : {scalar_s_ty}",
        nan_literal_for(s_dtype)
    ));
    let nan_s_b = fresh_ssa(next_ssa);
    lines.push(format!(
        "    {nan_s_b} = stablehlo.broadcast_in_dim {nan_s}, dims = [] : ({scalar_s_ty}) -> {s_ty}"
    ));
    lines.push(format!(
        "    {} = stablehlo.select {ok_s}, {s_ref}, {nan_s_b} : {s_pred_ty}, {s_ty}",
        out_names[0]
    ));

    if compute_uv {
        let mut select_pred_shape: Vec<BigInt> = batch_big.clone();
        select_pred_shape.push(BigInt::from(1));
        select_pred_shape.push(BigInt::from(1));
        let select_pred_ty = aval_to_ir_type(&AbstractValueRef::new(ShapedArray::new(
            select_pred_shape,
            DType::Bool,
            false,
        )))?;
        let ok_select = fresh_ssa(next_ssa);
        lines.push(format!(
            "    {ok_select} = stablehlo.broadcast_in_dim {ok}, dims = [{batch_dims_attr}] : ({info_pred_ty}) -> {select_pred_ty}"
        ));
        let out_dims_attr = (0..rank)
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join(", ");
        // u mask
        let mut u_pred_shape: Vec<BigInt> = batch_big.clone();
        u_pred_shape.push(BigInt::from(m));
        u_pred_shape.push(BigInt::from(u_cols));
        let u_pred_ty = aval_to_ir_type(&AbstractValueRef::new(ShapedArray::new(
            u_pred_shape,
            DType::Bool,
            false,
        )))?;
        let ok_u = if u_pred_ty == select_pred_ty {
            ok_select.clone()
        } else {
            let b = fresh_ssa(next_ssa);
            lines.push(format!(
                "    {b} = stablehlo.broadcast_in_dim {ok_select}, dims = [{out_dims_attr}] : ({select_pred_ty}) -> {u_pred_ty}"
            ));
            b
        };
        let scalar_v_ty = aval_to_ir_type(&AbstractValueRef::new(ShapedArray::new(
            Vec::new(),
            v_dtype,
            false,
        )))?;
        let nan_v = fresh_ssa(next_ssa);
        lines.push(format!(
            "    {nan_v} = stablehlo.constant dense<{}> : {scalar_v_ty}",
            nan_literal_for(v_dtype)
        ));
        let nan_u_b = fresh_ssa(next_ssa);
        lines.push(format!(
            "    {nan_u_b} = stablehlo.broadcast_in_dim {nan_v}, dims = [] : ({scalar_v_ty}) -> {u_ty}"
        ));
        lines.push(format!(
            "    {} = stablehlo.select {ok_u}, {u_ref}, {nan_u_b} : {u_pred_ty}, {u_ty}",
            out_names[1]
        ));
        // vt mask
        let mut vt_pred_shape: Vec<BigInt> = batch_big.clone();
        vt_pred_shape.push(BigInt::from(vt_rows));
        vt_pred_shape.push(BigInt::from(n));
        let vt_pred_ty = aval_to_ir_type(&AbstractValueRef::new(ShapedArray::new(
            vt_pred_shape,
            DType::Bool,
            false,
        )))?;
        let ok_vt = if vt_pred_ty == select_pred_ty {
            ok_select
        } else {
            let b = fresh_ssa(next_ssa);
            lines.push(format!(
                "    {b} = stablehlo.broadcast_in_dim {ok_select}, dims = [{out_dims_attr}] : ({select_pred_ty}) -> {vt_pred_ty}"
            ));
            b
        };
        let nan_vt_b = fresh_ssa(next_ssa);
        lines.push(format!(
            "    {nan_vt_b} = stablehlo.broadcast_in_dim {nan_v}, dims = [] : ({scalar_v_ty}) -> {vt_ty}"
        ));
        lines.push(format!(
            "    {} = stablehlo.select {ok_vt}, {vt_ref}, {nan_vt_b} : {vt_pred_ty}, {vt_ty}",
            out_names[2]
        ));
    }

    body.extend(lines);
    for (var, name) in outvars.iter().cloned().zip(out_names) {
        env.push((var, name));
    }
    Ok(())
}

/// CPU lowering for `eigh_p`: `stablehlo.custom_call @lapack_<p>{sy,he}evd_ffi`.
fn lower_eigh_eqn(
    eqn: &JaxprEqn,
    invars: &[Atom],
    outvars: &[Var],
    env: &mut Vec<(Var, String)>,
    body: &mut Vec<String>,
    next_ssa: &mut usize,
    platform: LoweringPlatform,
) -> Result<(), CoreIrError> {
    if invars.len() != 1 || outvars.len() != 2 {
        return Err(value_error("eigh expects one operand and two outputs"));
    }
    let (arg, aty) = resolve_atom(&invars[0], env, body, next_ssa)?;
    let v_ty = aval_to_ir_type(&outvars[0].aval())?;
    let w_ty = aval_to_ir_type(&outvars[1].aval())?;
    let v_dtype = outvars[0]
        .aval()
        .comparison()
        .map(|comparison| comparison.dtype)
        .ok_or_else(|| value_error("eigh output must be a shaped array"))?;
    let w_dtype = outvars[1]
        .aval()
        .comparison()
        .map(|comparison| comparison.dtype)
        .ok_or_else(|| value_error("eigh eigenvalues must be a shaped array"))?;
    if platform != LoweringPlatform::Cpu
        || !matches!(
            v_dtype,
            DType::Float32 | DType::Float64 | DType::Complex64 | DType::Complex128
        )
    {
        return Err(not_implemented(
            "mlir lowering: eigh supports the CPU LAPACK custom call for float/complex dtypes only",
        ));
    }
    let (dims, _elem) = parse_tensor_type(&aty)?;
    let rank = dims.len();
    if rank < 2 {
        return Err(value_error("eigh operand must have rank >= 2"));
    }
    let lower = extract_bool(eqn, "lower", true)?;
    let (prefix, kind) = match v_dtype {
        DType::Float32 => ('s', "sy"),
        DType::Float64 => ('d', "sy"),
        DType::Complex64 => ('c', "he"),
        _ => ('z', "he"),
    };
    let target = format!("lapack_{prefix}{kind}evd_ffi");
    let shape: Vec<usize> = dims.iter().map(|&d| d.max(0) as usize).collect();
    let n = shape[rank - 1];
    let batch_shape = &shape[..rank - 2];
    let batch_rank = rank - 2;
    let batch_big: Vec<BigInt> = batch_shape.iter().map(|&d| BigInt::from(d)).collect();
    let info_ty = aval_to_ir_type(&AbstractValueRef::new(ShapedArray::new(
        batch_big.clone(),
        DType::Int32,
        false,
    )))?;
    let info_pred_ty = aval_to_ir_type(&AbstractValueRef::new(ShapedArray::new(
        batch_big.clone(),
        DType::Bool,
        false,
    )))?;
    let out_names: Vec<String> = (0..2).map(|_| fresh_ssa(next_ssa)).collect();
    let mut lines: Vec<String> = Vec::new();
    let uplo: u8 = if lower { b'L' } else { b'U' };
    let call = fresh_ssa(next_ssa);
    lines.push(format!(
        "    {call}:3 = stablehlo.custom_call @{target}({arg}) {{backend_config = \"\", mhlo.backend_config = {{mode = 86 : ui8, uplo = {uplo} : ui8}}, mhlo.frontend_attributes = {{num_batch_dims = \"{batch_rank}\"}}, operand_layouts = [{}], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 0, operand_tuple_indices = []>], result_layouts = [{}, {}, {}]}} : ({aty}) -> ({v_ty}, {w_ty}, {info_ty})",
        layout_attr_text(&column_major_matrix_layout(rank)),
        layout_attr_text(&column_major_matrix_layout(rank)),
        layout_attr_text(&row_major_layout(rank - 1)),
        layout_attr_text(&row_major_layout(batch_rank)),
    ));
    let v_ref = format!("{call}#0");
    let w_ref = format!("{call}#1");
    let info_ref = format!("{call}#2");

    let zero = fresh_ssa(next_ssa);
    lines.push(format!(
        "    {zero} = stablehlo.constant dense<0> : tensor<i32>"
    ));
    let zero_info = if info_ty == "tensor<i32>" {
        zero.clone()
    } else {
        let b = fresh_ssa(next_ssa);
        lines.push(format!(
            "    {b} = stablehlo.broadcast_in_dim {zero}, dims = [] : (tensor<i32>) -> {info_ty}"
        ));
        b
    };
    let ok = fresh_ssa(next_ssa);
    lines.push(format!(
        "    {ok} = stablehlo.compare EQ, {info_ref}, {zero_info}, SIGNED : ({info_ty}, {info_ty}) -> {info_pred_ty}"
    ));
    let batch_dims_attr = (0..batch_rank)
        .map(|d| d.to_string())
        .collect::<Vec<_>>()
        .join(", ");

    // Mask v (batch + [n, n]) with NaN when info != 0.
    let mut select_pred_shape: Vec<BigInt> = batch_big.clone();
    select_pred_shape.push(BigInt::from(1));
    select_pred_shape.push(BigInt::from(1));
    let select_pred_ty = aval_to_ir_type(&AbstractValueRef::new(ShapedArray::new(
        select_pred_shape,
        DType::Bool,
        false,
    )))?;
    let ok_select = fresh_ssa(next_ssa);
    lines.push(format!(
        "    {ok_select} = stablehlo.broadcast_in_dim {ok}, dims = [{batch_dims_attr}] : ({info_pred_ty}) -> {select_pred_ty}"
    ));
    let scalar_v_ty = aval_to_ir_type(&AbstractValueRef::new(ShapedArray::new(
        Vec::new(),
        v_dtype,
        false,
    )))?;
    let nan_v = fresh_ssa(next_ssa);
    lines.push(format!(
        "    {nan_v} = stablehlo.constant dense<{}> : {scalar_v_ty}",
        nan_literal_for(v_dtype)
    ));
    let nan_v_b = fresh_ssa(next_ssa);
    lines.push(format!(
        "    {nan_v_b} = stablehlo.broadcast_in_dim {nan_v}, dims = [] : ({scalar_v_ty}) -> {v_ty}"
    ));
    let v_pred_ty = aval_to_ir_type(&AbstractValueRef::new(ShapedArray::new(
        shape.iter().map(|&d| BigInt::from(d)).collect(),
        DType::Bool,
        false,
    )))?;
    let out_dims_attr = (0..rank)
        .map(|d| d.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    let ok_v = if v_pred_ty == select_pred_ty {
        ok_select
    } else {
        let b = fresh_ssa(next_ssa);
        lines.push(format!(
            "    {b} = stablehlo.broadcast_in_dim {ok_select}, dims = [{out_dims_attr}] : ({select_pred_ty}) -> {v_pred_ty}"
        ));
        b
    };
    lines.push(format!(
        "    {} = stablehlo.select {ok_v}, {v_ref}, {nan_v_b} : {v_pred_ty}, {v_ty}",
        out_names[0]
    ));

    // Mask w (batch + [n]) with NaN when info != 0.
    let mut w_pred_shape: Vec<BigInt> = batch_big.clone();
    w_pred_shape.push(BigInt::from(n));
    let w_pred_ty = aval_to_ir_type(&AbstractValueRef::new(ShapedArray::new(
        w_pred_shape,
        DType::Bool,
        false,
    )))?;
    let ok_w = fresh_ssa(next_ssa);
    lines.push(format!(
        "    {ok_w} = stablehlo.broadcast_in_dim {ok}, dims = [{batch_dims_attr}] : ({info_pred_ty}) -> {w_pred_ty}"
    ));
    let scalar_w_ty = aval_to_ir_type(&AbstractValueRef::new(ShapedArray::new(
        Vec::new(),
        w_dtype,
        false,
    )))?;
    let nan_w = fresh_ssa(next_ssa);
    lines.push(format!(
        "    {nan_w} = stablehlo.constant dense<{}> : {scalar_w_ty}",
        nan_literal_for(w_dtype)
    ));
    let nan_w_b = fresh_ssa(next_ssa);
    lines.push(format!(
        "    {nan_w_b} = stablehlo.broadcast_in_dim {nan_w}, dims = [] : ({scalar_w_ty}) -> {w_ty}"
    ));
    lines.push(format!(
        "    {} = stablehlo.select {ok_w}, {w_ref}, {nan_w_b} : {w_pred_ty}, {w_ty}",
        out_names[1]
    ));

    body.extend(lines);
    for (var, name) in outvars.iter().cloned().zip(out_names) {
        env.push((var, name));
    }
    Ok(())
}

/// CPU lowering for `geqrf_p`: `stablehlo.custom_call @lapack_<p>geqrf_ffi`.
fn lower_geqrf_eqn(
    invars: &[Atom],
    outvars: &[Var],
    env: &mut Vec<(Var, String)>,
    body: &mut Vec<String>,
    next_ssa: &mut usize,
    platform: LoweringPlatform,
) -> Result<(), CoreIrError> {
    if invars.len() != 1 || outvars.len() != 2 {
        return Err(value_error("geqrf expects one operand and two outputs"));
    }
    let (arg, aty) = resolve_atom(&invars[0], env, body, next_ssa)?;
    let tau_ty = aval_to_ir_type(&outvars[1].aval())?;
    let dtype = outvars[0]
        .aval()
        .comparison()
        .map(|comparison| comparison.dtype)
        .ok_or_else(|| value_error("geqrf output must be a shaped array"))?;
    if platform != LoweringPlatform::Cpu
        || !matches!(
            dtype,
            DType::Float32 | DType::Float64 | DType::Complex64 | DType::Complex128
        )
    {
        return Err(not_implemented(
            "mlir lowering: geqrf supports the CPU LAPACK custom call for float/complex dtypes only",
        ));
    }
    let (dims, _elem) = parse_tensor_type(&aty)?;
    let rank = dims.len();
    if rank < 2 {
        return Err(value_error("geqrf operand must have rank >= 2"));
    }
    let prefix = match dtype {
        DType::Float32 => 's',
        DType::Float64 => 'd',
        DType::Complex64 => 'c',
        _ => 'z',
    };
    let target = format!("lapack_{prefix}geqrf_ffi");
    let batch_rank = rank - 2;
    let call = fresh_ssa(next_ssa);
    let line = format!(
        "    {call}:2 = stablehlo.custom_call @{target}({arg}) {{backend_config = \"\", mhlo.backend_config = {{}}, mhlo.frontend_attributes = {{num_batch_dims = \"{batch_rank}\"}}, operand_layouts = [{}], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 0, operand_tuple_indices = []>], result_layouts = [{}, {}]}} : ({aty}) -> ({aty}, {tau_ty})",
        layout_attr_text(&column_major_matrix_layout(rank)),
        layout_attr_text(&column_major_matrix_layout(rank)),
        layout_attr_text(&row_major_layout(rank - 1)),
    );
    body.push(line);
    env.push((outvars[0].clone(), format!("{call}#0")));
    env.push((outvars[1].clone(), format!("{call}#1")));
    Ok(())
}

/// CPU lowering for `geqp3_p`: `stablehlo.custom_call @lapack_<p>geqp3_ffi`.
fn lower_geqp3_eqn(
    invars: &[Atom],
    outvars: &[Var],
    env: &mut Vec<(Var, String)>,
    body: &mut Vec<String>,
    next_ssa: &mut usize,
    platform: LoweringPlatform,
) -> Result<(), CoreIrError> {
    if invars.len() != 2 || outvars.len() != 3 {
        return Err(value_error("geqp3 expects two operands and three outputs"));
    }
    let (a, aty) = resolve_atom(&invars[0], env, body, next_ssa)?;
    let (jpvt, jty) = resolve_atom(&invars[1], env, body, next_ssa)?;
    let tau_ty = aval_to_ir_type(&outvars[2].aval())?;
    let dtype = outvars[0]
        .aval()
        .comparison()
        .map(|comparison| comparison.dtype)
        .ok_or_else(|| value_error("geqp3 output must be a shaped array"))?;
    if platform != LoweringPlatform::Cpu
        || !matches!(
            dtype,
            DType::Float32 | DType::Float64 | DType::Complex64 | DType::Complex128
        )
    {
        return Err(not_implemented(
            "mlir lowering: geqp3 supports the CPU LAPACK custom call for float/complex dtypes only",
        ));
    }
    let (dims, _elem) = parse_tensor_type(&aty)?;
    let rank = dims.len();
    if rank < 2 {
        return Err(value_error("geqp3 operand must have rank >= 2"));
    }
    let prefix = match dtype {
        DType::Float32 => 's',
        DType::Float64 => 'd',
        DType::Complex64 => 'c',
        _ => 'z',
    };
    let target = format!("lapack_{prefix}geqp3_ffi");
    let batch_rank = rank - 2;
    let call = fresh_ssa(next_ssa);
    let line = format!(
        "    {call}:3 = stablehlo.custom_call @{target}({a}, {jpvt}) {{backend_config = \"\", mhlo.backend_config = {{}}, mhlo.frontend_attributes = {{num_batch_dims = \"{batch_rank}\"}}, operand_layouts = [{}, {}], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 0, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [1], operand_index = 1, operand_tuple_indices = []>], result_layouts = [{}, {}, {}]}} : ({aty}, {jty}) -> ({aty}, {jty}, {tau_ty})",
        layout_attr_text(&column_major_matrix_layout(rank)),
        layout_attr_text(&row_major_layout(rank - 1)),
        layout_attr_text(&column_major_matrix_layout(rank)),
        layout_attr_text(&row_major_layout(rank - 1)),
        layout_attr_text(&row_major_layout(rank - 1)),
    );
    body.push(line);
    env.push((outvars[0].clone(), format!("{call}#0")));
    env.push((outvars[1].clone(), format!("{call}#1")));
    env.push((outvars[2].clone(), format!("{call}#2")));
    Ok(())
}

/// CPU lowering for `lu_p` (`jax/_src/lax/linalg.py::_lu_cpu_gpu_lowering`):
/// `stablehlo.custom_call @lapack_<p>getrf_ffi` for the packed factor + pivots + info,
/// 0-based pivots, NaN masking on `info >= 0` failure, and `lu_pivots_to_permutation`
/// unrolled over the static swap count.
fn lower_lu_eqn(
    invars: &[Atom],
    outvars: &[Var],
    env: &mut Vec<(Var, String)>,
    body: &mut Vec<String>,
    next_ssa: &mut usize,
    platform: LoweringPlatform,
) -> Result<(), CoreIrError> {
    if invars.len() != 1 || outvars.len() != 3 {
        return Err(value_error("lu expects one operand and three outputs"));
    }
    let (arg, aty) = resolve_atom(&invars[0], env, body, next_ssa)?;
    let out_ty0 = aval_to_ir_type(&outvars[0].aval())?;
    let out_ty1 = aval_to_ir_type(&outvars[1].aval())?;
    let out_ty2 = aval_to_ir_type(&outvars[2].aval())?;
    let dtype = outvars[0]
        .aval()
        .comparison()
        .map(|comparison| comparison.dtype)
        .ok_or_else(|| value_error("lu output must be a shaped array"))?;
    if platform != LoweringPlatform::Cpu
        || !matches!(
            dtype,
            DType::Float32 | DType::Float64 | DType::Complex64 | DType::Complex128
        )
    {
        return Err(not_implemented(
            "mlir lowering: lu supports the CPU LAPACK custom call for float/complex dtypes only",
        ));
    }
    let (dims, _elem) = parse_tensor_type(&aty)?;
    let rank = dims.len();
    if rank < 2 {
        return Err(value_error("lu operand must have rank >= 2"));
    }
    let shape: Vec<usize> = dims.iter().map(|&d| d.max(0) as usize).collect();
    let m = shape[rank - 2];
    let n = shape[rank - 1];
    let k = m.min(n);
    let batch_shape: Vec<usize> = shape[..rank - 2].to_vec();
    let batch_rank = rank - 2;
    let batch_big: Vec<BigInt> = batch_shape.iter().map(|&d| BigInt::from(d)).collect();
    let prefix = match dtype {
        DType::Float32 => 's',
        DType::Float64 => 'd',
        DType::Complex64 => 'c',
        _ => 'z',
    };
    let target = format!("lapack_{prefix}getrf_ffi");
    let info_ty = aval_to_ir_type(&AbstractValueRef::new(ShapedArray::new(
        batch_big.clone(),
        DType::Int32,
        false,
    )))?;
    let info_pred_ty = aval_to_ir_type(&AbstractValueRef::new(ShapedArray::new(
        batch_big.clone(),
        DType::Bool,
        false,
    )))?;
    let out_names: Vec<String> = (0..3).map(|_| fresh_ssa(next_ssa)).collect();
    let mut lines: Vec<String> = Vec::new();

    let call = fresh_ssa(next_ssa);
    lines.push(format!(
        "    {call}:3 = stablehlo.custom_call @{target}({arg}) {{backend_config = \"\", mhlo.backend_config = {{}}, mhlo.frontend_attributes = {{num_batch_dims = \"{batch_rank}\"}}, operand_layouts = [{}], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 0, operand_tuple_indices = []>], result_layouts = [{}, {}, {}]}} : ({aty}) -> ({out_ty0}, {out_ty1}, {info_ty})",
        layout_attr_text(&column_major_matrix_layout(rank)),
        layout_attr_text(&column_major_matrix_layout(rank)),
        layout_attr_text(&row_major_layout(rank - 1)),
        layout_attr_text(&row_major_layout(batch_rank)),
    ));
    let lu_ref = format!("{call}#0");
    let piv_raw = format!("{call}#1");
    let info_ref = format!("{call}#2");

    // 1-based LAPACK pivots -> 0-based JAX pivots.
    let one = fresh_ssa(next_ssa);
    lines.push(format!(
        "    {one} = stablehlo.constant dense<1> : tensor<i32>"
    ));
    let one_b = fresh_ssa(next_ssa);
    lines.push(format!(
        "    {one_b} = stablehlo.broadcast_in_dim {one}, dims = [] : (tensor<i32>) -> {out_ty1}"
    ));
    lines.push(format!(
        "    {} = stablehlo.subtract {piv_raw}, {one_b} : {out_ty1}",
        out_names[1]
    ));

    // ok = info >= 0 (LAPACK getrf info < 0 means illegal argument).
    let zero = fresh_ssa(next_ssa);
    lines.push(format!(
        "    {zero} = stablehlo.constant dense<0> : tensor<i32>"
    ));
    let zero_info = if info_ty == "tensor<i32>" {
        zero.clone()
    } else {
        let b = fresh_ssa(next_ssa);
        lines.push(format!(
            "    {b} = stablehlo.broadcast_in_dim {zero}, dims = [] : (tensor<i32>) -> {info_ty}"
        ));
        b
    };
    let ok = fresh_ssa(next_ssa);
    lines.push(format!(
        "    {ok} = stablehlo.compare GE, {info_ref}, {zero_info}, SIGNED : ({info_ty}, {info_ty}) -> {info_pred_ty}"
    ));

    // Broadcast ok to `batch_shape + [1, 1]`, then to the matrix output shape.
    let mut select_pred_shape: Vec<BigInt> = batch_big.clone();
    select_pred_shape.push(BigInt::from(1));
    select_pred_shape.push(BigInt::from(1));
    let select_pred_ty = aval_to_ir_type(&AbstractValueRef::new(ShapedArray::new(
        select_pred_shape,
        DType::Bool,
        false,
    )))?;
    let batch_dims_attr = (0..batch_rank)
        .map(|d| d.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    let ok_select = fresh_ssa(next_ssa);
    lines.push(format!(
        "    {ok_select} = stablehlo.broadcast_in_dim {ok}, dims = [{batch_dims_attr}] : ({info_pred_ty}) -> {select_pred_ty}"
    ));
    let nan_literal = match dtype {
        DType::Float32 => "0x7FC00000".to_owned(),
        DType::Float64 => "0x7FF8000000000000".to_owned(),
        DType::Complex64 => "(0x7FC00000,0x7FC00000)".to_owned(),
        _ => "(0x7FF8000000000000,0x7FF8000000000000)".to_owned(),
    };
    let scalar_ty = aval_to_ir_type(&AbstractValueRef::new(ShapedArray::new(
        Vec::new(),
        dtype,
        false,
    )))?;
    let nan = fresh_ssa(next_ssa);
    lines.push(format!(
        "    {nan} = stablehlo.constant dense<{nan_literal}> : {scalar_ty}"
    ));
    let nan_b = fresh_ssa(next_ssa);
    lines.push(format!(
        "    {nan_b} = stablehlo.broadcast_in_dim {nan}, dims = [] : ({scalar_ty}) -> {out_ty0}"
    ));
    let out_pred_ty = aval_to_ir_type(&AbstractValueRef::new(ShapedArray::new(
        shape.iter().map(|&d| BigInt::from(d)).collect(),
        DType::Bool,
        false,
    )))?;
    let out_dims_attr = (0..rank)
        .map(|d| d.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    let ok_out = if out_pred_ty == select_pred_ty {
        ok_select
    } else {
        let b = fresh_ssa(next_ssa);
        lines.push(format!(
            "    {b} = stablehlo.broadcast_in_dim {ok_select}, dims = [{out_dims_attr}] : ({select_pred_ty}) -> {out_pred_ty}"
        ));
        b
    };
    lines.push(format!(
        "    {} = stablehlo.select {ok_out}, {lu_ref}, {nan_b} : {out_pred_ty}, {out_ty0}",
        out_names[0]
    ));

    // permutation = lu_pivots_to_permutation(pivots, m): identity iota, then swap
    // `perm[..., i] <-> perm[..., pivots[..., i]]` for each static step i.
    let perm_shape: Vec<BigInt> = batch_big
        .iter()
        .cloned()
        .chain(std::iter::once(BigInt::from(m)))
        .collect();
    let mask_ty = aval_to_ir_type(&AbstractValueRef::new(ShapedArray::new(
        perm_shape.clone(),
        DType::Bool,
        false,
    )))?;
    let iota = if k == 0 {
        out_names[2].clone()
    } else {
        fresh_ssa(next_ssa)
    };
    lines.push(format!(
        "    {iota} = stablehlo.iota dim = {batch_rank} : {out_ty2}"
    ));
    if k > 0 {
        let zero_perm = fresh_ssa(next_ssa);
        lines.push(format!(
            "    {zero_perm} = stablehlo.broadcast_in_dim {zero}, dims = [] : (tensor<i32>) -> {out_ty2}"
        ));
        let mut batch_one_shape: Vec<BigInt> = batch_big.clone();
        batch_one_shape.push(BigInt::from(1usize));
        let slice_ty = aval_to_ir_type(&AbstractValueRef::new(ShapedArray::new(
            batch_one_shape,
            DType::Int32,
            false,
        )))?;
        let batch_i32_ty = aval_to_ir_type(&AbstractValueRef::new(ShapedArray::new(
            batch_big.clone(),
            DType::Int32,
            false,
        )))?;
        let mut cur_perm = iota.clone();
        for step in 0..k {
            let spec = |last: &str| {
                let mut parts: Vec<String> =
                    (0..batch_rank).map(|dim| format!("0:{}:1", batch_shape[dim])).collect();
                parts.push(last.to_owned());
                parts.join(", ")
            };
            let j = fresh_ssa(next_ssa);
            lines.push(format!(
                "    {j} = stablehlo.slice {} [{}] : ({out_ty1}) -> {slice_ty}",
                out_names[1],
                spec(&format!("{step}:{}:1", step + 1))
            ));
            let j_b = fresh_ssa(next_ssa);
            let dim_list = (0..=batch_rank)
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(", ");
            lines.push(format!(
                "    {j_b} = stablehlo.broadcast_in_dim {j}, dims = [{dim_list}] : ({slice_ty}) -> {out_ty2}"
            ));
            let mask_j = fresh_ssa(next_ssa);
            lines.push(format!(
                "    {mask_j} = stablehlo.compare EQ, {iota}, {j_b}, SIGNED : ({out_ty2}, {out_ty2}) -> {mask_ty}"
            ));
            let selected = fresh_ssa(next_ssa);
            lines.push(format!(
                "    {selected} = stablehlo.select {mask_j}, {cur_perm}, {zero_perm} : {mask_ty}, {out_ty2}"
            ));
            let reduced = fresh_ssa(next_ssa);
            lines.push(format!(
                "    {reduced} = \"stablehlo.reduce\"({selected}, {zero}) ({{\n    ^bb0(%lhs: tensor<i32>, %rhs: tensor<i32>):\n      %reduced = stablehlo.add %lhs, %rhs : tensor<i32>\n      stablehlo.return %reduced : tensor<i32>\n    }}) {{dimensions = array<i64: {batch_rank}>}} : ({out_ty2}, tensor<i32>) -> {batch_i32_ty}"
            ));
            let y_b = fresh_ssa(next_ssa);
            let batch_dims = (0..batch_rank)
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(", ");
            lines.push(format!(
                "    {y_b} = stablehlo.broadcast_in_dim {reduced}, dims = [{batch_dims}] : ({batch_i32_ty}) -> {out_ty2}"
            ));
            let x = fresh_ssa(next_ssa);
            lines.push(format!(
                "    {x} = stablehlo.slice {cur_perm} [{}] : ({out_ty2}) -> {slice_ty}",
                spec(&format!("{step}:{}:1", step + 1))
            ));
            let x_b = fresh_ssa(next_ssa);
            lines.push(format!(
                "    {x_b} = stablehlo.broadcast_in_dim {x}, dims = [{dim_list}] : ({slice_ty}) -> {out_ty2}"
            ));
            let ci = fresh_ssa(next_ssa);
            lines.push(format!(
                "    {ci} = stablehlo.constant dense<{step}> : tensor<i32>"
            ));
            let ci_b = fresh_ssa(next_ssa);
            lines.push(format!(
                "    {ci_b} = stablehlo.broadcast_in_dim {ci}, dims = [] : (tensor<i32>) -> {out_ty2}"
            ));
            // `cur_perm == i` mask. Use the iota grid saved as the initial permutation value.
            let mask_i = fresh_ssa(next_ssa);
            lines.push(format!(
                "    {mask_i} = stablehlo.compare EQ, {iota}, {ci_b}, SIGNED : ({out_ty2}, {out_ty2}) -> {mask_ty}"
            ));
            let tmp = fresh_ssa(next_ssa);
            lines.push(format!(
                "    {tmp} = stablehlo.select {mask_j}, {x_b}, {cur_perm} : {mask_ty}, {out_ty2}"
            ));
            let next = if step + 1 == k {
                out_names[2].clone()
            } else {
                fresh_ssa(next_ssa)
            };
            lines.push(format!(
                "    {next} = stablehlo.select {mask_i}, {y_b}, {tmp} : {mask_ty}, {out_ty2}"
            ));
            cur_perm = next;
        }
    }
    body.extend(lines);
    for (var, name) in outvars.iter().cloned().zip(out_names) {
        env.push((var, name));
    }
    Ok(())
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
        return lower_lu_eqn(&invars, &outvars, env, body, next_ssa, platform);
    }
    if name == "geqrf" {
        return lower_geqrf_eqn(&invars, &outvars, env, body, next_ssa, platform);
    }
    if name == "geqp3" {
        return lower_geqp3_eqn(&invars, &outvars, env, body, next_ssa, platform);
    }
    if name == "eigh" {
        return lower_eigh_eqn(eqn, &invars, &outvars, env, body, next_ssa, platform);
    }
    if name == "svd" {
        return lower_svd_eqn(eqn, &invars, &outvars, env, body, next_ssa, platform);
    }
    if name == "schur" {
        return lower_schur_eqn(eqn, &invars, &outvars, env, body, next_ssa, platform);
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

    if matches!(name.as_str(), "cond" | "while") {
        let out_types: Vec<String> = outvars
            .iter()
            .map(|var| aval_to_ir_type(&var.aval()))
            .collect::<Result<_, _>>()?;
        let out_names: Vec<String> = outvars
            .iter()
            .map(|_| {
                let name = format!("%v{}", *next_ssa);
                *next_ssa += 1;
                name
            })
            .collect();
        let operands: Vec<(String, String)> = invars
            .iter()
            .map(|atom| resolve_atom(atom, env, body, next_ssa))
            .collect::<Result<_, _>>()?;
        let line = if name == "cond" {
            let branches = crate::_src::lax::lax::read_branches(&eqn.params())
                .map_err(CoreIrError::Source)?;
            if branches.len() != 2 {
                return Err(not_implemented(format!(
                    "mlir lowering: cond with {} branches is not lowered (only two-branch cond)",
                    branches.len()
                )));
            }
            let (which, which_ty) = operands
                .first()
                .cloned()
                .ok_or_else(|| value_error("cond requires a branch index"))?;
            let branch_operands = &operands[1..];
            // The comparison keeps the branch-index shape: `tensor<...xi1>`.
            let (which_shape, _) = parse_tensor_type(&which_ty)?;
            let pred_ty = if which_shape.is_empty() {
                "tensor<i1>".to_owned()
            } else {
                format!(
                    "tensor<{}xi1>",
                    which_shape
                        .iter()
                        .map(|d| d.to_string())
                        .collect::<Vec<_>>()
                        .join("x")
                )
            };
            let zero = format!("%v{}", *next_ssa);
            *next_ssa += 1;
            let predicate = format!("%v{}", *next_ssa);
            *next_ssa += 1;
            let mut taken_lines = Vec::new();
            let taken = lower_region(
                &branches[0],
                branch_operands,
                env,
                &mut taken_lines,
                next_ssa,
                platform,
            )?;
            let mut other_lines = Vec::new();
            let other = lower_region(
                &branches[1],
                branch_operands,
                env,
                &mut other_lines,
                next_ssa,
                platform,
            )?;
            // `"stablehlo.return"` takes a function type, so the operand list is parenthesized.
            let taken_sig = format!(
                "({})",
                taken
                    .iter()
                    .map(|(_, ty)| ty.clone())
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            let other_sig = format!(
                "({})",
                other
                    .iter()
                    .map(|(_, ty)| ty.clone())
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            format!(
                "    {zero} = stablehlo.constant dense<0> : {which_ty}\n    {predicate} = stablehlo.compare EQ, {which}, {zero} : ({which_ty}, {which_ty}) -> {pred_ty}\n    {} = \"stablehlo.if\"({predicate}) ({{\n      ^bb0:\n{}\n      \"stablehlo.return\"({}) : {taken_sig} -> ()\n    }}, {{\n      ^bb0:\n{}\n      \"stablehlo.return\"({}) : {other_sig} -> ()\n    }}) : ({pred_ty}) -> {out_sig}",
                out_names.join(", "),
                indent_lines(&taken_lines),
                taken.iter().map(|(name, _)| name.as_str()).collect::<Vec<_>>().join(", "),
                indent_lines(&other_lines),
                other.iter().map(|(name, _)| name.as_str()).collect::<Vec<_>>().join(", "),
                out_sig = tuple_signature(&out_types),
            )
        } else {
            let cond_jaxpr = crate::_src::lax::lax::read_jaxpr_param(&eqn.params(), "cond_jaxpr")
                .map_err(CoreIrError::Source)?;
            let body_jaxpr = crate::_src::lax::lax::read_jaxpr_param(&eqn.params(), "body_jaxpr")
                .map_err(CoreIrError::Source)?;
            let cond_nconsts = extract_int(eqn, "cond_nconsts")? as usize;
            let body_nconsts = extract_int(eqn, "body_nconsts")? as usize;
            let carry_start = cond_nconsts + body_nconsts;
            if operands.len() < carry_start {
                return Err(value_error(
                    "while operand count is smaller than its const counts",
                ));
            }
            // Region block arguments mirror the incoming state (consts + carry).
            let state_args: Vec<(String, String)> = operands
                .iter()
                .enumerate()
                .map(|(index, (_, ty))| (format!("%w{index}"), ty.clone()))
                .collect();
            let cond_args: Vec<(String, String)> = state_args[..cond_nconsts]
                .iter()
                .cloned()
                .chain(state_args[carry_start..].iter().cloned())
                .collect();
            let body_args: Vec<(String, String)> = state_args[cond_nconsts..].to_vec();
            let mut cond_lines = Vec::new();
            let cond_result = lower_region(
                &cond_jaxpr,
                &cond_args,
                env,
                &mut cond_lines,
                next_ssa,
                platform,
            )?;
            let mut body_lines = Vec::new();
            let body_result = lower_region(
                &body_jaxpr,
                &body_args,
                env,
                &mut body_lines,
                next_ssa,
                platform,
            )?;
            let predicate = cond_result
                .first()
                .cloned()
                .ok_or_else(|| value_error("while cond jaxpr must return a predicate"))?;
            if outvars.len() != body_result.len() {
                return Err(value_error(format!(
                    "while body returns {} values but the primitive has {} outputs",
                    body_result.len(),
                    outvars.len()
                )));
            }
            // The state out of the body is `[cond consts, body consts, new carry]`.
            let mut next_state: Vec<String> = operands[..carry_start]
                .iter()
                .map(|(name, _)| name.clone())
                .collect();
            next_state.extend(body_result.iter().map(|(name, _)| name.clone()));
            let state_types: Vec<String> = operands
                .iter()
                .map(|(_, ty)| ty.clone())
                .collect::<Vec<_>>();
            format!(
                "    {} = \"stablehlo.while\"({}) ({{\n      ^bb0({}):\n{}\n      \"stablehlo.return\"({}) : ({}) -> ()\n    }}, {{\n      ^bb1({}):\n{}\n      \"stablehlo.return\"({}) : ({}) -> ()\n    }}) : ({}) -> ({})",
                out_names.join(", "),
                operands.iter().map(|(name, _)| name.as_str()).collect::<Vec<_>>().join(", "),
                block_signature(&cond_args),
                indent_lines(&cond_lines),
                predicate.0,
                predicate.1,
                block_signature(&body_args),
                indent_lines(&body_lines),
                next_state.join(", "),
                state_types.join(", "),
                state_types.join(", "),
                state_types.join(", "),
            )
        };
        if name == "while" {
            // `stablehlo.while` yields the whole state; the jaxpr only consumes the carry.
            let carry_count = outvars.len();
            for (var, produced) in outvars
                .into_iter()
                .zip(out_names[out_names.len() - carry_count..].iter().cloned())
            {
                env.push((var, produced));
            }
        } else {
            for (var, produced) in outvars.into_iter().zip(out_names) {
                env.push((var, produced));
            }
        }
        body.push(line);
        return Ok(());
    }

    if outvars.len() != 1 {
        return Err(not_implemented(format!(
            "mlir lowering: primitive '{name}' with {} outputs is not yet supported",
            outvars.len()
        )));
    }

    let out_name = format!("%v{}", *next_ssa);
    *next_ssa += 1;
    let out_ty = aval_to_ir_type(&outvars[0].aval())?;

    let line = match name.as_str() {
        "add"
        | "sub"
        | "subtract"
        | "mul"
        | "maximum"
        | "minimum"
        | "pow"
        | "and"
        | "or"
        | "xor"
        | "max"
        | "min"
        | "atan2"
        | "rem"
        | "nextafter"
        | "shift_left"
        | "shift_right_arithmetic"
        | "shift_right_logical" => {
            if invars.len() != 2 {
                return Err(value_error(format!("{name} expects 2 operands")));
            }
            let (lhs, lty) = resolve_atom(&invars[0], env, body, next_ssa)?;
            let (rhs, rty) = resolve_atom(&invars[1], env, body, next_ssa)?;
            let (lhs, rhs, lty) = multi_broadcast_in_dim(lhs, lty, rhs, rty, body, next_ssa)?;
            let op = match name.as_str() {
                "mul" => "multiply",
                "sub" | "subtract" => "subtract",
                "div" => "divide",
                "rem" => "remainder",
                "max" => "maximum",
                "min" => "minimum",
                "shift_right_arithmetic" => "shift_right_arithmetic",
                "shift_right_logical" => "shift_right_logical",
                "pow" => "power",
                other => other,
            };
            if name == "nextafter" {
                emit_binary_dialect("chlo", "next_after", &out_name, &lhs, &rhs, &lty)
            } else {
                emit_binary_same_type(op, &out_name, &lhs, &rhs, &lty)
            }
        }
        "div" => {
            if invars.len() != 2 {
                return Err(value_error("div expects 2 operands"));
            }
            let (lhs, lty) = resolve_atom(&invars[0], env, body, next_ssa)?;
            let (rhs, rty) = resolve_atom(&invars[1], env, body, next_ssa)?;
            let (lhs, rhs, lty) = multi_broadcast_in_dim(lhs, lty, rhs, rty, body, next_ssa)?;
            emit_binary_same_type("divide", &out_name, &lhs, &rhs, &lty)
        }
        "is_finite" | "real" | "imag" | "bitcast_convert_type" => {
            if invars.len() != 1 {
                return Err(value_error(format!("{name} expects 1 operand")));
            }
            let (arg, aty) = resolve_atom(&invars[0], env, body, next_ssa)?;
            let op = match name.as_str() {
                "bitcast_convert_type" => "bitcast_convert",
                other => other,
            };
            format!("    {out_name} = stablehlo.{op} {arg} : ({aty}) -> {out_ty}")
        }
        "complex" => {
            if invars.len() != 2 {
                return Err(value_error("complex expects 2 operands"));
            }
            let (lhs, lty) = resolve_atom(&invars[0], env, body, next_ssa)?;
            let (rhs, rty) = resolve_atom(&invars[1], env, body, next_ssa)?;
            format!("    {out_name} = stablehlo.complex {lhs}, {rhs} : ({lty}, {rty}) -> {out_ty}")
        }
        "conj" => {
            if invars.len() != 1 {
                return Err(value_error("conj expects 1 operand"));
            }
            let (arg, aty) = resolve_atom(&invars[0], env, body, next_ssa)?;
            let component_ty = complex_component_type(&aty);
            let real_name = format!("%v{}", *next_ssa);
            *next_ssa += 1;
            let imag_name = format!("%v{}", *next_ssa);
            *next_ssa += 1;
            let neg_name = format!("%v{}", *next_ssa);
            *next_ssa += 1;
            format!(
                "    {real_name} = stablehlo.real {arg} : ({aty}) -> {component_ty}\n    {imag_name} = stablehlo.imag {arg} : ({aty}) -> {component_ty}\n    {neg_name} = stablehlo.negate {imag_name} : {component_ty}\n    {out_name} = stablehlo.complex {real_name}, {neg_name} : ({component_ty}, {component_ty}) -> {out_ty}"
            )
        }
        "relu" => {
            if invars.len() != 1 {
                return Err(value_error("relu expects 1 operand"));
            }
            let (arg, aty) = resolve_atom(&invars[0], env, body, next_ssa)?;
            let (shape, elem_ty) = parse_tensor_type(&aty)?;
            let floating = matches!(elem_ty, "f16" | "bf16" | "f32" | "f64");
            let zero_lit = if floating { "0.0" } else { "0" };
            let scalar_ty = format!("tensor<{elem_ty}>");
            let zero_name = format!("%v{}", *next_ssa);
            *next_ssa += 1;
            body.push(format!(
                "    {zero_name} = stablehlo.constant dense<{zero_lit}> : {scalar_ty}"
            ));
            let (zero_bcast, _) =
                emit_broadcast_if_needed(zero_name, &scalar_ty, &shape, body, next_ssa)?;
            format!("    {out_name} = stablehlo.maximum {arg}, {zero_bcast} : {aty}")
        }
        "reciprocal" => {
            if invars.len() != 1 {
                return Err(value_error("reciprocal expects 1 operand"));
            }
            let (arg, aty) = resolve_atom(&invars[0], env, body, next_ssa)?;
            let (shape, elem_ty) = parse_tensor_type(&aty)?;
            let scalar_ty = format!("tensor<{elem_ty}>");
            let one_name = format!("%v{}", *next_ssa);
            *next_ssa += 1;
            body.push(format!(
                "    {one_name} = stablehlo.constant dense<1.0> : {scalar_ty}"
            ));
            let (one_bcast, _) =
                emit_broadcast_if_needed(one_name, &scalar_ty, &shape, body, next_ssa)?;
            format!("    {out_name} = stablehlo.divide {one_bcast}, {arg} : {aty}")
        }
        "neg"
        | "abs"
        | "exp"
        | "log"
        | "sqrt"
        | "sin"
        | "cos"
        | "tanh"
        | "rsqrt"
        | "ceil"
        | "floor"
        | "sign"
        | "not"
        | "cbrt"
        | "cosh"
        | "expm1"
        | "log1p"
        | "population_count"
        | "erf"
        | "erfc"
        | "erf_inv"
        | "acos"
        | "acosh"
        | "asin"
        | "asinh"
        | "atan"
        | "atanh" => {
            if invars.len() != 1 {
                return Err(value_error(format!("{name} expects 1 operand")));
            }
            let (arg, aty) = resolve_atom(&invars[0], env, body, next_ssa)?;
            let complex_abs_line = if name == "abs" {
                let (shape, elem) = parse_tensor_type(&aty)?;
                if elem.starts_with("complex") {
                    let real_elem = if elem == "complex<f32>" { "f32" } else { "f64" };
                    let dims_str = shape
                        .iter()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>()
                        .join("x");
                    let real_ty = if dims_str.is_empty() {
                        format!("tensor<{real_elem}>")
                    } else {
                        format!("tensor<{dims_str}x{real_elem}>")
                    };
                    let re = fresh_ssa(next_ssa);
                    let im = fresh_ssa(next_ssa);
                    let re_sq = fresh_ssa(next_ssa);
                    let im_sq = fresh_ssa(next_ssa);
                    let sum = fresh_ssa(next_ssa);
                    Some(format!(
                        "    {re} = stablehlo.real {arg} : ({aty}) -> {real_ty}\n    {im} = stablehlo.imag {arg} : ({aty}) -> {real_ty}\n    {re_sq} = stablehlo.multiply {re}, {re} : {real_ty}\n    {im_sq} = stablehlo.multiply {im}, {im} : {real_ty}\n    {sum} = stablehlo.add {re_sq}, {im_sq} : {real_ty}\n    {out_name} = stablehlo.sqrt {sum} : {real_ty}"
                    ))
                } else {
                    None
                }
            } else {
                None
            };
            if let Some(line) = complex_abs_line {
                line
            } else {
                let op = match name.as_str() {
                    "neg" => "negate",
                    "exp" => "exponential",
                    "sin" => "sine",
                    "cos" => "cosine",
                    "expm1" => "exponential_minus_one",
                    "log1p" => "log_plus_one",
                    "population_count" => "popcnt",
                    "erf" | "erfc" | "erf_inv" | "acos" | "acosh" | "asin" | "asinh"
                    | "atan" | "atanh" | "cosh" | "sinh" => name.as_str(),
                    other => other,
                };
                if matches!(
                    name.as_str(),
                    "erf" | "erfc" | "erf_inv" | "acos" | "acosh" | "asin" | "asinh" | "atan"
                        | "atanh" | "cosh" | "sinh"
                ) {
                    emit_unary_dialect("chlo", op, &out_name, &arg, &aty)
                } else {
                    emit_unary_same_type(op, &out_name, &arg, &aty)
                }
            }
        }
        "integer_pow" => {
            if invars.len() != 1 {
                return Err(value_error("integer_pow expects 1 operand"));
            }
            let (arg, aty) = resolve_atom(&invars[0], env, body, next_ssa)?;
            let (_, elem) = parse_tensor_type(&aty)?;
            let floating = matches!(elem, "f16" | "bf16" | "f32" | "f64");
            let power = extract_int(eqn, "y")?;
            if power == 0 {
                let one = if floating { "1.0" } else { "1" };
                format!("    {out_name} = stablehlo.constant dense<{one}> : {aty}")
            } else if power == 1 {
                format!("    {out_name} = stablehlo.copy {arg} : {aty}")
            } else if power < 0 {
                if !floating {
                    return Err(not_implemented(
                        "mlir lowering: integer_pow with negative exponent requires a floating operand",
                    ));
                }
                let abs_pow = power.unsigned_abs();
                let mut current = arg.clone();
                let mut lines = Vec::new();
                for _ in 1..abs_pow {
                    let next = format!("%v{}", *next_ssa);
                    *next_ssa += 1;
                    lines.push(format!(
                        "    {next} = stablehlo.multiply {current}, {arg} : {aty}"
                    ));
                    current = next;
                }
                let one_name = format!("%v{}", *next_ssa);
                *next_ssa += 1;
                lines.push(format!(
                    "    {one_name} = stablehlo.constant dense<1.0> : {aty}"
                ));
                lines.push(format!(
                    "    {out_name} = stablehlo.divide {one_name}, {current} : {aty}"
                ));
                lines.join("\n")
            } else {
                let mut current = arg.clone();
                let mut lines = Vec::new();
                for index in 1..power {
                    let next = if index == power - 1 {
                        out_name.clone()
                    } else {
                        let name = format!("%v{}", *next_ssa);
                        *next_ssa += 1;
                        name
                    };
                    lines.push(format!(
                        "    {next} = stablehlo.multiply {current}, {arg} : {aty}"
                    ));
                    current = next;
                }
                lines.join("\n")
            }
        }
        "sinh" => {
            if invars.len() != 1 {
                return Err(value_error("sinh expects 1 operand"));
            }
            let (arg, aty) = resolve_atom(&invars[0], env, body, next_ssa)?;
            emit_unary_dialect("chlo", "sinh", &out_name, &arg, &aty)
        }
        "tan" => {
            if invars.len() != 1 {
                return Err(value_error("tan expects 1 operand"));
            }
            let (arg, aty) = resolve_atom(&invars[0], env, body, next_ssa)?;
            emit_unary_same_type("tan", &out_name, &arg, &aty)
        }
        "clz" => {
            if invars.len() != 1 {
                return Err(value_error("clz expects 1 operand"));
            }
            let (arg, aty) = resolve_atom(&invars[0], env, body, next_ssa)?;
            emit_unary_same_type("count_leading_zeros", &out_name, &arg, &aty)
        }
        "round" => {
            if invars.len() != 1 {
                return Err(value_error("round expects 1 operand"));
            }
            let (arg, aty) = resolve_atom(&invars[0], env, body, next_ssa)?;
            emit_unary_same_type("round_nearest_afz", &out_name, &arg, &aty)
        }
        "reduce_precision" => {
            if invars.len() != 1 {
                return Err(value_error("reduce_precision expects 1 operand"));
            }
            let (arg, aty) = resolve_atom(&invars[0], env, body, next_ssa)?;
            let exponent_bits = extract_int(eqn, "exponent_bits")?;
            let mantissa_bits = extract_int(eqn, "mantissa_bits")?;
            format!(
                "    {out_name} = stablehlo.reduce_precision {arg} {{exponent_bits = {exponent_bits} : i32, mantissa_bits = {mantissa_bits} : i32}} : {aty}"
            )
        }
        "eq" | "ne" | "lt" | "le" | "gt" | "ge" => {
            if invars.len() != 2 {
                return Err(value_error(format!("{name} expects 2 operands")));
            }
            let (lhs, lty) = resolve_atom(&invars[0], env, body, next_ssa)?;
            let (rhs, rty) = resolve_atom(&invars[1], env, body, next_ssa)?;
            let (lhs, rhs, lty) = multi_broadcast_in_dim(lhs, lty, rhs, rty, body, next_ssa)?;
            let dir = match name.as_str() {
                "eq" => "EQ",
                "ne" => "NE",
                "lt" => "LT",
                "le" => "LE",
                "gt" => "GT",
                "ge" => "GE",
                _ => unreachable!(),
            };
            format!("    {out_name} = stablehlo.compare {dir}, {lhs}, {rhs} : ({lty}, {lty}) -> {out_ty}")
        }
        "select_n" => {
            if invars.len() < 2 {
                return Err(value_error("select_n expects a predicate and at least one case"));
            }
            let (which, pty) = resolve_atom(&invars[0], env, body, next_ssa)?;
            let cases: Vec<(String, String)> = invars[1..]
                .iter()
                .map(|atom| resolve_atom(atom, env, body, next_ssa))
                .collect::<Result<_, _>>()?;
            if cases.len() == 1 {
                format!("    {out_name} = stablehlo.copy {} : {}", cases[0].0, cases[0].1)
            } else {
                let (wshape, welem) = parse_tensor_type(&pty)?;
                if welem == "i1" {
                    if cases.len() > 2 {
                        return Err(value_error(
                            "select with boolean `which` cannot have > 2 cases.",
                        ));
                    }
                    let (on_false, fty) = cases[0].clone();
                    let (on_true, tty) = cases[1].clone();
                    let (fshape, _) = parse_tensor_type(&fty)?;
                    let (tshape, _) = parse_tensor_type(&tty)?;
                    let mut target = broadcast_shape(&fshape, &tshape)?;
                    if !wshape.is_empty() {
                        target = broadcast_shape(&target, &wshape)?;
                    }
                    let (on_false, _) =
                        emit_broadcast_if_needed(on_false, &fty, &target, body, next_ssa)?;
                    let (on_true, tty) =
                        emit_broadcast_if_needed(on_true, &tty, &target, body, next_ssa)?;
                    let (which, pty) =
                        emit_broadcast_if_needed(which, &pty, &target, body, next_ssa)?;
                    if pty == tty {
                        format!("    {out_name} = stablehlo.select {which}, {on_true}, {on_false} : {tty}")
                    } else {
                        format!(
                            "    {out_name} = stablehlo.select {which}, {on_true}, {on_false} : {pty}, {tty}"
                        )
                    }
                } else {
                    let cmp_type = if welem.starts_with("ui") {
                        "UNSIGNED"
                    } else {
                        "SIGNED"
                    };
                    emit_select_tree(
                        &which,
                        &pty,
                        &wshape,
                        welem,
                        cmp_type,
                        0,
                        &cases,
                        body,
                        next_ssa,
                        Some(&out_name),
                    );
                    env.push((outvars[0].clone(), out_name));
                    return Ok(());
                }
            }
        }
        "clamp" => {
            if invars.len() != 3 {
                return Err(value_error("clamp expects 3 operands (min, x, max)"));
            }
            let (min_v, mty) = resolve_atom(&invars[0], env, body, next_ssa)?;
            let (x_v, xty) = resolve_atom(&invars[1], env, body, next_ssa)?;
            let (max_v, hty) = resolve_atom(&invars[2], env, body, next_ssa)?;
            let (xshape, _) = parse_tensor_type(&xty)?;
            let (min_v, _) = emit_broadcast_if_needed(min_v, &mty, &xshape, body, next_ssa)?;
            let (max_v, _) = emit_broadcast_if_needed(max_v, &hty, &xshape, body, next_ssa)?;
            format!("    {out_name} = stablehlo.clamp {min_v}, {x_v}, {max_v} : {xty}")
        }
        "convert_element_type" => {
            if invars.len() != 1 {
                return Err(value_error("convert_element_type expects 1 operand"));
            }
            let (arg, aty) = resolve_atom(&invars[0], env, body, next_ssa)?;
            format!("    {out_name} = stablehlo.convert {arg} : ({aty}) -> {out_ty}")
        }
        "reshape" => {
            if invars.len() != 1 {
                return Err(value_error("reshape expects 1 operand"));
            }
            let (arg, aty) = resolve_atom(&invars[0], env, body, next_ssa)?;
            format!("    {out_name} = stablehlo.reshape {arg} : ({aty}) -> {out_ty}")
        }
        "transpose" => {
            if invars.len() != 1 {
                return Err(value_error("transpose expects 1 operand"));
            }
            let (arg, aty) = resolve_atom(&invars[0], env, body, next_ssa)?;
            let perm = extract_int_list(eqn, "permutation")?;
            let perm_str = perm
                .iter()
                .map(|p| p.to_string())
                .collect::<Vec<_>>()
                .join(", ");
            format!(
                "    {out_name} = stablehlo.transpose {arg}, dims = [{perm_str}] : ({aty}) -> {out_ty}"
            )
        }
        "broadcast_in_dim" => {
            if invars.len() != 1 {
                return Err(value_error("broadcast_in_dim expects 1 operand"));
            }
            let (arg, aty) = resolve_atom(&invars[0], env, body, next_ssa)?;
            let dims = extract_int_list(eqn, "broadcast_dimensions")?;
            let dims_str = dims
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(", ");
            format!(
                "    {out_name} = stablehlo.broadcast_in_dim {arg}, dims = [{dims_str}] : ({aty}) -> {out_ty}"
            )
        }
        "concatenate" => {
            if invars.is_empty() {
                return Err(value_error("concatenate requires a non-empty sequence of arrays"));
            }
            let operands: Vec<(String, String)> = invars
                .iter()
                .map(|atom| resolve_atom(atom, env, body, next_ssa))
                .collect::<Result<_, _>>()?;
            let dimension = extract_int(eqn, "dimension")?;
            format!(
                "    {out_name} = \"stablehlo.concatenate\"({}) {{dimension = {dimension} : i64}} : ({}) -> {out_ty}",
                operands
                    .iter()
                    .map(|(name, _)| name.as_str())
                    .collect::<Vec<_>>()
                    .join(", "),
                operands
                    .iter()
                    .map(|(_, ty)| ty.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        }
        "pad" => {
            if invars.len() != 2 {
                return Err(value_error("pad expects operand and padding value"));
            }
            let (arg, aty) = resolve_atom(&invars[0], env, body, next_ssa)?;
            let (padding, pty) = resolve_atom(&invars[1], env, body, next_ssa)?;
            let (low, high, interior) =
                if let Some(cfg) = crate::_src::lax::lax::param_padding_config(
                    &eqn.params(),
                    "padding_config",
                )
                .map_err(CoreIrError::Source)?
                {
                    let mut low = Vec::with_capacity(cfg.len());
                    let mut high = Vec::with_capacity(cfg.len());
                    let mut interior = Vec::with_capacity(cfg.len());
                    for (l, h, i) in cfg {
                        low.push(
                            i64::try_from(&l)
                                .map_err(|_| value_error("padding_config low overflows i64"))?,
                        );
                        high.push(
                            i64::try_from(&h)
                                .map_err(|_| value_error("padding_config high overflows i64"))?,
                        );
                        interior.push(
                            i64::try_from(&i).map_err(|_| {
                                value_error("padding_config interior overflows i64")
                            })?,
                        );
                    }
                    (low, high, interior)
                } else {
                    (
                        extract_int_list(eqn, "padding_low")?,
                        extract_int_list(eqn, "padding_high")?,
                        extract_int_list(eqn, "padding_interior")?,
                    )
                };
            format!(
                "    {out_name} = \"stablehlo.pad\"({arg}, {padding}) {{edge_padding_low = {}, edge_padding_high = {}, interior_padding = {}}} : ({aty}, {pty}) -> {out_ty}",
                format_i64_array(&low),
                format_i64_array(&high),
                format_i64_array(&interior),
            )
        }
        "rev" => {
            if invars.len() != 1 {
                return Err(value_error("rev expects 1 operand"));
            }
            let (arg, aty) = resolve_atom(&invars[0], env, body, next_ssa)?;
            let dimensions = extract_int_list(eqn, "dimensions")?;
            format!(
                "    {out_name} = \"stablehlo.reverse\"({arg}) {{dimensions = {}}} : ({aty}) -> {out_ty}",
                format_i64_array(&dimensions)
            )
        }
        "reduce_sum" | "reduce_max" | "reduce_min" | "reduce_prod" | "reduce_and"
        | "reduce_or" | "reduce_xor" => {
            if invars.is_empty() {
                return Err(value_error(format!("{name} expects an operand")));
            }
            let (arg, aty) = resolve_atom(&invars[0], env, body, next_ssa)?;
            let dimensions = extract_int_list(eqn, "axes")?;
            let reducer = name.strip_prefix("reduce_").unwrap_or("sum");
            let (_, elem_ty) = parse_tensor_type(&aty)?;
            let (op, init) = reduction_op_and_init(reducer, elem_ty)?;
            let init_name = format!("%v{}", *next_ssa);
            *next_ssa += 1;
            let axes_str = format_i64_array(&dimensions);
            let scalar_ty = format!("tensor<{elem_ty}>");
            format!(
                "    {init_name} = stablehlo.constant dense<{init}> : {scalar_ty}\n    {out_name} = \"stablehlo.reduce\"({arg}, {init_name}) ({{\n    ^bb0(%lhs: {scalar_ty}, %rhs: {scalar_ty}):\n      %reduced = stablehlo.{op} %lhs, %rhs : {scalar_ty}\n      stablehlo.return %reduced : {scalar_ty}\n    }}) {{dimensions = {axes_str}}} : ({aty}, {scalar_ty}) -> {out_ty}"
            )
        }
        "custom_call" => {
            let target = extract_string(eqn, "call_target_name")?;
            let api_version = extract_int(eqn, "api_version").unwrap_or(2);
            let has_side_effect = extract_bool(eqn, "has_side_effect", false)?;
            let operands: Vec<(String, String)> = invars
                .iter()
                .map(|atom| resolve_atom(atom, env, body, next_ssa))
                .collect::<Result<_, _>>()?;
            format!(
                "    {out_name} = stablehlo.custom_call @{target}({}) {{api_version = {api_version} : i32, backend_config = \"\", has_side_effect = {has_side_effect}}} : ({}) -> {out_ty}",
                operands
                    .iter()
                    .map(|(name, _)| name.as_str())
                    .collect::<Vec<_>>()
                    .join(", "),
                operands
                    .iter()
                    .map(|(_, ty)| ty.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        }
        "dot_general" => {
            if invars.len() != 2 {
                return Err(value_error("dot_general expects 2 operands"));
            }
            let (lhs, lty) = resolve_atom(&invars[0], env, body, next_ssa)?;
            let (rhs, rty) = resolve_atom(&invars[1], env, body, next_ssa)?;
            let has_dim_nums = eqn
                .params()
                .read()
                .expect("params lock poisoned")
                .contains_key("dimension_numbers");
            if has_dim_nums {
                let ((lhs_contract, rhs_contract), (lhs_batch, rhs_batch)) =
                    crate::_src::lax::lax::param_dimension_numbers(&eqn.params())
                        .map_err(CoreIrError::Source)?;
                let fmt_dims = |dims: &[usize]| {
                    dims.iter()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>()
                        .join(", ")
                };
                let mut clauses = Vec::new();
                if !lhs_batch.is_empty() || !rhs_batch.is_empty() {
                    clauses.push(format!(
                        "batching_dims = [{}] x [{}]",
                        fmt_dims(&lhs_batch),
                        fmt_dims(&rhs_batch)
                    ));
                }
                clauses.push(format!(
                    "contracting_dims = [{}] x [{}]",
                    fmt_dims(&lhs_contract),
                    fmt_dims(&rhs_contract)
                ));
                format!(
                    "    {out_name} = stablehlo.dot_general {lhs}, {rhs}, {} : ({lty}, {rty}) -> {out_ty}",
                    clauses.join(", ")
                )
            } else {
                format!("    {out_name} = stablehlo.dot {lhs}, {rhs} : ({lty}, {rty}) -> {out_ty}")
            }
        }
        "iota" => {
            if !invars.is_empty() {
                return Err(value_error("iota expects 0 operands"));
            }
            let dim = extract_int(eqn, "dimension")?;
            format!("    {out_name} = stablehlo.iota dim = {dim} : {out_ty}")
        }
        "fft" => {
            if invars.len() != 1 {
                return Err(value_error("fft expects 1 operand"));
            }
            let (arg, aty) = resolve_atom(&invars[0], env, body, next_ssa)?;
            let fft_type = extract_string(eqn, "fft_type")?;
            let fft_length = extract_int_list(eqn, "fft_length")?;
            let lengths = fft_length
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            // StableHLO requires a complex operand for FFT/IFFT/IRFFT; only RFFT accepts a
            // real tensor. Convert first, mirroring what the host kernel does internally.
            let (dims, elem) = parse_tensor_type(&aty)?;
            let want_complex = fft_type != "RFFT" && (elem == "f32" || elem == "f64");
            if want_complex {
                let complex = if elem == "f32" { "complex<f32>" } else { "complex<f64>" };
                let dims_str = dims.iter().map(ToString::to_string).collect::<Vec<_>>().join("x");
                let complex_ty = if dims_str.is_empty() {
                    format!("tensor<{complex}>")
                } else {
                    format!("tensor<{dims_str}x{complex}>")
                };
                let converted = format!("%v{}", *next_ssa);
                *next_ssa += 1;
                format!(
                    "    {converted} = stablehlo.convert {arg} : ({aty}) -> {complex_ty}\n    {out_name} = stablehlo.fft {converted}, type = {fft_type}, length = [{lengths}] : ({complex_ty}) -> {out_ty}"
                )
            } else {
                format!(
                    "    {out_name} = stablehlo.fft {arg}, type = {fft_type}, length = [{lengths}] : ({aty}) -> {out_ty}"
                )
            }
        }
        "householder_product" => {
            if invars.len() != 2 {
                return Err(value_error("householder_product expects 2 operands"));
            }
            let (a, aty) = resolve_atom(&invars[0], env, body, next_ssa)?;
            let (tau, tau_ty) = resolve_atom(&invars[1], env, body, next_ssa)?;
            let dtype = outvars[0]
                .aval()
                .comparison()
                .map(|comparison| comparison.dtype)
                .ok_or_else(|| value_error("householder_product output must be a shaped array"))?;
            if platform != LoweringPlatform::Cpu
                || !matches!(
                    dtype,
                    DType::Float32 | DType::Float64 | DType::Complex64 | DType::Complex128
                )
            {
                return Err(not_implemented(
                    "mlir lowering: householder_product supports the CPU LAPACK custom call for float/complex dtypes only",
                ));
            }
            let (dims, _elem) = parse_tensor_type(&aty)?;
            let rank = dims.len();
            if rank < 2 {
                return Err(value_error("householder_product operand must have rank >= 2"));
            }
            let batch_rank = rank - 2;
            let target = match dtype {
                DType::Float32 => "lapack_sorgqr_ffi",
                DType::Float64 => "lapack_dorgqr_ffi",
                DType::Complex64 => "lapack_cungqr_ffi",
                _ => "lapack_zungqr_ffi",
            };
            format!(
                "    {out_name} = stablehlo.custom_call @{target}({a}, {tau}) {{backend_config = \"\", mhlo.backend_config = {{}}, mhlo.frontend_attributes = {{num_batch_dims = \"{batch_rank}\"}}, operand_layouts = [{}, {}], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>], result_layouts = [{}]}} : ({aty}, {tau_ty}) -> {out_ty}",
                layout_attr_text(&column_major_matrix_layout(rank)),
                layout_attr_text(&row_major_layout(rank - 1)),
                layout_attr_text(&column_major_matrix_layout(rank)),
            )
        }
        "cholesky" => {
            if invars.len() != 1 {
                return Err(value_error("cholesky expects 1 operand"));
            }
            let (arg, aty) = resolve_atom(&invars[0], env, body, next_ssa)?;
            let lower = extract_bool(eqn, "lower", true)?;
            let dtype = outvars[0]
                .aval()
                .comparison()
                .map(|comparison| comparison.dtype)
                .ok_or_else(|| value_error("cholesky output must be a shaped array"))?;
            if platform == LoweringPlatform::Cpu
                && matches!(
                    dtype,
                    DType::Float32 | DType::Float64 | DType::Complex64 | DType::Complex128
                )
            {
                // Python CPU lowering (`jax/_src/lax/linalg.py::_cholesky_cpu_lowering`):
                // `stablehlo.custom_call @lapack_<p>potrf_ffi` aliasing the operand, then NaN
                // where the LAPACK `info` is non-zero.
                let (dims, _) = parse_tensor_type(&aty)?;
                let rank = dims.len();
                if rank < 2 {
                    return Err(value_error("cholesky operand must have rank >= 2"));
                }
                let shape: Vec<usize> = dims.iter().map(|&d| d.max(0) as usize).collect();
                let batch_rank = rank - 2;
                let batch_shape = &shape[..batch_rank];
                let prefix = match dtype {
                    DType::Float32 => 's',
                    DType::Float64 => 'd',
                    DType::Complex64 => 'c',
                    _ => 'z',
                };
                let target = format!("lapack_{prefix}potrf_ffi");
                let uplo: u8 = if lower { b'L' } else { b'U' };
                let column_layout = column_major_matrix_layout(rank);
                let operand_layout = layout_attr_text(&column_layout);
                let result0_layout = layout_attr_text(&column_layout);
                let info_shape: Vec<BigInt> =
                    batch_shape.iter().map(|&d| BigInt::from(d)).collect();
                let info_aval = AbstractValueRef::new(ShapedArray::new(
                    info_shape,
                    DType::Int32,
                    false,
                ));
                let info_ty = aval_to_ir_type(&info_aval)?;
                let info_layout = layout_attr_text(&row_major_layout(batch_rank));
                let mut lines: Vec<String> = Vec::new();
                let call_result = format!("%v{}", *next_ssa);
                *next_ssa += 1;
                lines.push(format!(
                    "    {call_result}:2 = stablehlo.custom_call @{target}({arg}) {{backend_config = \"\", mhlo.backend_config = {{uplo = {uplo} : ui8}}, mhlo.frontend_attributes = {{num_batch_dims = \"{batch_rank}\"}}, operand_layouts = [{operand_layout}], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 0, operand_tuple_indices = []>], result_layouts = [{result0_layout}, {info_layout}]}} : ({aty}) -> ({out_ty}, {info_ty})"
                ));
                let info_ref = format!("{call_result}#1");
                let result_ref = format!("{call_result}#0");
                let zero = format!("%v{}", *next_ssa);
                *next_ssa += 1;
                lines.push(format!(
                    "    {zero} = stablehlo.constant dense<0> : tensor<i32>"
                ));
                let info_pred_ty = {
                    let mut pred_shape: Vec<BigInt> =
                        batch_shape.iter().map(|&d| BigInt::from(d)).collect();
                    let _ = &mut pred_shape;
                    aval_to_ir_type(&AbstractValueRef::new(ShapedArray::new(
                        pred_shape,
                        DType::Bool,
                        false,
                    )))?
                };
                let zero_operand = if batch_rank == 0 {
                    zero.clone()
                } else {
                    let b = format!("%v{}", *next_ssa);
                    *next_ssa += 1;
                    lines.push(format!(
                        "    {b} = stablehlo.broadcast_in_dim {zero}, dims = [] : (tensor<i32>) -> {info_ty}"
                    ));
                    b
                };
                let ok = format!("%v{}", *next_ssa);
                *next_ssa += 1;
                lines.push(format!(
                    "    {ok} = stablehlo.compare EQ, {info_ref}, {zero_operand}, SIGNED : ({info_ty}, {info_ty}) -> {info_pred_ty}"
                ));
                // Broadcast the batch predicate to `batch_shape + [1, 1]`.
                let mut select_pred_shape: Vec<BigInt> =
                    batch_shape.iter().map(|&d| BigInt::from(d)).collect();
                select_pred_shape.push(BigInt::from(1));
                select_pred_shape.push(BigInt::from(1));
                let select_pred_ty = aval_to_ir_type(&AbstractValueRef::new(ShapedArray::new(
                    select_pred_shape,
                    DType::Bool,
                    false,
                )))?;
                let batch_dims_attr = (0..batch_rank)
                    .map(|d| d.to_string())
                    .collect::<Vec<_>>()
                    .join(", ");
                let ok_select = format!("%v{}", *next_ssa);
                *next_ssa += 1;
                lines.push(format!(
                    "    {ok_select} = stablehlo.broadcast_in_dim {ok}, dims = [{batch_dims_attr}] : ({info_pred_ty}) -> {select_pred_ty}"
                ));
                let nan_literal = match dtype {
                    DType::Float32 => "0x7FC00000".to_owned(),
                    DType::Float64 => "0x7FF8000000000000".to_owned(),
                    DType::Complex64 => "(0x7FC00000,0x7FC00000)".to_owned(),
                    _ => "(0x7FF8000000000000,0x7FF8000000000000)".to_owned(),
                };
                let scalar_ty = aval_to_ir_type(&AbstractValueRef::new(ShapedArray::new(
                    Vec::new(),
                    dtype,
                    false,
                )))?;
                let nan = format!("%v{}", *next_ssa);
                *next_ssa += 1;
                lines.push(format!(
                    "    {nan} = stablehlo.constant dense<{nan_literal}> : {scalar_ty}"
                ));
                let nan_broadcast = format!("%v{}", *next_ssa);
                *next_ssa += 1;
                lines.push(format!(
                    "    {nan_broadcast} = stablehlo.broadcast_in_dim {nan}, dims = [] : ({scalar_ty}) -> {out_ty}"
                ));
                let out_pred_ty = aval_to_ir_type(&AbstractValueRef::new(ShapedArray::new(
                    shape.iter().map(|&d| BigInt::from(d)).collect(),
                    DType::Bool,
                    false,
                )))?;
                let out_dims_attr = (0..rank).map(|d| d.to_string()).collect::<Vec<_>>().join(", ");
                let ok_out = if out_pred_ty == select_pred_ty {
                    ok_select
                } else {
                    let b = format!("%v{}", *next_ssa);
                    *next_ssa += 1;
                    lines.push(format!(
                        "    {b} = stablehlo.broadcast_in_dim {ok_select}, dims = [{out_dims_attr}] : ({select_pred_ty}) -> {out_pred_ty}"
                    ));
                    b
                };
                lines.push(format!(
                    "    {out_name} = stablehlo.select {ok_out}, {result_ref}, {nan_broadcast} : {out_pred_ty}, {out_ty}"
                ));
                lines.join("\n")
            } else {
                format!("    {out_name} = stablehlo.cholesky {arg}, lower = {lower} : {out_ty}")
            }
        }
        "triangular_solve" => {
            if invars.len() != 2 {
                return Err(value_error("triangular_solve expects 2 operands"));
            }
            let (a, aty) = resolve_atom(&invars[0], env, body, next_ssa)?;
            let (b, bty) = resolve_atom(&invars[1], env, body, next_ssa)?;
            let left_side = extract_bool(eqn, "left_side", true)?;
            let lower = extract_bool(eqn, "lower", true)?;
            let unit_diagonal = extract_bool(eqn, "unit_diagonal", false)?;
            let transpose_a_bool = extract_bool(eqn, "transpose_a", false)?;
            let conjugate_a = extract_bool(eqn, "conjugate_a", false)?;
            let dtype = outvars[0]
                .aval()
                .comparison()
                .map(|comparison| comparison.dtype)
                .ok_or_else(|| value_error("triangular_solve output must be a shaped array"))?;
            if platform == LoweringPlatform::Cpu
                && matches!(
                    dtype,
                    DType::Float32 | DType::Float64 | DType::Complex64 | DType::Complex128
                )
            {
                let (a_dims, _) = parse_tensor_type(&aty)?;
                let (b_dims, _) = parse_tensor_type(&bty)?;
                let (o_dims, _) = parse_tensor_type(&out_ty)?;
                let max_rank = a_dims.len().max(b_dims.len()).max(o_dims.len());
                let batch_rank = max_rank.saturating_sub(2);
                let prefix = match dtype {
                    DType::Float32 => 's',
                    DType::Float64 => 'd',
                    DType::Complex64 => 'c',
                    _ => 'z',
                };
                let target = format!("lapack_{prefix}trsm_ffi");
                let side: u8 = if left_side { b'L' } else { b'R' };
                let uplo: u8 = if lower { b'L' } else { b'U' };
                let trans: u8 = if transpose_a_bool {
                    if conjugate_a { b'C' } else { b'T' }
                } else {
                    b'N'
                };
                let diag: u8 = if unit_diagonal { b'U' } else { b'N' };
                let layout_for = |dims: &Vec<i64>| -> String {
                    if dims.len() == max_rank {
                        layout_attr_text(&column_major_matrix_layout(dims.len()))
                    } else {
                        layout_attr_text(&row_major_layout(dims.len()))
                    }
                };
                format!(
                    "    {out_name} = stablehlo.custom_call @{target}({a}, {b}) {{backend_config = \"\", mhlo.backend_config = {{diag = {diag} : ui8, side = {side} : ui8, trans_x = {trans} : ui8, uplo = {uplo} : ui8}}, mhlo.frontend_attributes = {{num_batch_dims = \"{batch_rank}\"}}, operand_layouts = [{}, {}], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 1, operand_tuple_indices = []>], result_layouts = [{}]}} : ({aty}, {bty}) -> {out_ty}",
                    layout_for(&a_dims),
                    layout_for(&b_dims),
                    layout_for(&o_dims),
                )
            } else {
                let transpose_a = if transpose_a_bool {
                    "TRANSPOSE"
                } else {
                    "NO_TRANSPOSE"
                };
                format!(
                    "    {out_name} = stablehlo.triangular_solve {a}, {b}, left_side = {left_side}, lower = {lower}, unit_diagonal = {unit_diagonal}, transpose_a = {transpose_a} : ({aty}, {bty}) -> {out_ty}"
                )
            }
        }
        "argmax" | "argmin" => {
            if invars.len() != 1 {
                return Err(value_error(format!("{name} expects 1 operand")));
            }
            let (arg, aty) = resolve_atom(&invars[0], env, body, next_ssa)?;
            let axes = extract_int_list(eqn, "axes")?;
            let (_, elem_ty) = parse_tensor_type(&aty)?;
            let (_, idx_elem_ty) = parse_tensor_type(&out_ty)?;
            let cmp_dir = if name == "argmax" { "GT" } else { "LT" };
            let init_val = match (name.as_str(), elem_ty) {
                ("argmax", "f16") => "0xFC00",
                ("argmin", "f16") => "0x7C00",
                ("argmax", "bf16") => "0xFF80",
                ("argmin", "bf16") => "0x7F80",
                ("argmax", "f32") => "0xFF800000",
                ("argmin", "f32") => "0x7F800000",
                ("argmax", "f64") => "0xFFF0000000000000",
                ("argmin", "f64") => "0x7FF0000000000000",
                ("argmax", "i8") => "-128",
                ("argmin", "i8") => "127",
                ("argmax", "i16") => "-32768",
                ("argmin", "i16") => "32767",
                ("argmax", "i32") => "-2147483648",
                ("argmin", "i32") => "2147483647",
                ("argmax", "i64") => "-9223372036854775808",
                ("argmin", "i64") => "9223372036854775807",
                ("argmax", "ui8" | "ui16" | "ui32" | "ui64" | "i1") => "0",
                ("argmin", "ui8") => "255",
                ("argmin", "ui16") => "65535",
                ("argmin", "ui32") => "4294967295",
                ("argmin", "ui64") => "18446744073709551615",
                ("argmin", "i1") => "1",
                _ => {
                    return Err(not_implemented(format!(
                        "mlir lowering: {name} unsupported element type '{elem_ty}'"
                    )));
                }
            };
            let idx_name = format!("%v{}", *next_ssa);
            *next_ssa += 1;
            let val_init = format!("%v{}", *next_ssa);
            *next_ssa += 1;
            let idx_init = format!("%v{}", *next_ssa);
            *next_ssa += 1;
            let scalar_val_ty = format!("tensor<{elem_ty}>");
            let scalar_idx_ty = format!("tensor<{idx_elem_ty}>");
            let (dims, _) = parse_tensor_type(&aty)?;
            let idx_tensor_ty = if dims.is_empty() {
                format!("tensor<{idx_elem_ty}>")
            } else {
                let dstr = dims
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join("x");
                format!("tensor<{dstr}x{idx_elem_ty}>")
            };
            let axis = axes.first().copied().unwrap_or(0);
            let axes_str = format_i64_array(&axes);
            let val_result = format!("%v{}", *next_ssa);
            *next_ssa += 1;
            let reduced: Vec<String> = dims
                .iter()
                .enumerate()
                .filter(|(index, _)| !axes.contains(&(*index as i64)))
                .map(|(_, dim)| dim.to_string())
                .collect();
            let tensor_of = |elem: &str| {
                if reduced.is_empty() {
                    format!("tensor<{elem}>")
                } else {
                    format!("tensor<{}x{elem}>", reduced.join("x"))
                }
            };
            let val_out_ty = tensor_of(elem_ty);
            // A reduce over (values, indices) returns both: the tuple result type must list
            // the reduced value tensor first and the index tensor second.
            format!(
                "    {idx_name} = stablehlo.iota dim = {axis} : {idx_tensor_ty}\n    {val_init} = stablehlo.constant dense<{init_val}> : {scalar_val_ty}\n    {idx_init} = stablehlo.constant dense<0> : {scalar_idx_ty}\n    {val_result}, {out_name} = \"stablehlo.reduce\"({arg}, {idx_name}, {val_init}, {idx_init}) ({{\n    ^bb0(%arg_v0: {scalar_val_ty}, %arg_i0: {scalar_idx_ty}, %arg_v1: {scalar_val_ty}, %arg_i1: {scalar_idx_ty}):\n      %cmp = stablehlo.compare {cmp_dir}, %arg_v0, %arg_v1 : ({scalar_val_ty}, {scalar_val_ty}) -> tensor<i1>\n      %rv = stablehlo.select %cmp, %arg_v0, %arg_v1 : tensor<i1>, {scalar_val_ty}\n      %ri = stablehlo.select %cmp, %arg_i0, %arg_i1 : tensor<i1>, {scalar_idx_ty}\n      stablehlo.return %rv, %ri : {scalar_val_ty}, {scalar_idx_ty}\n    }}) {{dimensions = {axes_str}}} : ({aty}, {idx_tensor_ty}, {scalar_val_ty}, {scalar_idx_ty}) -> ({val_out_ty}, {out_ty})"
            )
        }
        "reduce_window_sum" | "reduce_window_max" | "reduce_window_min" => {
            if invars.len() != 1 {
                return Err(value_error(format!("{name} expects 1 operand")));
            }
            let (arg, aty) = resolve_atom(&invars[0], env, body, next_ssa)?;
            let dimensions = extract_int_list(eqn, "window_dimensions")?;
            let rank = dimensions.len();
            let strides = extract_int_list(eqn, "window_strides").unwrap_or_else(|_| vec![1; rank]);
            let base_dilation =
                extract_int_list(eqn, "base_dilation").unwrap_or_else(|_| vec![1; rank]);
            let window_dilation =
                extract_int_list(eqn, "window_dilation").unwrap_or_else(|_| vec![1; rank]);
            let pad_rows = crate::_src::lax::lax::param_padding_config(&eqn.params(), "padding")
                .map_err(CoreIrError::Source)?
                .unwrap_or_default();
            let pad_str = if pad_rows.is_empty() {
                (0..rank)
                    .map(|_| "[0, 0]".to_owned())
                    .collect::<Vec<_>>()
                    .join(", ")
            } else {
                pad_rows
                    .iter()
                    .map(|(lo, hi, _)| format!("[{lo}, {hi}]"))
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            let reducer = name.strip_prefix("reduce_window_").unwrap_or("sum");
            let (_, elem_ty) = parse_tensor_type(&aty)?;
            let (op, init) = reduction_op_and_init(reducer, elem_ty)?;
            let init_name = format!("%v{}", *next_ssa);
            *next_ssa += 1;
            let scalar_ty = format!("tensor<{elem_ty}>");
            format!(
                "    {init_name} = stablehlo.constant dense<{init}> : {scalar_ty}\n    {out_name} = \"stablehlo.reduce_window\"({arg}, {init_name}) ({{\n    ^bb0(%lhs: {scalar_ty}, %rhs: {scalar_ty}):\n      %reduced = stablehlo.{op} %lhs, %rhs : {scalar_ty}\n      stablehlo.return %reduced : {scalar_ty}\n    }}) {{base_dilations = {}, padding = dense<[{pad_str}]> : tensor<{rank}x2xi64>, window_dilations = {}, window_dimensions = {}, window_strides = {}}} : ({aty}, {scalar_ty}) -> {out_ty}",
                format_i64_array(&base_dilation),
                format_i64_array(&window_dilation),
                format_i64_array(&dimensions),
                format_i64_array(&strides),
            )
        }
        "square" => {
            if invars.len() != 1 {
                return Err(value_error("square expects 1 operand"));
            }
            let (arg, aty) = resolve_atom(&invars[0], env, body, next_ssa)?;
            format!("    {out_name} = stablehlo.multiply {arg}, {arg} : {aty}")
        }
        "squeeze" => {
            if invars.len() != 1 {
                return Err(value_error("squeeze expects 1 operand"));
            }
            let (arg, aty) = resolve_atom(&invars[0], env, body, next_ssa)?;
            format!("    {out_name} = stablehlo.reshape {arg} : ({aty}) -> {out_ty}")
        }
        "gather" | "scatter" => {
            let is_gather = name == "gather";
            let expected = if is_gather { 2 } else { 3 };
            if invars.len() != expected {
                return Err(value_error(format!(
                    "{name} expects {expected} operands"
                )));
            }
            let (operand, oty) = resolve_atom(&invars[0], env, body, next_ssa)?;
            let (indices, ity) = resolve_atom(&invars[1], env, body, next_ssa)?;
            let dims = extract_int_tuple(eqn, "dimension_numbers")?;
            if dims.len() != 5 {
                return Err(value_error(format!(
                    "{name} requires a 5-tuple of dimension numbers"
                )));
            }
            let index_rank = parse_tensor_type(&ity)?.0.len();
            if index_rank == 0 {
                return Err(value_error(format!("{name} indices must have rank >= 1")));
            }
            let index_vector_dim = index_rank - 1;
            let list = |values: &[i64]| {
                values
                    .iter()
                    .map(|v| v.to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            if !dims[3].is_empty() || !dims[4].is_empty() {
                return Err(value_error(format!(
                    "{name} with batching dimensions is not lowered"
                )));
            }
            if is_gather {
                let slice_sizes = extract_int_list(eqn, "slice_sizes")?;
                let slice_sizes = slice_sizes
                    .iter()
                    .map(|v| v.to_string())
                    .collect::<Vec<_>>()
                    .join(", ");
                format!(
                    "    {out_name} = \"stablehlo.gather\"({operand}, {indices}) {{dimension_numbers = #stablehlo.gather<offset_dims = [{}], collapsed_slice_dims = [{}], start_index_map = [{}], index_vector_dim = {index_vector_dim}>, slice_sizes = array<i64: {slice_sizes}>}} : ({oty}, {ity}) -> {out_ty}",
                    list(&dims[0]),
                    list(&dims[1]),
                    list(&dims[2]),
                )
            } else {
                let (updates, uty) = resolve_atom(&invars[2], env, body, next_ssa)?;
                let update_kind = extract_string(eqn, "update_kind").unwrap_or_else(|_| "update".to_string());
                if update_kind != "update" {
                    return Err(value_error(format!(
                        "scatter with update_kind {update_kind:?} is not lowered"
                    )));
                }
                // StableHLO scatter carries a region that combines the current value with the
                // update; plain `.at[...].set(...)` is the identity on the update.
                let element = parse_tensor_type(&oty)?.1;
                format!(
                    "    {out_name} = \"stablehlo.scatter\"({operand}, {indices}, {updates}) ({{\n      ^bb0(%sc_a: tensor<{element}>, %sc_b: tensor<{element}>):\n        \"stablehlo.return\"(%sc_b) : (tensor<{element}>) -> ()\n    }}) {{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [{}], inserted_window_dims = [{}], scatter_dims_to_operand_dims = [{}], index_vector_dim = {index_vector_dim}>}} : ({oty}, {ity}, {uty}) -> {out_ty}",
                    list(&dims[0]),
                    list(&dims[1]),
                    list(&dims[2]),
                )
            }
        }
        "slice" => {
            if invars.len() != 1 {
                return Err(value_error("slice expects 1 operand"));
            }
            let (arg, aty) = resolve_atom(&invars[0], env, body, next_ssa)?;
            let start = extract_int_list(eqn, "start_indices")?;
            let limit = extract_int_list(eqn, "limit_indices")?;
            let strides = extract_int_list(eqn, "strides").unwrap_or_else(|_| vec![1; start.len()]);
            let spec = start
                .iter()
                .zip(limit.iter())
                .zip(strides.iter())
                .map(|((s, l), st)| format!("{s}:{l}:{st}"))
                .collect::<Vec<_>>()
                .join(", ");
            format!("    {out_name} = stablehlo.slice {arg} [{spec}] : ({aty}) -> {out_ty}")
        }
        "exp2" => {
            if invars.len() != 1 {
                return Err(value_error("exp2 expects 1 operand"));
            }
            let (arg, aty) = resolve_atom(&invars[0], env, body, next_ssa)?;
            let constant = format!("%v{}", *next_ssa);
            *next_ssa += 1;
            let scaled = format!("%v{}", *next_ssa);
            *next_ssa += 1;
            format!(
                "    {constant} = stablehlo.constant dense<0.6931471805599453> : {aty}\n    {scaled} = stablehlo.multiply {arg}, {constant} : {aty}\n    {out_name} = stablehlo.exponential {scaled} : {out_ty}"
            )
        }
        "log2" => {
            if invars.len() != 1 {
                return Err(value_error("log2 expects 1 operand"));
            }
            let (arg, aty) = resolve_atom(&invars[0], env, body, next_ssa)?;
            let constant = format!("%v{}", *next_ssa);
            *next_ssa += 1;
            let logged = format!("%v{}", *next_ssa);
            *next_ssa += 1;
            format!(
                "    {constant} = stablehlo.constant dense<0.6931471805599453> : {aty}\n    {logged} = stablehlo.log {arg} : {aty}\n    {out_name} = stablehlo.divide {logged}, {constant} : {out_ty}"
            )
        }
        "name" => {
            if invars.len() != 1 {
                return Err(value_error("name expects 1 operand"));
            }
            let (src, _) = resolve_atom(&invars[0], env, body, next_ssa)?;
            format!("    {out_name} = stablehlo.optimization_barrier {src} : {out_ty}")
        }
        other => {
            return Err(not_implemented(format!(
                "mlir lowering: primitive '{other}' is not yet implemented"
            )));
        }
    };

    env.push((outvars[0].clone(), out_name));
    body.push(line);
    Ok(())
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
                Ok(("multiply", "(1.000000e+00,0.000000e+00)"))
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

fn extract_int(eqn: &JaxprEqn, key: &str) -> Result<i64, CoreIrError> {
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
