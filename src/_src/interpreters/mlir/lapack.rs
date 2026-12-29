//! CPU LAPACK custom-call lowering for `jax/_src/interpreters/mlir.py`.
//!
//! Cohesive Rust-owned submodule under R-26 so the upstream-shaped `mlir.rs`
//! facade stays stable while LAPACK custom calls stay isolated.

use num_bigint::BigInt;

use crate::_src::core::{
    value_error, AbstractValueRef, Atom, CoreIrError, JaxprEqn, ShapedArray, Var,
};
use crate::_src::dtypes::DType;

use super::{
    aval_to_ir_type, column_major_matrix_layout, extract_bool, format_i64_array, fresh_ssa, layout_attr_text,
    nan_literal_for, not_implemented, parse_tensor_type, resolve_atom, row_major_layout,
    LoweringPlatform,
};

/// CPU lowering for `eig_p`: `stablehlo.custom_call @lapack_<p>geev_ffi`.
pub(super) fn lower_eig_eqn(
    eqn: &JaxprEqn,
    invars: &[Atom],
    outvars: &[Var],
    env: &mut Vec<(Var, String)>,
    body: &mut Vec<String>,
    next_ssa: &mut usize,
    platform: LoweringPlatform,
) -> Result<(), CoreIrError> {
    if invars.len() != 1 {
        return Err(value_error("eig expects 1 operand"));
    }
    let compute_left = extract_bool(eqn, "compute_left_eigenvectors", true)?;
    let compute_right = extract_bool(eqn, "compute_right_eigenvectors", true)?;
    let expected = 1 + usize::from(compute_left) + usize::from(compute_right);
    if outvars.len() != expected {
        return Err(value_error("eig output count does not match eigenvector options"));
    }
    let (arg, aty) = resolve_atom(&invars[0], env, body, next_ssa)?;
    let (dims, elem) = parse_tensor_type(&aty)?;
    if platform != LoweringPlatform::Cpu
        || !matches!(elem.as_ref(), "f32" | "f64" | "complex<f32>" | "complex<f64>")
    {
        return Err(not_implemented(
            "mlir lowering: eig supports the CPU LAPACK custom call for float/complex dtypes only",
        ));
    }
    let rank = dims.len();
    if rank < 2 {
        return Err(value_error("eig operand must have rank >= 2"));
    }
    let shape: Vec<usize> = dims.iter().map(|&d| d.max(0) as usize).collect();
    let n = shape[rank - 1];
    if shape[rank - 2] != n {
        return Err(value_error("eig operand must be square"));
    }
    let batch_rank = rank - 2;
    let batch_big: Vec<BigInt> = shape[..batch_rank]
        .iter()
        .map(|&d| BigInt::from(d))
        .collect();
    let real = matches!(elem.as_ref(), "f32" | "f64");
    let (prefix, real_dtype, complex_dtype) = match elem.as_ref() {
        "f32" => ('s', DType::Float32, DType::Complex64),
        "f64" => ('d', DType::Float64, DType::Complex128),
        "complex<f32>" => ('c', DType::Float32, DType::Complex64),
        _ => ('z', DType::Float64, DType::Complex128),
    };
    let target = format!("lapack_{prefix}geev_ffi");
    let mut w_shape: Vec<BigInt> = batch_big.clone();
    w_shape.push(BigInt::from(n));
    let real_w_ty = aval_to_ir_type(&AbstractValueRef::new(ShapedArray::new(
        w_shape.clone(),
        real_dtype,
        false,
    )))?;
    let shape_big: Vec<BigInt> = shape.iter().map(|&d| BigInt::from(d)).collect();
    let complex_w_ty = aval_to_ir_type(&AbstractValueRef::new(ShapedArray::new(
        w_shape,
        complex_dtype,
        false,
    )))?;
    let vec_ty = aval_to_ir_type(&AbstractValueRef::new(ShapedArray::new(
        shape_big,
        complex_dtype,
        false,
    )))?;
    let info_ty = aval_to_ir_type(&AbstractValueRef::new(ShapedArray::new(
        batch_big,
        DType::Int32,
        false,
    )))?;
    let col = layout_attr_text(&column_major_matrix_layout(rank));
    let row_w = layout_attr_text(&row_major_layout(rank - 1));
    let row_info = layout_attr_text(&row_major_layout(batch_rank));
    let (result_count, result_types, result_layouts) = if real {
        (
            5,
            format!("{real_w_ty}, {real_w_ty}, {vec_ty}, {vec_ty}, {info_ty}"),
            format!("{row_w}, {row_w}, {col}, {col}, {row_info}"),
        )
    } else {
        (
            4,
            format!("{complex_w_ty}, {vec_ty}, {vec_ty}, {info_ty}"),
            format!("{row_w}, {col}, {col}, {row_info}"),
        )
    };
    let left_attr: u8 = if compute_left { b'V' } else { b'N' };
    let right_attr: u8 = if compute_right { b'V' } else { b'N' };
    let call = fresh_ssa(next_ssa);
    body.push(format!(
        "    {call}:{result_count} = stablehlo.custom_call @{target}({arg}) {{backend_config = \"\", mhlo.backend_config = {{compute_left = {left_attr} : ui8, compute_right = {right_attr} : ui8}}, mhlo.frontend_attributes = {{num_batch_dims = \"{batch_rank}\"}}, operand_layouts = [{col}], result_layouts = [{result_layouts}]}} : ({aty}) -> ({result_types})"
    ));
    let mut out_names: Vec<String> = Vec::new();
    let w_name = if real {
        let wr = format!("{call}#0");
        let wi = format!("{call}#1");
        let name = fresh_ssa(next_ssa);
        body.push(format!(
            "    {name} = stablehlo.complex {wr}, {wi} : ({real_w_ty}, {real_w_ty}) -> {complex_w_ty}"
        ));
        name
    } else {
        format!("{call}#0")
    };
    out_names.push(w_name);
    if real {
        if compute_left {
            out_names.push(format!("{call}#2"));
        }
        if compute_right {
            out_names.push(format!("{call}#3"));
        }
    } else {
        if compute_left {
            out_names.push(format!("{call}#1"));
        }
        if compute_right {
            out_names.push(format!("{call}#2"));
        }
    }
    for (var, name) in outvars.iter().cloned().zip(out_names) {
        env.push((var, name));
    }
    Ok(())
}

/// CPU lowering for `schur_p`: `stablehlo.custom_call @lapack_<p>gees_ffi`.
pub(super) fn lower_schur_eqn(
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
pub(super) fn lower_svd_eqn(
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
    let subset = eqn
        .params()
        .read()
        .ok()
        .and_then(|params| params.get("subset_by_index").cloned())
        .and_then(|value| {
            (&*value as &dyn std::any::Any)
                .downcast_ref::<Vec<i64>>()
                .cloned()
        });
    if let Some(range) = subset {
        if range.as_slice() != [0, k as i64] {
            return Err(not_implemented(
                "subset_by_index not implemented for CPU and GPU",
            ));
        }
    }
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
pub(super) fn lower_eigh_eqn(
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
    let subset = eqn
        .params()
        .read()
        .ok()
        .and_then(|params| params.get("subset_by_index").cloned())
        .and_then(|value| {
            (&*value as &dyn std::any::Any)
                .downcast_ref::<Vec<i64>>()
                .cloned()
        });
    if let Some(range) = subset {
        if range.as_slice() != [0, n as i64] {
            return Err(not_implemented(
                "subset_by_index not supported on CPU and GPU",
            ));
        }
    }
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
pub(super) fn lower_geqrf_eqn(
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

/// CPU lowering for `qr_p` (`jax/_src/lax/linalg.py::_qr_lowering`):
/// `geqrf`/`geqp3` followed by `householder_product`, triangular cleanup, and
/// the Python `p -= 1` permutation adjustment.
pub(super) fn lower_qr_eqn(
    eqn: &JaxprEqn,
    invars: &[Atom],
    outvars: &[Var],
    env: &mut Vec<(Var, String)>,
    body: &mut Vec<String>,
    next_ssa: &mut usize,
    platform: LoweringPlatform,
) -> Result<(), CoreIrError> {
    let pivoting = extract_bool(eqn, "pivoting", false)?;
    let full_matrices = extract_bool(eqn, "full_matrices", true)?;
    let expected_out = if pivoting { 3 } else { 2 };
    if invars.len() != 1 || outvars.len() != expected_out {
        return Err(value_error("qr expects one operand and two or three outputs"));
    }
    let (arg, aty) = resolve_atom(&invars[0], env, body, next_ssa)?;
    let dtype = outvars[0]
        .aval()
        .comparison()
        .map(|comparison| comparison.dtype)
        .ok_or_else(|| value_error("qr output must be a shaped array"))?;
    if platform != LoweringPlatform::Cpu
        || !matches!(
            dtype,
            DType::Float32 | DType::Float64 | DType::Complex64 | DType::Complex128
        )
    {
        return Err(not_implemented(
            "mlir lowering: qr supports the CPU LAPACK custom call for float/complex dtypes only",
        ));
    }
    let (dims, elem) = parse_tensor_type(&aty)?;
    let rank = dims.len();
    if rank < 2 {
        return Err(value_error("qr operand must have rank >= 2"));
    }
    let shape: Vec<usize> = dims.iter().map(|&d| d.max(0) as usize).collect();
    let batch = &shape[..rank - 2];
    let m = shape[rank - 2];
    let n = shape[rank - 1];
    let k = m.min(n);
    if m == 0 || n == 0 {
        return Err(not_implemented(
            "mlir lowering: qr with an empty matrix dimension is not implemented",
        ));
    }
    let tensor_ty = |dims: &[usize]| {
        if dims.is_empty() {
            format!("tensor<{elem}>")
        } else {
            format!(
                "tensor<{}x{elem}>",
                dims.iter().map(ToString::to_string).collect::<Vec<_>>().join("x")
            )
        }
    };
    let batch_rank = rank - 2;
    let (prefix, orgqr) = match dtype {
        DType::Float32 => ('s', "sorgqr"),
        DType::Float64 => ('d', "dorgqr"),
        DType::Complex64 => ('c', "cungqr"),
        _ => ('z', "zungqr"),
    };
    let ctx_attrs = |layouts: Vec<String>| {
        format!(
            "backend_config = \"\", mhlo.backend_config = {{}}, mhlo.frontend_attributes = {{num_batch_dims = \"{batch_rank}\"}}, operand_layouts = [{}]",
            layouts.join(", ")
        )
    };
    let emit_zero_scalar = |body: &mut Vec<String>, next_ssa: &mut usize| -> String {
        if elem.starts_with("complex") {
            let real_ty = if elem == "complex<f32>" { "f32" } else { "f64" };
            let r = fresh_ssa(next_ssa);
            body.push(format!(
                "    {r} = stablehlo.constant dense<0.0> : tensor<{real_ty}>"
            ));
            let z = fresh_ssa(next_ssa);
            body.push(format!(
                "    {z} = stablehlo.complex {r}, {r} : (tensor<{real_ty}>, tensor<{real_ty}>) -> tensor<{elem}>"
            ));
            z
        } else {
            let z = fresh_ssa(next_ssa);
            body.push(format!("    {z} = stablehlo.constant dense<0.0> : tensor<{elem}>"));
            z
        }
    };
    let tau_dims = {
        let mut d = batch.to_vec();
        d.push(k);
        d
    };
    let tau_ty = tensor_ty(&tau_dims);
    let (r_raw, taus, perm_raw) = if pivoting {
        let p_ty = aval_to_ir_type(&outvars[2].aval())?;
        let jpvt = fresh_ssa(next_ssa);
        body.push(format!("    {jpvt} = stablehlo.constant dense<0> : {p_ty}"));
        let call = fresh_ssa(next_ssa);
        let layouts = vec![
            layout_attr_text(&column_major_matrix_layout(rank)),
            layout_attr_text(&row_major_layout(rank - 1)),
        ];
        body.push(format!(
            "    {call}:3 = stablehlo.custom_call @lapack_{prefix}geqp3_ffi({arg}, {jpvt}) {{{}, result_layouts = [{}, {}, {}]}} : ({aty}, {p_ty}) -> ({aty}, {p_ty}, {tau_ty})",
            ctx_attrs(layouts),
            layout_attr_text(&column_major_matrix_layout(rank)),
            layout_attr_text(&row_major_layout(rank - 1)),
            layout_attr_text(&row_major_layout(rank - 1)),
        ));
        (
            format!("{call}#0"),
            format!("{call}#2"),
            Some((format!("{call}#1"), p_ty)),
        )
    } else {
        let call = fresh_ssa(next_ssa);
        body.push(format!(
            "    {call}:2 = stablehlo.custom_call @lapack_{prefix}geqrf_ffi({arg}) {{{}, output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 0, operand_tuple_indices = []>], result_layouts = [{}, {}]}} : ({aty}) -> ({aty}, {tau_ty})",
            ctx_attrs(vec![layout_attr_text(&column_major_matrix_layout(rank))]),
            layout_attr_text(&column_major_matrix_layout(rank)),
            layout_attr_text(&row_major_layout(rank - 1)),
        ));
        (format!("{call}#0"), format!("{call}#1"), None)
    };

    let q_out_ty = aval_to_ir_type(&outvars[0].aval())?;
    let r_out_ty = aval_to_ir_type(&outvars[1].aval())?;
    let (q_in, q_in_ty) = if m < n {
        let mut qin_dims = batch.to_vec();
        qin_dims.push(m);
        qin_dims.push(m);
        let qin_ty = tensor_ty(&qin_dims);
        let slice = fresh_ssa(next_ssa);
        let mut limits: Vec<String> = shape.iter().map(ToString::to_string).collect();
        limits[rank - 2] = m.to_string();
        limits[rank - 1] = m.to_string();
        let starts: Vec<String> = vec!["0".to_owned(); rank];
        let steps: Vec<String> = vec!["1".to_owned(); rank];
        let spec = starts
            .iter()
            .zip(limits.iter())
            .zip(steps.iter())
            .map(|((s, l), st)| format!("{s}:{l}:{st}"))
            .collect::<Vec<_>>()
            .join(", ");
        body.push(format!(
            "    {slice} = stablehlo.slice {r_raw} [{spec}] : ({aty}) -> {qin_ty}"
        ));
        (slice, qin_ty)
    } else if full_matrices {
        let mut qin_dims = batch.to_vec();
        qin_dims.push(m);
        qin_dims.push(m);
        let qin_ty = tensor_ty(&qin_dims);
        let zero = emit_zero_scalar(body, next_ssa);
        let mut low: Vec<i64> = vec![0; rank];
        let mut high: Vec<i64> = vec![0; rank];
        low[rank - 2] = 0;
        high[rank - 1] = (m - n) as i64;
        let interior: Vec<i64> = vec![0; rank];
        let pad = fresh_ssa(next_ssa);
        body.push(format!(
            "    {pad} = \"stablehlo.pad\"({r_raw}, {zero}) {{edge_padding_low = {}, edge_padding_high = {}, interior_padding = {}}} : ({aty}, tensor<{elem}>) -> {qin_ty}",
            format_i64_array(&low),
            format_i64_array(&high),
            format_i64_array(&interior),
        ));
        (pad, qin_ty)
    } else {
        (r_raw.clone(), aty.clone())
    };
    let orgqr_out = fresh_ssa(next_ssa);
    let layouts = vec![
        layout_attr_text(&column_major_matrix_layout(rank)),
        layout_attr_text(&row_major_layout(rank - 1)),
    ];
    body.push(format!(
        "    {orgqr_out} = stablehlo.custom_call @lapack_{orgqr}_ffi({q_in}, {taus}) {{{}, output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>], result_layouts = [{}]}} : ({q_in_ty}, {tau_ty}) -> {q_out_ty}",
        ctx_attrs(layouts),
        layout_attr_text(&column_major_matrix_layout(rank)),
    ));

    let r_input = if m >= n && !full_matrices {
        let slice = fresh_ssa(next_ssa);
        let mut limits: Vec<String> = shape.iter().map(ToString::to_string).collect();
        limits[rank - 2] = n.to_string();
        limits[rank - 1] = n.to_string();
        let starts: Vec<String> = vec!["0".to_owned(); rank];
        let steps: Vec<String> = vec!["1".to_owned(); rank];
        let spec = starts
            .iter()
            .zip(limits.iter())
            .zip(steps.iter())
            .map(|((s, l), st)| format!("{s}:{l}:{st}"))
            .collect::<Vec<_>>()
            .join(", ");
        body.push(format!(
            "    {slice} = stablehlo.slice {r_raw} [{spec}] : ({aty}) -> {r_out_ty}"
        ));
        slice
    } else {
        r_raw
    };
    // `_triu(r, 0)`: keep entries where row <= col, zero below the diagonal.
    let (r_dims, _r_elem) = parse_tensor_type(&r_out_ty)?;
    let r_iota_ty = {
        let dims_str = r_dims
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("x");
        format!("tensor<{dims_str}xi32>")
    };
    let pred_ty = {
        let dims_str = r_dims
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("x");
        format!("tensor<{dims_str}xi1>")
    };
    let rows = fresh_ssa(next_ssa);
    let cols = fresh_ssa(next_ssa);
    body.push(format!(
        "    {rows} = stablehlo.iota dim = {} : {r_iota_ty}",
        rank - 2
    ));
    body.push(format!(
        "    {cols} = stablehlo.iota dim = {} : {r_iota_ty}",
        rank - 1
    ));
    let mask = fresh_ssa(next_ssa);
    body.push(format!(
        "    {mask} = stablehlo.compare LE, {rows}, {cols}, SIGNED : ({r_iota_ty}, {r_iota_ty}) -> {pred_ty}"
    ));
    let zero_full = if elem.starts_with("complex") {
        let zero = emit_zero_scalar(body, next_ssa);
        let z = fresh_ssa(next_ssa);
        body.push(format!(
            "    {z} = stablehlo.broadcast_in_dim {zero}, dims = [] : (tensor<{elem}>) -> {r_out_ty}"
        ));
        z
    } else {
        let z = fresh_ssa(next_ssa);
        body.push(format!("    {z} = stablehlo.constant dense<0.0> : {r_out_ty}"));
        z
    };
    let r_upper = fresh_ssa(next_ssa);
    body.push(format!(
        "    {r_upper} = stablehlo.select {mask}, {r_input}, {zero_full} : {pred_ty}, {r_out_ty}"
    ));
    env.push((outvars[0].clone(), orgqr_out));
    env.push((outvars[1].clone(), r_upper));
    if let Some((perm_raw, p_ty)) = perm_raw {
        let one = fresh_ssa(next_ssa);
        body.push(format!("    {one} = stablehlo.constant dense<1> : tensor<i32>"));
        let one_b = fresh_ssa(next_ssa);
        body.push(format!(
            "    {one_b} = stablehlo.broadcast_in_dim {one}, dims = [] : (tensor<i32>) -> {p_ty}"
        ));
        let p = fresh_ssa(next_ssa);
        body.push(format!(
            "    {p} = stablehlo.subtract {perm_raw}, {one_b} : ({p_ty}, {p_ty}) -> {p_ty}"
        ));
        env.push((outvars[2].clone(), p));
    }
    Ok(())
}

/// CPU lowering for `geqp3_p`: `stablehlo.custom_call @lapack_<p>geqp3_ffi`.
pub(super) fn lower_geqp3_eqn(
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
pub(super) fn lower_lu_eqn(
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

pub(super) fn lower_householder_product_eqn(
    _eqn: &JaxprEqn,
    invars: &[Atom],
    outvars: &[Var],
    env: &mut Vec<(Var, String)>,
    body: &mut Vec<String>,
    next_ssa: &mut usize,
    platform: LoweringPlatform,
    out_name: &str,
    out_ty: &str,
) -> Result<String, CoreIrError> {
    Ok({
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
    })
}

pub(super) fn lower_cholesky_eqn(
    eqn: &JaxprEqn,
    invars: &[Atom],
    outvars: &[Var],
    env: &mut Vec<(Var, String)>,
    body: &mut Vec<String>,
    next_ssa: &mut usize,
    platform: LoweringPlatform,
    out_name: &str,
    out_ty: &str,
) -> Result<String, CoreIrError> {
    Ok({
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
    })
}

pub(super) fn lower_triangular_solve_eqn(
    eqn: &JaxprEqn,
    invars: &[Atom],
    outvars: &[Var],
    env: &mut Vec<(Var, String)>,
    body: &mut Vec<String>,
    next_ssa: &mut usize,
    platform: LoweringPlatform,
    out_name: &str,
    out_ty: &str,
) -> Result<String, CoreIrError> {
    Ok({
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
    })
}

