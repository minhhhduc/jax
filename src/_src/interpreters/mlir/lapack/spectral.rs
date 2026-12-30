use num_bigint::BigInt;

use crate::_src::core::{
    value_error, AbstractValueRef, Atom, CoreIrError, JaxprEqn, ShapedArray, Var,
};
use crate::_src::dtypes::DType;

use crate::_src::interpreters::mlir::{
    aval_to_ir_type, column_major_matrix_layout, extract_bool, fresh_ssa,
    layout_attr_text, nan_literal_for, not_implemented,
    parse_tensor_type, resolve_atom, row_major_layout, LoweringPlatform,
};
/// CPU lowering for `eig_p`: `stablehlo.custom_call @lapack_<p>geev_ffi`.
pub(in crate::_src::interpreters::mlir) fn lower_eig_eqn(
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
pub(in crate::_src::interpreters::mlir) fn lower_schur_eqn(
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
pub(in crate::_src::interpreters::mlir) fn lower_svd_eqn(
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
pub(in crate::_src::interpreters::mlir) fn lower_eigh_eqn(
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
