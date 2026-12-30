use num_bigint::BigInt;

use crate::_src::core::{
    value_error, AbstractValueRef, Atom, CoreIrError, JaxprEqn, ShapedArray, Var,
};
use crate::_src::dtypes::DType;

use crate::_src::interpreters::mlir::{
    aval_to_ir_type, column_major_matrix_layout, extract_bool, format_i64_array,
    format_tensor_type, fresh_ssa, layout_attr_text, not_implemented,
    parse_tensor_type, resolve_atom, row_major_layout, LoweringPlatform,
};

/// CPU lowering for `geqrf_p`: `stablehlo.custom_call @lapack_<p>geqrf_ffi`.
pub(in crate::_src::interpreters::mlir) fn lower_geqrf_eqn(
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
pub(in crate::_src::interpreters::mlir) fn lower_qr_eqn(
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
    let tensor_ty = |dims: &[usize]| format_tensor_type(dims, elem);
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
    let r_iota_ty = format_tensor_type(&r_dims, "i32");
    let pred_ty = format_tensor_type(&r_dims, "i1");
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
pub(in crate::_src::interpreters::mlir) fn lower_geqp3_eqn(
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
pub(in crate::_src::interpreters::mlir) fn lower_lu_eqn(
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

pub(in crate::_src::interpreters::mlir) fn lower_householder_product_eqn(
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

pub(in crate::_src::interpreters::mlir) fn lower_cholesky_eqn(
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

pub(in crate::_src::interpreters::mlir) fn lower_triangular_solve_eqn(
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

