use super::*;

pub(super) fn lower(
    eqn: &JaxprEqn,
    name: &String,
    invars: &[Atom],
    outvars: &[Var],
    env: &mut Vec<(Var, String)>,
    body: &mut Vec<String>,
    next_ssa: &mut usize,
    platform: LoweringPlatform,
    out_name: &str,
    out_ty: &str,
) -> Result<Option<String>, CoreIrError> {
    let line = match name.as_str() {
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
            let reducer_body = emit_reducer_body(op, elem_ty, &scalar_ty, next_ssa)?;
            format!(
                "    {init_name} = stablehlo.constant dense<{init}> : {scalar_ty}\n    {out_name} = \"stablehlo.reduce\"({arg}, {init_name}) ({{\n    ^bb0(%lhs: {scalar_ty}, %rhs: {scalar_ty}):\n{reducer_body}\n      stablehlo.return %reduced : {scalar_ty}\n    }}) {{dimensions = {axes_str}}} : ({aty}, {scalar_ty}) -> {out_ty}"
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
                let precision = eqn
                    .params()
                    .read()
                    .expect("params lock poisoned")
                    .get("precision")
                    .and_then(|value| value.downcast_ref::<String>())
                    .cloned();
                if let Some(precision) = precision {
                    let dot_attr = format!(
                        "#stablehlo.dot<lhs_batching_dimensions = [{}], rhs_batching_dimensions = [{}], lhs_contracting_dimensions = [{}], rhs_contracting_dimensions = [{}]>",
                        fmt_dims(&lhs_batch),
                        fmt_dims(&rhs_batch),
                        fmt_dims(&lhs_contract),
                        fmt_dims(&rhs_contract)
                    );
                    format!(
                        "    {out_name} = \"stablehlo.dot_general\"({lhs}, {rhs}) {{dot_dimension_numbers = {dot_attr}, precision_config = [#stablehlo<precision {precision}>, #stablehlo<precision {precision}>]}} : ({lty}, {rty}) -> {out_ty}"
                    )
                } else {
                    format!(
                        "    {out_name} = stablehlo.dot_general {lhs}, {rhs}, {} : ({lty}, {rty}) -> {out_ty}",
                        clauses.join(", ")
                    )
                }
            } else {
                format!("    {out_name} = stablehlo.dot {lhs}, {rhs} : ({lty}, {rty}) -> {out_ty}")
            }
        }
        "scaled_dot" => {
            // Source `jax/_src/lax/scaled_dot.py::_scaled_dot_impl`:
            // broadcast each scale along contracting dims, convert operands and
            // scales to bf16, multiply, then contract via `stablehlo.dot_general`.
            if invars.len() != 4 {
                return Err(value_error(
                    "scaled_dot expects 4 operands (lhs, rhs, lhs_scale, rhs_scale)",
                ));
            }
            let (lhs, lty) = resolve_atom(&invars[0], env, body, next_ssa)?;
            let (rhs, rty) = resolve_atom(&invars[1], env, body, next_ssa)?;
            let (lhs_scale, lsty) = resolve_atom(&invars[2], env, body, next_ssa)?;
            let (rhs_scale, rsty) = resolve_atom(&invars[3], env, body, next_ssa)?;
            let ((lhs_contract, rhs_contract), (lhs_batch, rhs_batch)) =
                crate::_src::lax::lax::param_dimension_numbers(&eqn.params())
                    .map_err(CoreIrError::Source)?;
            let mut scale_operand = |operand: String,
                                     op_ty: String,
                                     scale: String,
                                     sc_ty: String,
                                     contracting: &[usize]|
             -> Result<(String, String), CoreIrError> {
                let (op_shape, op_elem) = parse_tensor_type(&op_ty)?;
                let (mut sc_shape, sc_elem) = parse_tensor_type(&sc_ty)?;
                let op_elem = op_elem.to_owned();
                let sc_elem = sc_elem.to_owned();
                let mut cur_scale = scale;
                let mut cur_sc_ty = sc_ty;
                for &axis in contracting {
                    if axis >= op_shape.len() || axis >= sc_shape.len() {
                        return Err(value_error(format!(
                            "scaled_dot contracting dim {axis} out of range"
                        )));
                    }
                    if sc_shape[axis] != op_shape[axis] {
                        if sc_shape[axis] <= 0 || op_shape[axis] % sc_shape[axis] != 0 {
                            return Err(value_error(format!(
                                "scaled_dot contracting dim {axis} ({}) not divisible by scale dim ({})",
                                op_shape[axis], sc_shape[axis]
                            )));
                        }
                        let multiplier = op_shape[axis] / sc_shape[axis];
                        let mut bcast_shape = sc_shape.clone();
                        bcast_shape.insert(axis + 1, multiplier);
                        let bcast_dims: Vec<String> = (0..sc_shape.len())
                            .map(|d| (if d <= axis { d } else { d + 1 }).to_string())
                            .collect();
                        let bcast_ty = format_tensor_type(&bcast_shape, &sc_elem);
                        let bcast_name = fresh_ssa(next_ssa);
                        body.push(format!(
                            "    {bcast_name} = stablehlo.broadcast_in_dim {cur_scale}, dims = [{}] : ({cur_sc_ty}) -> {bcast_ty}",
                            bcast_dims.join(", ")
                        ));
                        sc_shape[axis] = op_shape[axis];
                        let reshaped_ty = format_tensor_type(&sc_shape, &sc_elem);
                        let reshaped_name = fresh_ssa(next_ssa);
                        body.push(format!(
                            "    {reshaped_name} = stablehlo.reshape {bcast_name} : ({bcast_ty}) -> {reshaped_ty}"
                        ));
                        cur_scale = reshaped_name;
                        cur_sc_ty = reshaped_ty;
                    }
                }
                let bf16_ty = format_tensor_type(&op_shape, "bf16");
                let op_bf16 = if op_elem == "bf16" {
                    operand
                } else {
                    let v = fresh_ssa(next_ssa);
                    body.push(format!(
                        "    {v} = stablehlo.convert {operand} : ({op_ty}) -> {bf16_ty}"
                    ));
                    v
                };
                let sc_bf16_ty = format_tensor_type(&sc_shape, "bf16");
                let sc_bf16 = if sc_elem == "bf16" {
                    cur_scale
                } else {
                    let v = fresh_ssa(next_ssa);
                    body.push(format!(
                        "    {v} = stablehlo.convert {cur_scale} : ({cur_sc_ty}) -> {sc_bf16_ty}"
                    ));
                    v
                };
                let scaled = fresh_ssa(next_ssa);
                body.push(format!(
                    "    {scaled} = stablehlo.multiply {op_bf16}, {sc_bf16} : {bf16_ty}"
                ));
                Ok((scaled, bf16_ty))
            };
            let (lhs_scaled, lhs_bf16_ty) =
                scale_operand(lhs, lty, lhs_scale, lsty, &lhs_contract)?;
            let (rhs_scaled, rhs_bf16_ty) =
                scale_operand(rhs, rty, rhs_scale, rsty, &rhs_contract)?;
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
                "    {out_name} = stablehlo.dot_general {lhs_scaled}, {rhs_scaled}, {} : ({lhs_bf16_ty}, {rhs_bf16_ty}) -> {out_ty}",
                clauses.join(", ")
            )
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
        "conv_general_dilated" => {
            if invars.len() != 2 {
                return Err(value_error("conv_general_dilated expects lhs and rhs"));
            }
            let (lhs, lty) = resolve_atom(&invars[0], env, body, next_ssa)?;
            let (rhs, rty) = resolve_atom(&invars[1], env, body, next_ssa)?;
            let lhs_spec = extract_string(eqn, "lhs_spec")?;
            let rhs_spec = extract_string(eqn, "rhs_spec")?;
            let out_spec = extract_string(eqn, "out_spec")?;
            // Map spec characters (N=b, C=f, O=o, I=i, spatial chars -> 0, 1, ...) per StableHLO.
            let spatial_chars: Vec<char> = lhs_spec
                .chars()
                .filter(|&c| c != 'N' && c != 'C')
                .collect();
            let fmt_spec = |spec: &str, is_rhs: bool| -> Result<String, CoreIrError> {
                let mut parts = Vec::with_capacity(spec.len());
                for ch in spec.chars() {
                    if is_rhs && ch == 'O' {
                        parts.push("o".to_owned());
                    } else if is_rhs && ch == 'I' {
                        parts.push("i".to_owned());
                    } else if !is_rhs && ch == 'N' {
                        parts.push("b".to_owned());
                    } else if !is_rhs && ch == 'C' {
                        parts.push("f".to_owned());
                    } else if let Some(idx) = spatial_chars.iter().position(|&sc| sc == ch) {
                        parts.push(idx.to_string());
                    } else {
                        return Err(value_error(format!(
                            "unknown conv_general_dilated spec char '{ch}' in '{spec}'"
                        )));
                    }
                }
                Ok(format!("[{}]", parts.join(", ")))
            };
            let spatial_rank = spatial_chars.len();
            let strides = extract_int_list(eqn, "window_strides")
                .unwrap_or_else(|_| vec![1; spatial_rank]);
            let lhs_dil = extract_int_list(eqn, "lhs_dilation")
                .unwrap_or_else(|_| vec![1; spatial_rank]);
            let rhs_dil = extract_int_list(eqn, "rhs_dilation")
                .unwrap_or_else(|_| vec![1; spatial_rank]);
            let pad_cfg = crate::_src::lax::lax::param_padding_config(&eqn.params(), "padding")
                .map_err(CoreIrError::Source)?
                .unwrap_or_default();
            let pad_str = pad_cfg
                .iter()
                .map(|(lo, hi, _)| format!("[{lo}, {hi}]"))
                .collect::<Vec<_>>()
                .join(", ");
            let fgc = eqn
                .params()
                .read()
                .ok()
                .and_then(|g| g.get("feature_group_count").cloned())
                .and_then(|v| {
                    (&*v as &dyn std::any::Any)
                        .downcast_ref::<num_bigint::BigInt>()
                        .and_then(|b| i64::try_from(b).ok())
                })
                .unwrap_or(1);
            let join = |v: &[i64]| v.iter().map(ToString::to_string).collect::<Vec<_>>().join(", ");
            format!(
                "    {out_name} = stablehlo.convolution({lhs}, {rhs}) dim_numbers = {}x{}->{}, window = {{stride = [{}], pad = [{pad_str}], lhs_dilate = [{}], rhs_dilate = [{}]}} {{batch_group_count = 1 : i64, feature_group_count = {fgc} : i64}} : ({lty}, {rty}) -> {out_ty}",
                fmt_spec(&lhs_spec, false)?,
                fmt_spec(&rhs_spec, true)?,
                fmt_spec(&out_spec, false)?,
                join(&strides),
                join(&lhs_dil),
                join(&rhs_dil),
            )
        }
        "empty" => {
            // `jax/_src/lax/lax.py:12115-12119`: `_empty_lower` emits zero scalar + broadcast_in_dim.
            let (_, elem) = parse_tensor_type(&out_ty)?;
            let scalar_ty = format!("tensor<{elem}>");
            let zero_lit = if elem.starts_with("complex<") {
                "(0.0, 0.0)"
            } else if elem == "i1" {
                "false"
            } else if elem.starts_with('f') || elem.starts_with("bf") {
                "0.0"
            } else {
                "0"
            };
            let z = format!("%v{}", *next_ssa);
            *next_ssa += 1;
            format!(
                "    {z} = stablehlo.constant dense<{zero_lit}> : {scalar_ty}\n    {out_name} = stablehlo.broadcast_in_dim {z}, dims = [] : ({scalar_ty}) -> {out_ty}"
            )
        }
        "householder_product" => lapack::lower_householder_product_eqn(
            eqn, &invars, &outvars, env, body, next_ssa, platform, &out_name, &out_ty,
        )?,
        "cholesky" => lapack::lower_cholesky_eqn(
            eqn, &invars, &outvars, env, body, next_ssa, platform, &out_name, &out_ty,
        )?,
        "triangular_solve" => lapack::lower_triangular_solve_eqn(
            eqn, &invars, &outvars, env, body, next_ssa, platform, &out_name, &out_ty,
        )?,
        _ => return Ok(None),
    };
    Ok(Some(line))
}
