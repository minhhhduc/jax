use super::*;

pub(super) fn lower(
    eqn: &JaxprEqn,
    name: &String,
    invars: &[Atom],
    _outvars: &[Var],
    env: &mut Vec<(Var, String)>,
    body: &mut Vec<String>,
    next_ssa: &mut usize,
    _platform: LoweringPlatform,
    out_name: &str,
    out_ty: &str,
) -> Result<Option<String>, CoreIrError> {
    let line = match name.as_str() {
        "argmax" | "argmin" => {
            if invars.len() != 1 {
                return Err(value_error(format!("{name} expects 1 operand")));
            }
            let (arg, aty) = resolve_atom(&invars[0], env, body, next_ssa)?;
            let axes = extract_int_list(eqn, "axes")?;
            let (_, elem_ty) = parse_tensor_type(&aty)?;
            let (_, idx_elem_ty) = parse_tensor_type(&out_ty)?;
            let cmp_dir = if name == "argmax" { "GT" } else { "LT" };
            let value_cmp_type = match elem_ty {
                "f16" | "bf16" | "f32" | "f64" => "FLOAT",
                "i1" | "ui8" | "ui16" | "ui32" | "ui64" => "UNSIGNED",
                _ => "SIGNED",
            };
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
                "    {idx_name} = stablehlo.iota dim = {axis} : {idx_tensor_ty}\n    {val_init} = stablehlo.constant dense<{init_val}> : {scalar_val_ty}\n    {idx_init} = stablehlo.constant dense<0> : {scalar_idx_ty}\n    {val_result}, {out_name} = \"stablehlo.reduce\"({arg}, {idx_name}, {val_init}, {idx_init}) ({{\n    ^bb0(%arg_v0: {scalar_val_ty}, %arg_i0: {scalar_idx_ty}, %arg_v1: {scalar_val_ty}, %arg_i1: {scalar_idx_ty}):\n      %cmp = stablehlo.compare {cmp_dir}, %arg_v0, %arg_v1, {value_cmp_type} : ({scalar_val_ty}, {scalar_val_ty}) -> tensor<i1>\n      %is_nan = stablehlo.compare NE, %arg_v0, %arg_v0, {value_cmp_type} : ({scalar_val_ty}, {scalar_val_ty}) -> tensor<i1>\n      %take_val = stablehlo.or %cmp, %is_nan : tensor<i1>\n      %eq = stablehlo.compare EQ, %arg_v0, %arg_v1, {value_cmp_type} : ({scalar_val_ty}, {scalar_val_ty}) -> tensor<i1>\n      %lt_i = stablehlo.compare LT, %arg_i0, %arg_i1, SIGNED : ({scalar_idx_ty}, {scalar_idx_ty}) -> tensor<i1>\n      %tie = stablehlo.and %eq, %lt_i : tensor<i1>\n      %take_idx = stablehlo.or %take_val, %tie : tensor<i1>\n      %rv = stablehlo.select %take_val, %arg_v0, %arg_v1 : tensor<i1>, {scalar_val_ty}\n      %ri = stablehlo.select %take_idx, %arg_i0, %arg_i1 : tensor<i1>, {scalar_idx_ty}\n      stablehlo.return %rv, %ri : {scalar_val_ty}, {scalar_idx_ty}\n    }}) {{dimensions = {axes_str}}} : ({aty}, {idx_tensor_ty}, {scalar_val_ty}, {scalar_idx_ty}) -> ({val_out_ty}, {out_ty})"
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
        "with_memory_space_constraint" => {
            if invars.len() != 1 {
                return Err(value_error(
                    "with_memory_space_constraint expects 1 operand",
                ));
            }
            let (arg, aty) = resolve_atom(&invars[0], env, body, next_ssa)?;
            format!("    {out_name} = stablehlo.convert {arg} : ({aty}) -> {out_ty}")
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
                let slice_sizes_str = slice_sizes
                    .iter()
                    .map(|v| v.to_string())
                    .collect::<Vec<_>>()
                    .join(", ");
                let mode =
                    extract_string(eqn, "mode").unwrap_or_else(|_| "promise_in_bounds".to_owned());
                if mode == "fill" || mode == "drop" {
                    let (op_dims, _) = parse_tensor_type(&oty)?;
                    let (idx_dims, idx_elem) = parse_tensor_type(&ity)?;
                    let (out_dims, out_elem) = parse_tensor_type(out_ty)?;
                    let ubs: Vec<i64> = dims[2]
                        .iter()
                        .map(|&d| {
                            let di = d as usize;
                            op_dims[di] as i64 - slice_sizes[di]
                        })
                        .collect();
                    let k = dims[2].len();
                    let vec_ty = format!("tensor<{k}x{idx_elem}>");
                    let ub_vec = fresh_ssa(next_ssa);
                    body.push(format!(
                        "    {ub_vec} = stablehlo.constant dense<[{}]> : {vec_ty}",
                        list(&ubs)
                    ));
                    let ub_bcast = fresh_ssa(next_ssa);
                    body.push(format!(
                        "    {ub_bcast} = stablehlo.broadcast_in_dim {ub_vec}, dims = [{index_vector_dim}] : ({vec_ty}) -> {ity}"
                    ));
                    let zero_i = fresh_ssa(next_ssa);
                    body.push(format!(
                        "    {zero_i} = stablehlo.constant dense<0> : {ity}"
                    ));
                    let idx_bool_ty = if idx_dims.is_empty() {
                        "tensor<i1>".to_owned()
                    } else {
                        format!(
                            "tensor<{}xi1>",
                            idx_dims
                                .iter()
                                .map(ToString::to_string)
                                .collect::<Vec<_>>()
                                .join("x")
                        )
                    };
                    let ge_zero = fresh_ssa(next_ssa);
                    let le_ub = fresh_ssa(next_ssa);
                    let in_bounds = fresh_ssa(next_ssa);
                    body.push(format!(
                        "    {ge_zero} = stablehlo.compare GE, {indices}, {zero_i}, SIGNED : ({ity}, {ity}) -> {idx_bool_ty}"
                    ));
                    body.push(format!(
                        "    {le_ub} = stablehlo.compare LE, {indices}, {ub_bcast}, SIGNED : ({ity}, {ity}) -> {idx_bool_ty}"
                    ));
                    body.push(format!(
                        "    {in_bounds} = stablehlo.and {ge_zero}, {le_ub} : {idx_bool_ty}"
                    ));
                    let true_init = fresh_ssa(next_ssa);
                    body.push(format!(
                        "    {true_init} = stablehlo.constant dense<true> : tensor<i1>"
                    ));
                    let batch_dims = &idx_dims[..index_vector_dim];
                    let mask_ty = if batch_dims.is_empty() {
                        "tensor<i1>".to_owned()
                    } else {
                        format!(
                            "tensor<{}xi1>",
                            batch_dims
                                .iter()
                                .map(ToString::to_string)
                                .collect::<Vec<_>>()
                                .join("x")
                        )
                    };
                    let mask = fresh_ssa(next_ssa);
                    body.push(format!(
                        "    {mask} = \"stablehlo.reduce\"({in_bounds}, {true_init}) ({{\n      ^bb0(%gm_a: tensor<i1>, %gm_b: tensor<i1>):\n        %gm_o = stablehlo.and %gm_a, %gm_b : tensor<i1>\n        stablehlo.return %gm_o : tensor<i1>\n    }}) {{dimensions = array<i64: {index_vector_dim}>}} : ({idx_bool_ty}, tensor<i1>) -> {mask_ty}"
                    ));
                    let batch_dims_in_out: Vec<i64> = (0..out_dims.len() as i64)
                        .filter(|d| !dims[0].contains(d))
                        .collect();
                    let out_bool_ty = if out_dims.is_empty() {
                        "tensor<i1>".to_owned()
                    } else {
                        format!(
                            "tensor<{}xi1>",
                            out_dims
                                .iter()
                                .map(ToString::to_string)
                                .collect::<Vec<_>>()
                                .join("x")
                        )
                    };
                    let mask_bcast = fresh_ssa(next_ssa);
                    body.push(format!(
                        "    {mask_bcast} = stablehlo.broadcast_in_dim {mask}, dims = [{}] : ({mask_ty}) -> {out_bool_ty}",
                        list(&batch_dims_in_out)
                    ));
                    let gathered = fresh_ssa(next_ssa);
                    body.push(format!(
                        "    {gathered} = \"stablehlo.gather\"({operand}, {indices}) {{dimension_numbers = #stablehlo.gather<offset_dims = [{}], collapsed_slice_dims = [{}], start_index_map = [{}], index_vector_dim = {index_vector_dim}>, slice_sizes = array<i64: {slice_sizes_str}>}} : ({oty}, {ity}) -> {out_ty}",
                        list(&dims[0]),
                        list(&dims[1]),
                        list(&dims[2]),
                    ));
                    let zero_lit = if matches!(out_elem, "f16" | "bf16" | "f32" | "f64") {
                        "0.0"
                    } else if out_elem == "i1" {
                        "false"
                    } else {
                        "0"
                    };
                    let fill_val = fresh_ssa(next_ssa);
                    body.push(format!(
                        "    {fill_val} = stablehlo.constant dense<{zero_lit}> : {out_ty}"
                    ));
                    format!(
                        "    {out_name} = stablehlo.select {mask_bcast}, {gathered}, {fill_val} : {out_bool_ty}, {out_ty}"
                    )
                } else {
                    format!(
                        "    {out_name} = \"stablehlo.gather\"({operand}, {indices}) {{dimension_numbers = #stablehlo.gather<offset_dims = [{}], collapsed_slice_dims = [{}], start_index_map = [{}], index_vector_dim = {index_vector_dim}>, slice_sizes = array<i64: {slice_sizes_str}>}} : ({oty}, {ity}) -> {out_ty}",
                        list(&dims[0]),
                        list(&dims[1]),
                        list(&dims[2]),
                    )
                }
            } else {
                let (updates, uty) = resolve_atom(&invars[2], env, body, next_ssa)?;
                let element = parse_tensor_type(&oty)?.1;
                let update_kind = extract_string(eqn, "update_kind").unwrap_or_else(|_| "update".to_string());
                let mode =
                    extract_string(eqn, "mode").unwrap_or_else(|_| "promise_in_bounds".to_owned());
                let scatter_indices = if mode == "clip" {
                    let (op_dims, _) = parse_tensor_type(&oty)?;
                    let (upd_dims, _) = parse_tensor_type(&uty)?;
                    let (_, idx_elem) = parse_tensor_type(&ity)?;
                    let ubs: Vec<i64> = dims[2]
                        .iter()
                        .map(|&d| {
                            let di = d as usize;
                            let window_size = if dims[1].contains(&d) {
                                1i64
                            } else {
                                let non_inserted_pos = (0..d)
                                    .filter(|p| !dims[1].contains(p))
                                    .count();
                                let upd_dim = dims[0][non_inserted_pos] as usize;
                                upd_dims[upd_dim] as i64
                            };
                            (op_dims[di] as i64 - window_size).max(0)
                        })
                        .collect();
                    let k = dims[2].len();
                    let vec_ty = format!("tensor<{k}x{idx_elem}>");
                    let ub_vec = fresh_ssa(next_ssa);
                    body.push(format!(
                        "    {ub_vec} = stablehlo.constant dense<[{}]> : {vec_ty}",
                        list(&ubs)
                    ));
                    let ub_bcast = fresh_ssa(next_ssa);
                    body.push(format!(
                        "    {ub_bcast} = stablehlo.broadcast_in_dim {ub_vec}, dims = [{index_vector_dim}] : ({vec_ty}) -> {ity}"
                    ));
                    let zero_i = fresh_ssa(next_ssa);
                    body.push(format!(
                        "    {zero_i} = stablehlo.constant dense<0> : {ity}"
                    ));
                    let clamped = fresh_ssa(next_ssa);
                    body.push(format!(
                        "    {clamped} = stablehlo.clamp {zero_i}, {indices}, {ub_bcast} : {ity}"
                    ));
                    clamped
                } else {
                    indices
                };
                let combine_body = match update_kind.as_str() {
                    "update" => format!("\"stablehlo.return\"(%sc_b) : (tensor<{element}>) -> ()"),
                    "add" => format!(
                        "%sc_out = stablehlo.add %sc_a, %sc_b : tensor<{element}>\n        \"stablehlo.return\"(%sc_out) : (tensor<{element}>) -> ()"
                    ),
                    "mul" => format!(
                        "%sc_out = stablehlo.multiply %sc_a, %sc_b : tensor<{element}>\n        \"stablehlo.return\"(%sc_out) : (tensor<{element}>) -> ()"
                    ),
                    other => {
                        return Err(value_error(format!(
                            "scatter with update_kind {other:?} is not lowered"
                        )));
                    }
                };
                // StableHLO scatter carries a region that combines the current value with the
                // update; plain `.at[...].set(...)` is the identity on the update.
                format!(
                    "    {out_name} = \"stablehlo.scatter\"({operand}, {scatter_indices}, {updates}) ({{\n      ^bb0(%sc_a: tensor<{element}>, %sc_b: tensor<{element}>):\n        {combine_body}\n    }}) {{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [{}], inserted_window_dims = [{}], scatter_dims_to_operand_dims = [{}], index_vector_dim = {index_vector_dim}>}} : ({oty}, {ity}, {uty}) -> {out_ty}",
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
        "dynamic_slice" => {
            if invars.len() < 2 {
                return Err(value_error("dynamic_slice expects an operand and start indices"));
            }
            let (operand, oty) = resolve_atom(&invars[0], env, body, next_ssa)?;
            let slice_sizes = extract_int_list(eqn, "slice_sizes")?;
            if slice_sizes.len() != invars.len() - 1 {
                return Err(value_error(
                    "dynamic_slice start_indices length must match slice_sizes length",
                ));
            }
            let mut starts = Vec::with_capacity(invars.len() - 1);
            let mut start_tys = Vec::with_capacity(invars.len() - 1);
            for invar in &invars[1..] {
                let (s, sty) = resolve_atom(invar, env, body, next_ssa)?;
                starts.push(s);
                start_tys.push(sty);
            }
            let sizes_str = format!(
                "[{}]",
                slice_sizes
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            format!(
                "    {out_name} = stablehlo.dynamic_slice {operand}, {}, sizes = {sizes_str} : ({oty}, {}) -> {out_ty}",
                starts.join(", "),
                start_tys.join(", "),
            )
        }
        "dynamic_update_slice" => {
            if invars.len() < 3 {
                return Err(value_error(
                    "dynamic_update_slice expects operand, update, and start indices",
                ));
            }
            let (operand, oty) = resolve_atom(&invars[0], env, body, next_ssa)?;
            let (update, uty) = resolve_atom(&invars[1], env, body, next_ssa)?;
            let mut starts = Vec::with_capacity(invars.len() - 2);
            let mut start_tys = Vec::with_capacity(invars.len() - 2);
            for invar in &invars[2..] {
                let (s, sty) = resolve_atom(invar, env, body, next_ssa)?;
                starts.push(s);
                start_tys.push(sty);
            }
            format!(
                "    {out_name} = stablehlo.dynamic_update_slice {operand}, {update}, {} : ({oty}, {uty}, {}) -> {out_ty}",
                starts.join(", "),
                start_tys.join(", "),
            )
        }
        "exp2" => {
            if invars.len() != 1 {
                return Err(value_error("exp2 expects 1 operand"));
            }
            let (arg, aty) = resolve_atom(&invars[0], env, body, next_ssa)?;
            let (shape, elem_ty) = parse_tensor_type(&aty)?;
            let constant = if elem_ty.starts_with("complex") {
                let scalar =
                    super::elementwise::emit_complex_scalar(body, next_ssa, &elem_ty, "0.6931471805599453", "0.0");
                let scalar_ty = format!("tensor<{elem_ty}>");
                let (broadcast, _) =
                    emit_broadcast_if_needed(scalar, &scalar_ty, &shape, body, next_ssa)?;
                broadcast
            } else {
                let name = format!("%v{}", *next_ssa);
                *next_ssa += 1;
                body.push(format!(
                    "    {name} = stablehlo.constant dense<0.6931471805599453> : {aty}"
                ));
                name
            };
            let scaled = format!("%v{}", *next_ssa);
            *next_ssa += 1;
            format!(
                "    {scaled} = stablehlo.multiply {arg}, {constant} : {aty}\n    {out_name} = stablehlo.exponential {scaled} : {out_ty}"
            )
        }
        "log2" => {
            if invars.len() != 1 {
                return Err(value_error("log2 expects 1 operand"));
            }
            let (arg, aty) = resolve_atom(&invars[0], env, body, next_ssa)?;
            let (shape, elem_ty) = parse_tensor_type(&aty)?;
            let constant = if elem_ty.starts_with("complex") {
                let scalar =
                    super::elementwise::emit_complex_scalar(body, next_ssa, &elem_ty, "0.6931471805599453", "0.0");
                let scalar_ty = format!("tensor<{elem_ty}>");
                let (broadcast, _) =
                    emit_broadcast_if_needed(scalar, &scalar_ty, &shape, body, next_ssa)?;
                broadcast
            } else {
                let name = format!("%v{}", *next_ssa);
                *next_ssa += 1;
                body.push(format!(
                    "    {name} = stablehlo.constant dense<0.6931471805599453> : {aty}"
                ));
                name
            };
            let logged = format!("%v{}", *next_ssa);
            *next_ssa += 1;
            format!(
                "    {logged} = stablehlo.log {arg} : {aty}\n    {out_name} = stablehlo.divide {logged}, {constant} : {out_ty}"
            )
        }
        "name" => {
            if invars.len() != 1 {
                return Err(value_error("name expects 1 operand"));
            }
            let (src, _) = resolve_atom(&invars[0], env, body, next_ssa)?;
            format!("    {out_name} = stablehlo.optimization_barrier {src} : {out_ty}")
        }
        _ => return Ok(None),
    };
    Ok(Some(line))
}
