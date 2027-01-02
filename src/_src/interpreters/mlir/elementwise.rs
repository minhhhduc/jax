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
        "add"
        | "sub"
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
            let (_, elem_ty) = parse_tensor_type(&lty)?;
            if elem_ty == "i1" {
                let op = match name.as_str() {
                    "add" | "max" => "or",
                    "mul" | "min" => "and",
                    _ => "",
                };
                if !op.is_empty() {
                    return Ok(Some(format!(
                        "    {out_name} = stablehlo.{op} {lhs}, {rhs} : {lty}"
                    )));
                }
            }
            if name == "pow"
                && matches!(
                    elem_ty,
                    "i8" | "i16" | "i32" | "i64" | "ui8" | "ui16" | "ui32" | "ui64"
                )
            {
                let mask = fresh_ssa(next_ssa);
                body.push(format!(
                    "    {mask} = stablehlo.constant dense<63> : {lty}"
                ));
                let masked = fresh_ssa(next_ssa);
                body.push(format!(
                    "    {masked} = stablehlo.and {rhs}, {mask} : {lty}"
                ));
                return Ok(Some(format!(
                    "    {out_name} = stablehlo.power {lhs}, {masked} : {lty}"
                )));
            }
            let op = match name.as_str() {
                "mul" => "multiply",
                "sub" => "subtract",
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
                emit_chlo_binary("next_after", &out_name, &lhs, &rhs, &lty)
            } else if elem_ty.starts_with("complex") && matches!(op, "maximum" | "minimum") {
                let cmp = if op == "maximum" { "GT" } else { "LT" };
                emit_complex_minmax(cmp, &lhs, &rhs, &lty, out_name, next_ssa, "    ")?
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
            let scalar_ty = format!("tensor<{elem_ty}>");
            let zero_name = if elem_ty.starts_with("complex") {
                emit_complex_scalar(body, next_ssa, &elem_ty, "0.0", "0.0")
            } else {
                let floating = matches!(elem_ty, "f16" | "bf16" | "f32" | "f64");
                let zero_lit = if floating { "0.0" } else { "0" };
                let name = fresh_ssa(next_ssa);
                body.push(format!(
                    "    {name} = stablehlo.constant dense<{zero_lit}> : {scalar_ty}"
                ));
                name
            };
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
            let one_name = if elem_ty.starts_with("complex") {
                emit_complex_scalar(body, next_ssa, &elem_ty, "1.0", "0.0")
            } else {
                let name = fresh_ssa(next_ssa);
                body.push(format!(
                    "    {name} = stablehlo.constant dense<1.0> : {scalar_ty}"
                ));
                name
            };
            let (one_bcast, _) =
                emit_broadcast_if_needed(one_name, &scalar_ty, &shape, body, next_ssa)?;
            format!("    {out_name} = stablehlo.divide {one_bcast}, {arg} : {aty}")
        }
        "neg"
        | "abs"
        | "exp"
        // `jax/_src/lax/lax.py:_exp2_lower`: with the pinned jaxlib
        // (`xla_version >= 80`, not forward-compat) the source lowers `exp2_p`
        // through `hlo.exp2`, not the `exponential(multiply(log 2, x))` fallback.
        | "exp2"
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
        | "bitwise_not"
        | "cbrt"
        | "cosh"
        | "expm1"
        | "log1p"
        | "logistic"
        | "population_count"
        | "erf"
        | "erfc"
        | "erf_inv"
        | "lgamma"
        | "digamma"
        | "bessel_i1e"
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
            let (shape, elem_ty) = parse_tensor_type(&aty)?;
            let floating_elem = matches!(elem_ty, "f16" | "bf16" | "f32" | "f64");
            if matches!(name.as_str(), "ceil" | "floor") && !floating_elem {
                return Ok(Some(format!(
                    "    {out_name} = stablehlo.convert {arg} : ({aty}) -> {out_ty}"
                )));
            }
            if name == "abs" && (elem_ty == "i1" || elem_ty.starts_with("ui")) {
                return Ok(Some(format!(
                    "    {out_name} = stablehlo.convert {arg} : ({aty}) -> {out_ty}"
                )));
            }
            if name == "sign" && elem_ty.starts_with("ui") {
                let scalar_ty = format!("tensor<{elem_ty}>");
                let zero_name = fresh_ssa(next_ssa);
                body.push(format!(
                    "    {zero_name} = stablehlo.constant dense<0> : {scalar_ty}"
                ));
                let (zero_bcast, _) =
                    emit_broadcast_if_needed(zero_name, &scalar_ty, &shape, body, next_ssa)?;
                let one_name = fresh_ssa(next_ssa);
                body.push(format!(
                    "    {one_name} = stablehlo.constant dense<1> : {scalar_ty}"
                ));
                let (one_bcast, _) =
                    emit_broadcast_if_needed(one_name, &scalar_ty, &shape, body, next_ssa)?;
                let pred_ty = out_ty.replacen(elem_ty, "i1", 1);
                let cmp_name = fresh_ssa(next_ssa);
                body.push(format!(
                    "    {cmp_name} = stablehlo.compare NE, {arg}, {zero_bcast}, UNSIGNED : ({aty}, {aty}) -> {pred_ty}"
                ));
                return Ok(Some(format!(
                    "    {out_name} = stablehlo.select {cmp_name}, {one_bcast}, {zero_bcast} : {pred_ty}, {out_ty}"
                )));
            }
            let complex_abs_line = if name == "abs" {
                let (shape, elem) = parse_tensor_type(&aty)?;
                if elem.starts_with("complex") {
                    let real_elem = if elem == "complex<f32>" { "f32" } else { "f64" };
                    let real_ty = format_tensor_type(&shape, real_elem);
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
                    "bitwise_not" => "not",
                    "exp" => "exponential",
                    "sin" => "sine",
                    "cos" => "cosine",
                    "expm1" => "exponential_minus_one",
                    "log1p" => "log_plus_one",
                    "population_count" => "popcnt",
                    "erf" | "erfc" | "erf_inv" | "lgamma" | "digamma" | "bessel_i1e" | "acos" | "acosh"
                    | "asin" | "asinh" | "atan" | "atanh" | "cosh" | "sinh" => name.as_str(),
                    other => other,
                };
                if matches!(
                    name.as_str(),
                    "erf" | "erfc" | "erf_inv" | "lgamma" | "digamma" | "bessel_i1e" | "acos" | "acosh"
                        | "asin" | "asinh" | "atan" | "atanh" | "cosh" | "sinh"
                ) {
                    emit_chlo_unary(op, &out_name, &arg, &aty)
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
            let (shape, elem) = parse_tensor_type(&aty)?;
            let floating = matches!(elem, "f16" | "bf16" | "f32" | "f64");
            let power = extract_int(eqn, "y")?;
            if power == 0 {
                if elem.starts_with("complex") {
                    let scalar = emit_complex_scalar(body, next_ssa, &elem, "1.0", "0.0");
                    let scalar_ty = format!("tensor<{elem}>");
                    let (broadcast, _) =
                        emit_broadcast_if_needed(scalar, &scalar_ty, &shape, body, next_ssa)?;
                    format!("    {out_name} = stablehlo.convert {broadcast} : ({aty}) -> {out_ty}")
                } else {
                    let one = if floating { "1.0" } else { "1" };
                    format!("    {out_name} = stablehlo.constant dense<{one}> : {aty}")
                }
            } else if power == 1 {
                format!("    {out_name} = stablehlo.convert {arg} : ({aty}) -> {out_ty}")
            } else if power < 0 {
                if !floating && !elem.starts_with("complex") {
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
                let one_name = if elem.starts_with("complex") {
                    let scalar = emit_complex_scalar(body, next_ssa, &elem, "1.0", "0.0");
                    let scalar_ty = format!("tensor<{elem}>");
                    let (broadcast, _) =
                        emit_broadcast_if_needed(scalar, &scalar_ty, &shape, body, next_ssa)?;
                    broadcast
                } else {
                    let name = fresh_ssa(next_ssa);
                    body.push(format!(
                        "    {name} = stablehlo.constant dense<1.0> : {aty}"
                    ));
                    name
                };
                lines.push(format!(
                    "    {out_name} = stablehlo.divide {one_name}, {current} : {aty}"
                ));
                lines.join("\n")
            } else {
                let mut current = arg.clone();
                let mut lines = Vec::new();
                for index in 1..power {
                    let next = if index == power - 1 {
                        out_name.to_owned()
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
            emit_chlo_unary("sinh", &out_name, &arg, &aty)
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
            let (_, elem_ty) = parse_tensor_type(&aty)?;
            if !matches!(elem_ty, "f16" | "bf16" | "f32" | "f64") {
                format!("    {out_name} = stablehlo.convert {arg} : ({aty}) -> {out_ty}")
            } else {
                let op = if extract_int(eqn, "rounding_method").ok() == Some(1) {
                    "round_nearest_even"
                } else {
                    "round_nearest_afz"
                };
                emit_unary_same_type(op, &out_name, &arg, &aty)
            }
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
                    let (which, pty) = if wshape.is_empty() || wshape == target {
                        (which, pty)
                    } else {
                        emit_broadcast_if_needed(which, &pty, &target, body, next_ssa)?
                    };
                    format!(
                        "    {out_name} = stablehlo.select {which}, {on_true}, {on_false} : {pty}, {tty}"
                    )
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
                    return Ok(Some(String::new()));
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
        _ => return Ok(None),
    };
    Ok(Some(line))
}

/// Emit a scalar complex constant and return its SSA name.
pub(super) fn emit_complex_scalar(
    body: &mut Vec<String>,
    next_ssa: &mut usize,
    elem_ty: &str,
    real: &str,
    imag: &str,
) -> String {
    let component = if elem_ty == "complex<f32>" { "f32" } else { "f64" };
    let component_ty = format!("tensor<{component}>");
    let real_name = fresh_ssa(next_ssa);
    body.push(format!(
        "    {real_name} = stablehlo.constant dense<{real}> : {component_ty}"
    ));
    let imag_name = fresh_ssa(next_ssa);
    body.push(format!(
        "    {imag_name} = stablehlo.constant dense<{imag}> : {component_ty}"
    ));
    let complex_name = fresh_ssa(next_ssa);
    body.push(format!(
        "    {complex_name} = stablehlo.complex {real_name}, {imag_name} : ({component_ty}, {component_ty}) -> tensor<{elem_ty}>"
    ));
    complex_name
}
