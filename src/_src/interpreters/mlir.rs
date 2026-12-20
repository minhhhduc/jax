//! Textual StableHLO lowering for JAX `Jaxpr` programs
//! (upstream `jax/_src/interpreters/mlir.py`).
//!
//! Produces valid textual StableHLO MLIR modules suitable for passing directly
//! to PJRT's `PJRT_Client_Compile` with format `"mlir"`. Primitives and literal
//! kinds without a lowering rule return an explicit `NotImplementedError`.

use std::any::Any;

use num_bigint::BigInt;

use crate::_src::core::{
    AbstractValueRef, Atom, CoreIrError, Jaxpr, JaxprEqn, SourceError, SourceErrorClass, Var,
};
use crate::_src::dtypes::DType;

fn not_implemented(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::NotImplementedError,
        message,
    ))
}

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

/// Convert a JAX [`DType`] to its StableHLO MLIR element type spelling.
pub fn dtype_to_ir_type(dtype: DType) -> Result<&'static str, CoreIrError> {
    Ok(match dtype {
        DType::Bool => "i1",
        DType::Int4 => "i4",
        DType::Int8 => "i8",
        DType::Int16 => "i16",
        DType::Int32 => "i32",
        DType::Int64 => "i64",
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

fn resolve_atom(atom: &Atom, env: &[(Var, String)]) -> Result<(String, String), CoreIrError> {
    let ty = aval_to_ir_type(&atom.aval())?;
    match atom {
        Atom::Var(var) => {
            let name = lookup_var(env, var)
                .ok_or_else(|| value_error("mlir lowering: unbound variable in Jaxpr equation"))?;
            Ok((name, ty))
        }
        Atom::Literal(_) => Err(not_implemented(
            "mlir lowering: literal constants are not yet implemented",
        )),
    }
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

fn emit_unary_same_type(op: &str, out: &str, arg: &str, ty: &str) -> String {
    format!("    {out} = stablehlo.{op} {arg} : {ty}")
}

fn emit_eqn(
    eqn: &JaxprEqn,
    env: &mut Vec<(Var, String)>,
    next_ssa: &mut usize,
) -> Result<String, CoreIrError> {
    let name = eqn.primitive().name().map_err(CoreIrError::Source)?;
    let invars = eqn.invars().read().expect("invars lock poisoned").clone();
    let outvars = eqn.outvars().read().expect("outvars lock poisoned").clone();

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
        "add" | "sub" | "mul" | "maximum" | "minimum" | "pow" | "and" | "or" | "xor" => {
            if invars.len() != 2 {
                return Err(value_error(format!("{name} expects 2 operands")));
            }
            let (lhs, lty) = resolve_atom(&invars[0], env)?;
            let (rhs, _) = resolve_atom(&invars[1], env)?;
            let op = match name.as_str() {
                "mul" => "multiply",
                "sub" => "subtract",
                "div" => "divide",
                "pow" => "power",
                other => other,
            };
            emit_binary_same_type(op, &out_name, &lhs, &rhs, &lty)
        }
        "div" => {
            if invars.len() != 2 {
                return Err(value_error("div expects 2 operands"));
            }
            let (lhs, lty) = resolve_atom(&invars[0], env)?;
            let (rhs, _) = resolve_atom(&invars[1], env)?;
            emit_binary_same_type("divide", &out_name, &lhs, &rhs, &lty)
        }
        "neg" | "abs" | "exp" | "log" | "sqrt" | "sin" | "cos" | "tanh" | "rsqrt" | "ceil"
        | "floor" | "sign" | "not" => {
            if invars.len() != 1 {
                return Err(value_error(format!("{name} expects 1 operand")));
            }
            let (arg, aty) = resolve_atom(&invars[0], env)?;
            let op = match name.as_str() {
                "neg" => "negate",
                "exp" => "exponential",
                "sin" => "sine",
                "cos" => "cosine",
                other => other,
            };
            emit_unary_same_type(op, &out_name, &arg, &aty)
        }
        "eq" | "ne" | "lt" | "le" | "gt" | "ge" => {
            if invars.len() != 2 {
                return Err(value_error(format!("{name} expects 2 operands")));
            }
            let (lhs, lty) = resolve_atom(&invars[0], env)?;
            let (rhs, _) = resolve_atom(&invars[1], env)?;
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
            if invars.len() != 3 {
                return Err(value_error("select_n expects 3 operands"));
            }
            let (pred, pty) = resolve_atom(&invars[0], env)?;
            let (on_false, fty) = resolve_atom(&invars[1], env)?;
            let (on_true, tty) = resolve_atom(&invars[2], env)?;
            format!("    {out_name} = stablehlo.select {pred}, {on_true}, {on_false} : {pty}, {tty} -> {fty}")
        }
        "clamp" => {
            if invars.len() != 3 {
                return Err(value_error("clamp expects 3 operands (min, x, max)"));
            }
            let (min_v, _) = resolve_atom(&invars[0], env)?;
            let (x_v, xty) = resolve_atom(&invars[1], env)?;
            let (max_v, _) = resolve_atom(&invars[2], env)?;
            format!("    {out_name} = stablehlo.clamp {min_v}, {x_v}, {max_v} : {xty}")
        }
        "convert_element_type" => {
            if invars.len() != 1 {
                return Err(value_error("convert_element_type expects 1 operand"));
            }
            let (arg, aty) = resolve_atom(&invars[0], env)?;
            format!("    {out_name} = stablehlo.convert {arg} : ({aty}) -> {out_ty}")
        }
        "reshape" => {
            if invars.len() != 1 {
                return Err(value_error("reshape expects 1 operand"));
            }
            let (arg, aty) = resolve_atom(&invars[0], env)?;
            format!("    {out_name} = stablehlo.reshape {arg} : ({aty}) -> {out_ty}")
        }
        "transpose" => {
            if invars.len() != 1 {
                return Err(value_error("transpose expects 1 operand"));
            }
            let (arg, aty) = resolve_atom(&invars[0], env)?;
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
            let (arg, aty) = resolve_atom(&invars[0], env)?;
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
        "dot_general" => {
            if invars.len() != 2 {
                return Err(value_error("dot_general expects 2 operands"));
            }
            let (lhs, lty) = resolve_atom(&invars[0], env)?;
            let (rhs, rty) = resolve_atom(&invars[1], env)?;
            format!("    {out_name} = stablehlo.dot {lhs}, {rhs} : ({lty}, {rty}) -> {out_ty}")
        }
        "iota" => {
            if !invars.is_empty() {
                return Err(value_error("iota expects 0 operands"));
            }
            let dim = extract_int(eqn, "dimension")?;
            format!("    {out_name} = stablehlo.iota dim = {dim} : {out_ty}")
        }
        other => {
            return Err(not_implemented(format!(
                "mlir lowering: primitive '{other}' is not yet implemented"
            )));
        }
    };

    env.push((outvars[0].clone(), out_name));
    Ok(line)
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
    Err(value_error(format!(
        "mlir lowering: parameter '{key}' must be an integer sequence"
    )))
}

/// Lower a [`Jaxpr`] to a textual StableHLO MLIR module string.
pub fn lower_jaxpr_to_stablehlo(module_name: &str, jaxpr: &Jaxpr) -> Result<String, CoreIrError> {
    if module_name.is_empty() {
        return Err(value_error("StableHLO module name must not be empty"));
    }
    let mut env: Vec<(Var, String)> = Vec::new();
    let mut args: Vec<String> = Vec::new();
    let mut next_arg = 0usize;

    let constvars = jaxpr
        .constvars()
        .read()
        .expect("constvars lock poisoned")
        .clone();
    let invars = jaxpr.invars().read().expect("invars lock poisoned").clone();
    for var in constvars.into_iter().chain(invars) {
        let ty = aval_to_ir_type(&var.aval())?;
        let name = format!("%arg{next_arg}");
        next_arg += 1;
        env.push((var, name.clone()));
        args.push(format!("{name}: {ty}"));
    }

    let mut body: Vec<String> = Vec::new();
    let mut next_ssa = 0usize;
    let eqns = jaxpr.eqns().read().expect("eqns lock poisoned").clone();
    for eqn in eqns {
        body.push(emit_eqn(&eqn, &mut env, &mut next_ssa)?);
    }

    let mut ret_vals: Vec<String> = Vec::new();
    let mut ret_tys: Vec<String> = Vec::new();
    let outvars = jaxpr
        .outvars()
        .read()
        .expect("outvars lock poisoned")
        .clone();
    for atom in outvars {
        let (name, ty) = resolve_atom(&atom, &env)?;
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
    Ok(lines.join("\n"))
}
