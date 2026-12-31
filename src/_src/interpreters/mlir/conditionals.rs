use crate::_src::core::{Atom, CoreIrError, Jaxpr, JaxprEqn, Var};

use super::{
    aval_to_ir_type, block_signature, extract_int, format_tensor_type, indent_lines, lower_region,
    parse_tensor_type, resolve_atom, tuple_signature, value_error, LoweringPlatform,
};

/// Lower `lax.switch` (`cond_p` with more than two branches) to `stablehlo.case`.
pub(super) fn lower_case(
    branches: &[Jaxpr],
    which: &str,
    which_ty: &str,
    branch_operands: &[(String, String)],
    outer_env: &[(Var, String)],
    out_types: &[String],
    out_names: &[String],
    next_ssa: &mut usize,
    platform: LoweringPlatform,
) -> Result<String, CoreIrError> {
    if branches.is_empty() {
        return Err(value_error("cond requires at least one branch"));
    }
    let sig = tuple_signature(out_types);
    let mut regions = Vec::with_capacity(branches.len());
    for branch in branches {
        let mut region_lines = Vec::new();
        let results = lower_region(
            branch,
            branch_operands,
            outer_env,
            &mut region_lines,
            next_ssa,
            platform,
        )?;
        let result_sig = format!(
            "({})",
            results
                .iter()
                .map(|(_, ty)| ty.clone())
                .collect::<Vec<_>>()
                .join(", ")
        );
        regions.push(format!(
            "{{\n      ^bb0:\n{}\n      \"stablehlo.return\"({}) : {result_sig} -> ()\n    }}",
            indent_lines(&region_lines),
            results
                .iter()
                .map(|(name, _)| name.as_str())
                .collect::<Vec<_>>()
                .join(", "),
        ));
    }
    Ok(format!(
        "    {} = \"stablehlo.case\"({which}) ({}) : ({which_ty}) -> {sig}",
        out_names.join(", "),
        regions.join(", "),
    ))
}

/// Lower `cond` (two-branch `if`) and `while` to StableHLO.
pub(super) fn lower_cond_or_while(
    eqn: &JaxprEqn,
    name: &str,
    invars: &[Atom],
    outvars: &[Var],
    env: &mut Vec<(Var, String)>,
    body: &mut Vec<String>,
    next_ssa: &mut usize,
    platform: LoweringPlatform,
) -> Result<(), CoreIrError> {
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
        let branches =
            crate::_src::lax::lax::read_branches(&eqn.params()).map_err(CoreIrError::Source)?;
        let (which, which_ty) = operands
            .first()
            .cloned()
            .ok_or_else(|| value_error("cond requires a branch index"))?;
        let branch_operands = &operands[1..];
        if branches.len() != 2 {
            let case_line = lower_case(
                &branches,
                &which,
                &which_ty,
                branch_operands,
                env,
                &out_types,
                &out_names,
                next_ssa,
                platform,
            )?;
            body.push(case_line);
            for (var, name) in outvars.iter().cloned().zip(out_names.iter().cloned()) {
                env.push((var, name));
            }
            return Ok(());
        }
        let (which_shape, _) = parse_tensor_type(&which_ty)?;
        let pred_ty = format_tensor_type(&which_shape, "i1");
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
        let cond_state_args: Vec<(String, String)> = operands
            .iter()
            .map(|(_, ty)| {
                let name = format!("%w{}", *next_ssa);
                *next_ssa += 1;
                (name, ty.clone())
            })
            .collect();
        let body_state_args: Vec<(String, String)> = operands
            .iter()
            .map(|(_, ty)| {
                let name = format!("%w{}", *next_ssa);
                *next_ssa += 1;
                (name, ty.clone())
            })
            .collect();
        let cond_args: Vec<(String, String)> = cond_state_args[..cond_nconsts]
            .iter()
            .cloned()
            .chain(cond_state_args[carry_start..].iter().cloned())
            .collect();
        let body_args: Vec<(String, String)> = body_state_args[cond_nconsts..].to_vec();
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
        let mut next_state: Vec<String> = body_state_args[..carry_start]
            .iter()
            .map(|(name, _)| name.clone())
            .collect();
        next_state.extend(body_result.iter().map(|(name, _)| name.clone()));
        let state_types: Vec<String> = operands.iter().map(|(_, ty)| ty.clone()).collect();
        // Source `while_loop_lowering`: the `WhileOp` carries every operand —
        // loop constants unchanged plus the carry — so both regions take the
        // whole operand list and the op returns it, while each region's jaxpr
        // binds only the subset its invars declare (cond: cond consts + carry,
        // body: body consts + carry) and only the carry results bind the
        // equation's outvars.
        let result_names: Vec<String> = (0..carry_start)
            .map(|_| {
                let name = format!("%v{}", *next_ssa);
                *next_ssa += 1;
                name
            })
            .chain(out_names.iter().cloned())
            .collect();
        format!(
            "    {} = \"stablehlo.while\"({}) ({{\n      ^bb0({}):\n{}\n      \"stablehlo.return\"({}) : ({}) -> ()\n    }}, {{\n      ^bb1({}):\n{}\n      \"stablehlo.return\"({}) : ({}) -> ()\n    }}) : ({}) -> ({})",
            result_names.join(", "),
            operands.iter().map(|(name, _)| name.as_str()).collect::<Vec<_>>().join(", "),
            block_signature(&cond_state_args),
            indent_lines(&cond_lines),
            predicate.0,
            predicate.1,
            block_signature(&body_state_args),
            indent_lines(&body_lines),
            next_state.join(", "),
            state_types.join(", "),
            state_types.join(", "),
            state_types.join(", "),
        )
    };
    if name == "while" {
        let carry_count = outvars.len();
        for (var, produced) in outvars
            .iter()
            .cloned()
            .zip(out_names[out_names.len() - carry_count..].iter().cloned())
        {
            env.push((var, produced));
        }
    } else {
        for (var, produced) in outvars.iter().cloned().zip(out_names) {
            env.push((var, produced));
        }
    }
    body.push(line);
    Ok(())
}
