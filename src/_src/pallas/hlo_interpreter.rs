//! Port of `jax/_src/pallas/hlo_interpreter.py` (minimal host elementwise HLO op eval).

pub const INTERPRETER_NAME: &str = "hlo";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HloOp {
    Add,
    Sub,
    Mul,
    Div,
    Neg,
    Exp,
}

pub fn eval_hlo_unary(op: HloOp, x: &[f64]) -> Result<Vec<f64>, &'static str> {
    match op {
        HloOp::Neg => Ok(x.iter().map(|&v| -v).collect()),
        HloOp::Exp => Ok(x.iter().map(|&v| v.exp()).collect()),
        _ => Err("expected unary HLO op"),
    }
}

pub fn eval_hlo_binary(op: HloOp, a: &[f64], b: &[f64]) -> Result<Vec<f64>, &'static str> {
    if a.len() != b.len() {
        return Err("operand lengths must match");
    }
    match op {
        HloOp::Add => Ok(a.iter().zip(b).map(|(&x, &y)| x + y).collect()),
        HloOp::Sub => Ok(a.iter().zip(b).map(|(&x, &y)| x - y).collect()),
        HloOp::Mul => Ok(a.iter().zip(b).map(|(&x, &y)| x * y).collect()),
        HloOp::Div => Ok(a.iter().zip(b).map(|(&x, &y)| x / y).collect()),
        _ => Err("expected binary HLO op"),
    }
}
