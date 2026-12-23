//! Port of `jax/_src/export/shape_poly.py` (symbolic shape dimension parsing).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

/// Supported non-polynomial operations in upstream `_DimFactor`.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum DimFactorOp {
    FloorDiv,
    Mod,
    Max,
    Min,
}

impl DimFactorOp {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::FloorDiv => "floordiv",
            Self::Mod => "mod",
            Self::Max => "max",
            Self::Min => "min",
        }
    }
}

/// Subset port of upstream `_DimFactor` supporting variables and `floordiv`/`mod`/`max`/`min`.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum DimFactor {
    Var(String),
    Op {
        op: DimFactorOp,
        operands: Vec<DimExpr>,
    },
}

impl DimFactor {
    pub fn from_var(name: impl Into<String>) -> Self {
        Self::Var(name.into())
    }

    pub fn from_operation(op: DimFactorOp, operands: Vec<DimExpr>) -> Self {
        Self::Op { op, operands }
    }

    pub fn get_vars(&self) -> BTreeSet<String> {
        match self {
            Self::Var(v) => BTreeSet::from([v.clone()]),
            Self::Op { operands, .. } => operands.iter().flat_map(DimExpr::get_vars).collect(),
        }
    }

    pub fn evaluate(&self, env: &BTreeMap<String, usize>) -> Result<usize, CoreIrError> {
        match self {
            Self::Var(name) => env.get(name).copied().ok_or_else(|| {
                value_error(format!(
                    "Encountered dimension variable '{name}' that is not appearing in the shapes of the function arguments."
                ))
            }),
            Self::Op { op, operands } => {
                if operands.len() != 2 {
                    return Err(value_error(format!(
                        "{} expects 2 operands, got {}",
                        op.as_str(),
                        operands.len()
                    )));
                }
                let lhs = operands[0].evaluate(env)?;
                let rhs = operands[1].evaluate(env)?;
                match op {
                    DimFactorOp::FloorDiv => {
                        if rhs == 0 {
                            return Err(value_error("division by zero in floordiv"));
                        }
                        Ok(lhs / rhs)
                    }
                    DimFactorOp::Mod => {
                        if rhs == 0 {
                            return Err(value_error("modulo by zero in mod"));
                        }
                        Ok(lhs % rhs)
                    }
                    DimFactorOp::Max => Ok(lhs.max(rhs)),
                    DimFactorOp::Min => Ok(lhs.min(rhs)),
                }
            }
        }
    }
}

impl fmt::Display for DimFactor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Var(v) => f.write_str(v),
            Self::Op { op, operands } => {
                let args = operands
                    .iter()
                    .map(|o| match o {
                        DimExpr::Const(c) => c.to_string(),
                        DimExpr::Var(v) => v.clone(),
                    })
                    .collect::<Vec<_>>()
                    .join(", ");
                write!(f, "{}({args})", op.as_str())
            }
        }
    }
}

/// Port of upstream `_DimTerm`: product of `(DimFactor, exponent)` pairs (`exponent >= 1`).
#[derive(Clone, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct DimTerm {
    factors: Vec<(DimFactor, usize)>,
}

impl DimTerm {
    pub fn one() -> Self {
        Self { factors: Vec::new() }
    }

    pub fn from_var(v: impl Into<String>) -> Self {
        Self::from_factor(DimFactor::from_var(v), 1)
    }

    pub fn from_factor(f: DimFactor, exp: usize) -> Self {
        if exp == 0 {
            Self::one()
        } else {
            Self { factors: vec![(f, exp)] }
        }
    }

    pub fn is_constant(&self) -> bool {
        self.factors.is_empty()
    }

    pub fn to_factor(&self) -> Option<&DimFactor> {
        if self.factors.len() == 1 && self.factors[0].1 == 1 {
            Some(&self.factors[0].0)
        } else {
            None
        }
    }

    pub fn to_var(&self) -> Option<&str> {
        match self.to_factor() {
            Some(DimFactor::Var(v)) => Some(v.as_str()),
            _ => None,
        }
    }

    pub fn get_vars(&self) -> BTreeSet<String> {
        self.factors.iter().flat_map(|(f, _)| f.get_vars()).collect()
    }

    pub fn mul(&self, other: &Self) -> Self {
        let mut map: BTreeMap<DimFactor, usize> = BTreeMap::new();
        for (f, e) in self.factors.iter().chain(other.factors.iter()) {
            *map.entry(f.clone()).or_insert(0) += *e;
        }
        Self {
            factors: map.into_iter().filter(|(_, e)| *e > 0).collect(),
        }
    }

    pub fn evaluate(&self, env: &BTreeMap<String, usize>) -> Result<usize, CoreIrError> {
        let mut acc = 1usize;
        for (f, e) in &self.factors {
            let base = f.evaluate(env)?;
            let pow = base
                .checked_pow(*e as u32)
                .ok_or_else(|| value_error("overflow evaluating DimTerm"))?;
            acc = acc
                .checked_mul(pow)
                .ok_or_else(|| value_error("overflow evaluating DimTerm"))?;
        }
        Ok(acc)
    }
}

impl fmt::Display for DimTerm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.factors.is_empty() {
            return f.write_str("1");
        }
        let mut sorted = self.factors.clone();
        sorted.sort();
        let s = sorted
            .into_iter()
            .map(|(fact, exp)| {
                if exp == 1 {
                    fact.to_string()
                } else {
                    format!("{fact}^{exp}")
                }
            })
            .collect::<Vec<_>>()
            .join("*");
        f.write_str(&s)
    }
}

/// Port of upstream `_DimExpr` polynomial: linear combination of [`DimTerm`]s with integer coefficients.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct DimPoly {
    terms: BTreeMap<DimTerm, i64>,
}

impl DimPoly {
    pub fn from_const(c: i64) -> Self {
        let mut terms = BTreeMap::new();
        if c != 0 {
            terms.insert(DimTerm::one(), c);
        }
        Self { terms }
    }

    pub fn from_var(v: impl Into<String>) -> Self {
        Self::from_term(DimTerm::from_var(v), 1)
    }

    pub fn from_term(term: DimTerm, coeff: i64) -> Self {
        let mut terms = BTreeMap::new();
        if coeff != 0 {
            terms.insert(term, coeff);
        }
        Self { terms }
    }

    pub fn to_const(&self) -> Option<i64> {
        if self.terms.is_empty() {
            Some(0)
        } else if self.terms.len() == 1 {
            let (t, &c) = self.terms.iter().next().unwrap();
            if t.is_constant() { Some(c) } else { None }
        } else {
            None
        }
    }

    pub fn get_vars(&self) -> BTreeSet<String> {
        self.terms.keys().flat_map(DimTerm::get_vars).collect()
    }

    pub fn terms(&self) -> &BTreeMap<DimTerm, i64> {
        &self.terms
    }

    /// Parse a polynomial dimension expression such as `"2*b + n - 1"` or `"(a + 1)*b"`.
    pub fn parse(expr: &str) -> Result<Self, CoreIrError> {
        let mut p = PolyParser::new(expr);
        let result = p.parse_add_sub()?;
        p.skip_ws();
        if !p.is_eof() {
            return Err(value_error(format!(
                "unexpected trailing input {:?} in dimension expression {expr:?}",
                &p.input[p.pos..]
            )));
        }
        Ok(result)
    }

    pub fn add(&self, other: &Self) -> Self {
        let mut terms = self.terms.clone();
        for (t, &c) in &other.terms {
            let entry = terms.entry(t.clone()).or_insert(0);
            *entry += c;
            if *entry == 0 {
                terms.remove(t);
            }
        }
        Self { terms }
    }

    pub fn neg(&self) -> Self {
        Self {
            terms: self.terms.iter().map(|(t, &c)| (t.clone(), -c)).collect(),
        }
    }

    pub fn sub(&self, other: &Self) -> Self {
        self.add(&other.neg())
    }

    pub fn mul(&self, other: &Self) -> Self {
        let mut terms = BTreeMap::new();
        for (t1, &c1) in &self.terms {
            for (t2, &c2) in &other.terms {
                let prod_term = t1.mul(t2);
                let entry = terms.entry(prod_term.clone()).or_insert(0);
                *entry += c1 * c2;
                if *entry == 0 {
                    terms.remove(&prod_term);
                }
            }
        }
        Self { terms }
    }

    pub fn evaluate(&self, env: &BTreeMap<String, usize>) -> Result<i64, CoreIrError> {
        let mut acc = 0i64;
        for (t, &c) in &self.terms {
            let tv = t.evaluate(env)? as i64;
            acc = acc
                .checked_add(c.checked_mul(tv).ok_or_else(|| value_error("overflow evaluating DimPoly"))?)
                .ok_or_else(|| value_error("overflow evaluating DimPoly"))?;
        }
        Ok(acc)
    }
}

impl fmt::Display for DimPoly {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.terms.is_empty() {
            return f.write_str("0");
        }
        let mut parts = Vec::new();
        for (t, &c) in &self.terms {
            if t.is_constant() {
                parts.push(c.to_string());
            } else if c == 1 {
                parts.push(t.to_string());
            } else if c == -1 {
                parts.push(format!("-{t}"));
            } else {
                parts.push(format!("{c}*{t}"));
            }
        }
        f.write_str(&parts.join(" + "))
    }
}

/// Comparison operator for symbolic dimension constraints (upstream `Comparator`).
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum Comparator {
    Eq,
    Geq,
}

/// Explicit symbolic constraint `diff == 0` or `diff >= 0`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DimConstraint {
    pub cmp: Comparator,
    pub diff: DimPoly,
    pub debug_str: String,
}

/// Port of upstream `SymbolicScope`: stores explicit symbolic dimension constraints.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct SymbolicScope {
    constraints: Vec<DimConstraint>,
    initialized: bool,
}

impl SymbolicScope {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_constraint(&mut self, cmp: Comparator, diff: DimPoly, debug_str: impl Into<String>) {
        self.constraints.push(DimConstraint {
            cmp,
            diff,
            debug_str: debug_str.into(),
        });
    }

    pub fn constraints(&self) -> &[DimConstraint] {
        &self.constraints
    }

    pub fn mark_initialized(&mut self) {
        self.initialized = true;
    }

    pub fn is_initialized(&self) -> bool {
        self.initialized
    }

    /// Evaluates every explicit constraint under concrete variable bindings.
    pub fn check_constraints(&self, env: &BTreeMap<String, usize>) -> Result<(), CoreIrError> {
        for c in &self.constraints {
            let val = c.diff.evaluate(env)?;
            let ok = match c.cmp {
                Comparator::Eq => val == 0,
                Comparator::Geq => val >= 0,
            };
            if !ok {
                return Err(value_error(format!(
                    "Symbolic dimension constraint violated: {} (got {val})",
                    c.debug_str
                )));
            }
        }
        Ok(())
    }
}

/// One dimension in a polymorphic shape specification.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum DimExpr {
    Const(usize),
    Var(String),
}

impl DimExpr {
    /// Collect all dimension variables referenced by this expression.
    pub fn get_vars(&self) -> BTreeSet<String> {
        match self {
            Self::Const(_) => BTreeSet::new(),
            Self::Var(name) => BTreeSet::from([name.clone()]),
        }
    }

    /// Evaluate this dimension given concrete bindings for symbolic variables.
    pub fn evaluate(&self, env: &BTreeMap<String, usize>) -> Result<usize, CoreIrError> {
        match self {
            Self::Const(v) => Ok(*v),
            Self::Var(name) => env.get(name).copied().ok_or_else(|| {
                value_error(format!("unbound symbolic dimension variable '{name}'"))
            }),
        }
    }
}

/// Parse a comma-separated symbolic shape specification such as `"b, _, 4"`.
///
/// `_` marks an anonymous dimension and is replaced with `_dim{i}` matching
/// upstream convention.
pub fn symbolic_shape(shape_spec: &str) -> Result<Vec<DimExpr>, CoreIrError> {
    let trimmed = shape_spec.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for (idx, raw) in trimmed.split(',').enumerate() {
        let tok = raw.trim();
        if tok.is_empty() {
            continue;
        }
        if let Ok(val) = tok.parse::<usize>() {
            out.push(DimExpr::Const(val));
        } else if tok == "_" {
            out.push(DimExpr::Var(format!("_dim{idx}")));
        } else if tok
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_')
        {
            out.push(DimExpr::Var(tok.to_owned()));
        } else {
            return Err(value_error(format!("invalid symbolic dimension token {tok:?}")));
        }
    }
    Ok(out)
}

struct PolyParser<'a> {
    input: &'a str,
    pos: usize,
}

impl<'a> PolyParser<'a> {
    fn new(input: &'a str) -> Self {
        Self { input, pos: 0 }
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.input.len()
    }

    fn peek(&self) -> Option<char> {
        self.input[self.pos..].chars().next()
    }

    fn skip_ws(&mut self) {
        while let Some(c) = self.peek() {
            if c.is_ascii_whitespace() {
                self.pos += c.len_utf8();
            } else {
                break;
            }
        }
    }

    fn parse_add_sub(&mut self) -> Result<DimPoly, CoreIrError> {
        let mut acc = self.parse_mul()?;
        loop {
            self.skip_ws();
            match self.peek() {
                Some('+') => {
                    self.pos += 1;
                    let rhs = self.parse_mul()?;
                    acc = acc.add(&rhs);
                }
                Some('-') => {
                    self.pos += 1;
                    let rhs = self.parse_mul()?;
                    acc = acc.sub(&rhs);
                }
                _ => break,
            }
        }
        Ok(acc)
    }

    fn parse_mul(&mut self) -> Result<DimPoly, CoreIrError> {
        let mut acc = self.parse_unary()?;
        loop {
            self.skip_ws();
            if self.peek() == Some('*') {
                self.pos += 1;
                let rhs = self.parse_unary()?;
                acc = acc.mul(&rhs);
            } else {
                break;
            }
        }
        Ok(acc)
    }

    fn parse_unary(&mut self) -> Result<DimPoly, CoreIrError> {
        self.skip_ws();
        match self.peek() {
            Some('+') => {
                self.pos += 1;
                self.parse_unary()
            }
            Some('-') => {
                self.pos += 1;
                Ok(self.parse_unary()?.neg())
            }
            _ => self.parse_primary(),
        }
    }

    fn parse_primary(&mut self) -> Result<DimPoly, CoreIrError> {
        self.skip_ws();
        match self.peek() {
            Some('(') => {
                self.pos += 1;
                let inner = self.parse_add_sub()?;
                self.skip_ws();
                if self.peek() != Some(')') {
                    return Err(value_error("unclosed '(' in dimension expression"));
                }
                self.pos += 1;
                Ok(inner)
            }
            Some(c) if c.is_ascii_digit() => {
                let start = self.pos;
                while let Some(d) = self.peek() {
                    if d.is_ascii_digit() {
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                let val: i64 = self.input[start..self.pos]
                    .parse()
                    .map_err(|e| value_error(format!("invalid integer in dimension expression: {e}")))?;
                Ok(DimPoly::from_const(val))
            }
            Some(c) if c.is_ascii_alphabetic() || c == '_' => {
                let start = self.pos;
                while let Some(ch) = self.peek() {
                    if ch.is_ascii_alphanumeric() || ch == '_' {
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                Ok(DimPoly::from_var(&self.input[start..self.pos]))
            }
            other => Err(value_error(format!(
                "unexpected token {other:?} in dimension expression {:?}",
                self.input
            ))),
        }
    }
}

/// Parse a comma-separated symbolic shape spec into full [`DimPoly`] expressions.
pub fn symbolic_shape_polys(shape_spec: &str) -> Result<Vec<DimPoly>, CoreIrError> {
    let trimmed = shape_spec.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for (idx, raw) in trimmed.split(',').enumerate() {
        let tok = raw.trim();
        if tok.is_empty() {
            continue;
        }
        if tok == "_" {
            out.push(DimPoly::from_var(format!("_dim{idx}")));
        } else {
            out.push(DimPoly::parse(tok)?);
        }
    }
    Ok(out)
}
