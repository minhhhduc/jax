//! Port of `jax/_src/export/shape_poly_decision.py` (symbolic dimension decision result).

use std::collections::BTreeMap;

use super::shape_poly::{Comparator, DimPoly, DimTerm, SymbolicScope};

/// Upstream `sgn(x)` helper returning `1` for `x >= 0` and `-1` otherwise.
pub fn sgn(x: f64) -> i32 {
    if x >= 0.0 { 1 } else { -1 }
}

/// Bounds decision for a concrete constant dimension (matches `bounds_decision`).
pub fn bounds_decision_const(e: f64) -> (f64, f64) {
    (e, e)
}

/// Subset port of upstream `_DecisionByElimination` tracking term bounds from a [`SymbolicScope`].
#[derive(Clone, Debug, Default)]
pub struct DecisionByElimination {
    term_bounds: BTreeMap<DimTerm, (f64, f64)>,
}

impl DecisionByElimination {
    pub fn build(scope: &SymbolicScope) -> Self {
        let mut d = Self::default();
        for c in scope.constraints() {
            if let Some(const_val) = c.diff.to_const() {
                let _ = const_val;
                continue;
            }
            // Handle simple single-variable bounds: `a - k >= 0`, `a - k == 0`, `-a + k >= 0`.
            let vars = c.diff.get_vars();
            if vars.len() == 1 {
                let var = vars.into_iter().next().unwrap();
                let term = DimTerm::from_var(var);
                let mut zero_env = BTreeMap::new();
                zero_env.insert(term.to_var().unwrap().to_owned(), 0usize);
                let mut one_env = BTreeMap::new();
                one_env.insert(term.to_var().unwrap().to_owned(), 1usize);
                if let (Ok(v0), Ok(v1)) = (c.diff.evaluate(&zero_env), c.diff.evaluate(&one_env)) {
                    let slope = v1 - v0;
                    if slope != 0 {
                        let bound = (-v0 as f64) / (slope as f64);
                        let entry = d
                            .term_bounds
                            .entry(term)
                            .or_insert((1.0, f64::INFINITY));
                        match c.cmp {
                            Comparator::Eq => {
                                entry.0 = entry.0.max(bound);
                                entry.1 = entry.1.min(bound);
                            }
                            Comparator::Geq => {
                                if slope > 0 {
                                    entry.0 = entry.0.max(bound);
                                } else {
                                    entry.1 = entry.1.min(bound);
                                }
                            }
                        }
                    }
                }
            }
        }
        d
    }

    pub fn term_bounds(&self, term: &DimTerm) -> (f64, f64) {
        if term.is_constant() {
            (1.0, 1.0)
        } else {
            self.term_bounds
                .get(term)
                .copied()
                .unwrap_or((1.0, f64::INFINITY))
        }
    }

    pub fn is_geq(&self, poly: &DimPoly) -> ShapeDecision {
        if let Some(c) = poly.to_const() {
            return ShapeDecision::from_option_bool(Some(c >= 0));
        }
        let vars = poly.get_vars();
        if vars.len() == 1 {
            let var = vars.into_iter().next().unwrap();
            let term = DimTerm::from_var(&var);
            let (lb, ub) = self.term_bounds(&term);
            let mut z = BTreeMap::new();
            z.insert(var.clone(), 0usize);
            let mut o = BTreeMap::new();
            o.insert(var, 1usize);
            if let (Ok(v0), Ok(v1)) = (poly.evaluate(&z), poly.evaluate(&o)) {
                let slope = (v1 - v0) as f64;
                let base = v0 as f64;
                let min_v = if slope >= 0.0 { base + slope * lb } else { base + slope * ub };
                let max_v = if slope >= 0.0 { base + slope * ub } else { base + slope * lb };
                if min_v >= 0.0 {
                    return ShapeDecision::True;
                }
                if max_v < 0.0 {
                    return ShapeDecision::False;
                }
            }
        }
        ShapeDecision::Unknown
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShapeDecision {
    True,
    False,
    Unknown,
}

impl ShapeDecision {
    pub fn from_option_bool(value: Option<bool>) -> Self {
        match value {
            Some(true) => Self::True,
            Some(false) => Self::False,
            None => Self::Unknown,
        }
    }
}
