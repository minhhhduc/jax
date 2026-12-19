//! Port of `jax/tests/shape_poly_test.py`.

use std::collections::BTreeMap;

use jax::_src::export::shape_poly::{
    Comparator, DimPoly, SymbolicScope, symbolic_shape, symbolic_shape_polys,
};
use jax::_src::export::shape_poly_decision::{DecisionByElimination, ShapeDecision};

#[test]
fn symbolic_shape_parses_mixed_static_and_symbolic_dims() {
    let dims = symbolic_shape("b, 4, n").unwrap();
    assert_eq!(dims.len(), 3);
}

#[test]
fn dim_poly_parse_and_evaluate() {
    let p = DimPoly::parse("(a + 1) * 2 + b - 3").unwrap();
    let mut env = BTreeMap::new();
    env.insert("a".to_owned(), 4);
    env.insert("b".to_owned(), 5);
    assert_eq!(p.evaluate(&env).unwrap(), 12);

    let polys = symbolic_shape_polys("b, 2*b + 1, _").unwrap();
    assert_eq!(polys.len(), 3);
    let mut env2 = BTreeMap::new();
    env2.insert("b".to_owned(), 3);
    env2.insert("_dim2".to_owned(), 7);
    assert_eq!(polys[1].evaluate(&env2).unwrap(), 7);
}

#[test]
fn decision_by_elimination_multi_variable_bounds() {
    let mut scope = SymbolicScope::new();
    scope.add_constraint(Comparator::Geq, DimPoly::parse("a - 3").unwrap(), "a >= 3");
    scope.add_constraint(Comparator::Geq, DimPoly::parse("b - 4").unwrap(), "b >= 4");
    scope.add_constraint(Comparator::Geq, DimPoly::parse("10 - b").unwrap(), "b <= 10");

    let dec = DecisionByElimination::build(&scope);
    assert_eq!(dec.is_geq(&DimPoly::parse("a + b - 7").unwrap()), ShapeDecision::True);
    assert_eq!(dec.is_geq(&DimPoly::parse("b - 11").unwrap()), ShapeDecision::False);
    assert_eq!(dec.is_geq(&DimPoly::parse("b - 5").unwrap()), ShapeDecision::Unknown);
}
