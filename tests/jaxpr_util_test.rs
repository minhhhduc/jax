//! Port of core cases from `jax/tests/jaxpr_util_test.py`.
use jax::_src::core::{
    AbstractValueRef, Atom, CoreIrValue, Jaxpr, JaxprConstructionRuntime, JaxprEqnContext,
    JaxprEqnContextProvider, JaxprParams, ShapedArray, SourceError, Var, new_jaxpr_eqn, primitive,
    primitive_ref,
};
use jax::_src::effects::Effects;
use jax::_src::dtypes::DType;
use jax::_src::jaxpr_util::{
    all_eqns, all_eqns_recursive, count_eqns, count_eqns_recursive, nested_jaxprs,
    primitive_histogram_recursive,
};
use num_bigint::BigInt;

struct Ctx;
impl JaxprEqnContextProvider for Ctx {
    fn current_xla_metadata(&self) -> Result<Option<Vec<(String, CoreIrValue)>>, SourceError> {
        Ok(None)
    }
    fn jaxpr_eqn_ctx_values(&self) -> Result<Vec<CoreIrValue>, SourceError> {
        Ok(Vec::new())
    }
}
impl JaxprConstructionRuntime for Ctx {
    fn enable_checks(&self) -> bool {
        false
    }
}

#[test]
fn jaxpr_util_empty_jaxpr() {
    let jaxpr = Jaxpr::new_normal(&Ctx, vec![], vec![], vec![], vec![], Effects::new(), None, false, None)
        .unwrap();
    assert!(all_eqns(&jaxpr).is_empty());
    assert!(count_eqns(&jaxpr).is_empty());
}

#[test]
fn jaxpr_util_recursive_contract_traverses_nested_equations() {
    let aval = AbstractValueRef::new(ShapedArray::new(vec![BigInt::from(1)], DType::Float32, false));
    let inner_in = Var::new(aval.clone());
    let inner_out = Var::new(aval.clone());
    let inner_eqn = new_jaxpr_eqn(
        vec![Atom::Var(inner_in.clone())],
        vec![inner_out.clone()],
        primitive_ref(&primitive("inner")),
        JaxprParams::default(),
        Effects::new(),
        None,
        JaxprEqnContext::new(&Ctx).unwrap(),
    );
    let inner = Jaxpr::new_normal(
        &Ctx,
        vec![],
        vec![inner_in],
        vec![Atom::Var(inner_out)],
        vec![inner_eqn],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();

    let outer_in = Var::new(aval.clone());
    let outer_out = Var::new(aval);
    let params = JaxprParams::default();
    params
        .write()
        .unwrap()
        .insert("jaxpr".to_owned(), std::sync::Arc::new(inner.clone()) as CoreIrValue);
    let outer_eqn = new_jaxpr_eqn(
        vec![Atom::Var(outer_in.clone())],
        vec![outer_out.clone()],
        primitive_ref(&primitive("outer")),
        params,
        Effects::new(),
        None,
        JaxprEqnContext::new(&Ctx).unwrap(),
    );
    let outer = Jaxpr::new_normal(
        &Ctx,
        vec![],
        vec![outer_in],
        vec![Atom::Var(outer_out)],
        vec![outer_eqn],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();

    let equations = all_eqns_recursive(&outer, true).unwrap();
    assert_eq!(equations.len(), 2);
    assert_eq!(count_eqns_recursive(&outer, true).unwrap(), 2);
    assert_eq!(
        primitive_histogram_recursive(&outer, true).unwrap(),
        [("inner".to_owned(), 1), ("outer".to_owned(), 1)]
            .into_iter()
            .collect()
    );
    assert_eq!(nested_jaxprs(&equations[0].1).unwrap(), vec![inner]);
}
