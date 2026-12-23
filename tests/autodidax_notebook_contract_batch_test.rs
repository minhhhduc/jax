#[path = "../docs/autodidax.rs"]
mod autodidax_notebook;

use jax::_src::core::SourceErrorClass;
use jax::_src::dtypes::DType;

fn scalar(dtype: DType) -> autodidax_notebook::ShapedArray {
    autodidax_notebook::ShapedArray::new(Vec::<usize>::new(), dtype)
}

#[test]
fn notebook_primitives_and_abstract_rules_preserve_source_contracts() {
    assert_eq!(autodidax_notebook::NOTEBOOK_PRIMITIVE_COUNT, 12);
    assert_eq!(autodidax_notebook::TRACE_TRANSFORMS[0], "jvp");
    assert_eq!(autodidax_notebook::primitive("add"), Some(autodidax_notebook::ADD_P));
    assert_eq!(autodidax_notebook::COND_P.name(), "cond");
    assert_eq!(autodidax_notebook::primitive("missing"), None);
    let x = autodidax_notebook::ShapedArray::new([2usize, 3], DType::Float32);
    assert_eq!(autodidax_notebook::abstract_eval(autodidax_notebook::REDUCE_SUM_P, std::slice::from_ref(&x), &autodidax_notebook::reduce_sum_params(None, 2)).unwrap()[0].shape(), &[]);
    assert_eq!(autodidax_notebook::abstract_eval(autodidax_notebook::TRANSPOSE_P, std::slice::from_ref(&x), &autodidax_notebook::transpose_params(vec![1, 0])).unwrap()[0].shape(), &[3.into(), 2.into()]);
    assert_eq!(autodidax_notebook::abstract_eval(autodidax_notebook::GREATER_P, &[x.clone(), x], &Default::default()).unwrap()[0].dtype(), DType::Bool);
}

#[test]
fn notebook_jaxpr_builder_and_native_lowering_preserve_contracts() {
    let aval = scalar(DType::Float32);
    let input = jax::_src::autodidax::Var::new(aval.clone());
    let mut builder = autodidax_notebook::JaxprBuilder::new();
    let [out] = builder.add_eqn(autodidax_notebook::ADD_P, vec![autodidax_notebook::Atom::Var(input.clone()), autodidax_notebook::Atom::Lit(autodidax_notebook::Lit::new("2.0", aval.clone()))], Default::default()).unwrap().try_into().unwrap();
    let jaxpr = builder.finish(vec![input], vec![autodidax_notebook::Atom::Var(out)]).unwrap();
    assert_eq!(jaxpr.typecheck().unwrap().to_string(), "(float32[]) -> (float32[])");
    assert!(autodidax_notebook::jit_contract(&jaxpr).unwrap().primitive == autodidax_notebook::XLA_CALL_P);
    assert!(autodidax_notebook::jaxpr_type_repr(&jaxpr).unwrap().contains("float32[]"));
    let unknown = jax::_src::autodidax::Var::new(aval.clone());
    let bad = jax::_src::autodidax::Jaxpr::new(vec![], vec![], vec![autodidax_notebook::Atom::Var(unknown)]);
    assert_eq!(bad.typecheck().unwrap_err().source_class(), Some(SourceErrorClass::TypeError));
}

#[test]
fn notebook_transform_guards_validate_jvp_vjp_grad_vmap_and_cond() {
    let aval = scalar(DType::Float32);
    autodidax_notebook::validate_jvp(std::slice::from_ref(&aval), std::slice::from_ref(&aval)).unwrap();
    autodidax_notebook::validate_vjp(std::slice::from_ref(&aval), std::slice::from_ref(&aval)).unwrap();
    autodidax_notebook::validate_grad(std::slice::from_ref(&aval)).unwrap();
    assert!(autodidax_notebook::validate_grad(&[autodidax_notebook::ShapedArray::new([2usize], DType::Float32)]).is_err());
    assert_eq!(autodidax_notebook::validate_vmap(&[autodidax_notebook::ShapedArray::new([4usize, 2], DType::Float32)], &[Some(0)]).unwrap(), 4.into());
    assert_eq!(autodidax_notebook::validate_cond(&scalar(DType::Float32), &jax::_src::autodidax::Jaxpr::new(vec![], vec![], vec![]), &jax::_src::autodidax::Jaxpr::new(vec![], vec![], vec![]), &[]).unwrap_err().source_class(), Some(SourceErrorClass::TypeError));
    let contract = autodidax_notebook::notebook_contract();
    assert!(contract.context_tracing && contract.transformation_composition && contract.native_lowering_boundary);
}

#[test]
fn notebook_parameter_helpers_preserve_order_and_reject_invalid_axes() {
    let input = autodidax_notebook::ShapedArray::new([2usize, 3], DType::Float32);
    let broadcast = autodidax_notebook::broadcast_params(vec![4.into(), 2.into(), 3.into()], vec![0]);
    assert_eq!(autodidax_notebook::abstract_eval(autodidax_notebook::BROADCAST_P, &[input], &broadcast).unwrap()[0].shape(), &[4.into(), 2.into(), 3.into()]);
    let invalid = autodidax_notebook::reduce_sum_params(Some(&[2]), 2);
    assert_eq!(autodidax_notebook::abstract_eval(autodidax_notebook::REDUCE_SUM_P, &[autodidax_notebook::ShapedArray::new([2usize, 3], DType::Float32)], &invalid).unwrap_err().source_class(), Some(SourceErrorClass::IndexError));
}
