use jax::_src::autodidax::{
    abstract_eval, broadcast_params, jit_contract, primitive, reduce_sum_params, transpose_params,
    validate_cond, validate_grad, validate_jvp, validate_vjp, validate_vmap, Atom, JaxprBuilder,
    jaxpr_type_repr, Lit, ShapedArray, ADD_P, COND_P, GREATER_P, REDUCE_SUM_P, XLA_CALL_P,
};
use jax::_src::core::SourceErrorClass;
use jax::_src::dtypes::DType;

fn scalar(dtype: DType) -> ShapedArray {
    ShapedArray::new(Vec::<usize>::new(), dtype)
}

#[test]
fn primitive_registry_and_abstract_rules_preserve_source_contracts() {
    assert_eq!(primitive("add"), Some(ADD_P));
    assert_eq!(primitive("cond"), Some(COND_P));
    assert_eq!(primitive("missing"), None);

    let x = ShapedArray::new([2usize, 3], DType::Float32);
    assert_eq!(x.ndim(), 2);
    assert_eq!(x.str_short(), "float32[2,3]");
    assert_eq!(x.bool_error().source_class(), Some(SourceErrorClass::TypeError));
    assert_eq!(
        abstract_eval(REDUCE_SUM_P, std::slice::from_ref(&x), &reduce_sum_params(None, 2))
            .unwrap()[0]
            .shape(),
        &[]
    );
    assert_eq!(
        abstract_eval(
            jax::_src::autodidax::TRANSPOSE_P,
            std::slice::from_ref(&x),
            &transpose_params(vec![1, 0]),
        )
        .unwrap()[0]
        .shape(),
        &[3.into(), 2.into()]
    );
    assert_eq!(
        abstract_eval(
            GREATER_P,
            &[x.clone(), x],
            &Default::default(),
        )
        .unwrap()[0]
        .dtype(),
        DType::Bool
    );
}

#[test]
fn jaxpr_builder_typechecks_single_assignment_and_unbound_atoms() {
    let aval = scalar(DType::Float32);
    let input = jax::_src::autodidax::Var::new(aval.clone());
    let mut builder = JaxprBuilder::new();
    let [out] = builder
        .add_eqn(
            ADD_P,
            vec![Atom::Var(input.clone()), Atom::Lit(Lit::new("2.0", aval.clone()))],
            Default::default(),
        )
        .unwrap()
        .try_into()
        .unwrap();
    let jaxpr = builder.finish(vec![input], vec![Atom::Var(out)]).unwrap();
    assert_eq!(jaxpr.typecheck().unwrap().to_string(), "(float32[]) -> (float32[])");
    assert!(jaxpr_type_repr(&jaxpr).unwrap().contains("float32[]"));

    let unknown = jax::_src::autodidax::Var::new(aval.clone());
    let bad = jax::_src::autodidax::Jaxpr::new(vec![], vec![], vec![Atom::Var(unknown)]);
    assert_eq!(bad.typecheck().unwrap_err().source_class(), Some(SourceErrorClass::TypeError));
}

#[test]
fn transformation_contracts_validate_shapes_and_native_descriptors() {
    let scalar_f32 = scalar(DType::Float32);
    validate_jvp(std::slice::from_ref(&scalar_f32), std::slice::from_ref(&scalar_f32)).unwrap();
    validate_vjp(std::slice::from_ref(&scalar_f32), std::slice::from_ref(&scalar_f32)).unwrap();
    validate_grad(std::slice::from_ref(&scalar_f32)).unwrap();
    assert!(validate_grad(&[ShapedArray::new([2usize], DType::Float32)]).is_err());
    assert_eq!(
        validate_vmap(
            &[ShapedArray::new([4usize, 2], DType::Float32)],
            &[Some(0)],
        )
        .unwrap(),
        4.into()
    );

    let input = jax::_src::autodidax::Var::new(scalar_f32.clone());
    let mut builder = JaxprBuilder::new();
    let [out] = builder
        .add_eqn(ADD_P, vec![Atom::Var(input.clone()), Atom::Var(input.clone())], Default::default())
        .unwrap()
        .try_into()
        .unwrap();
    let jaxpr = builder.finish(vec![input], vec![Atom::Var(out)]).unwrap();
    let descriptor = jit_contract(&jaxpr).unwrap();
    assert_eq!(descriptor.primitive, XLA_CALL_P);
    assert_eq!(descriptor.output_types, vec![scalar_f32.clone()]);
    validate_cond(&scalar(DType::Bool), &jaxpr, &jaxpr, &[scalar_f32]).unwrap();
}

#[test]
fn descriptor_helpers_keep_parameter_order_and_reject_invalid_axes() {
    let input = ShapedArray::new([2usize, 3], DType::Float32);
    let broadcast = broadcast_params(vec![4.into(), 2.into(), 3.into()], vec![0]);
    assert_eq!(abstract_eval(jax::_src::autodidax::BROADCAST_P, &[input], &broadcast).unwrap()[0].shape(), &[4.into(), 2.into(), 3.into()]);
    let invalid = reduce_sum_params(Some(&[2]), 2);
    assert_eq!(
        abstract_eval(REDUCE_SUM_P, &[ShapedArray::new([2usize, 3], DType::Float32)], &invalid)
            .unwrap_err()
            .source_class(),
        Some(SourceErrorClass::IndexError)
    );
}
