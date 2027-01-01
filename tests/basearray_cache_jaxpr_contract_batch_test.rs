use jax::_src::array::Array;
use jax::_src::avals::AvalDType;
use jax::_src::basearray::BaseArray;
use jax::_src::cache_key::{
    XLA_FLAGS_TO_EXCLUDE_FROM_CACHE_KEY, compute_cache_key, filtered_xla_flags,
};
use jax::_src::core::{
    AbstractValueRef, Atom, CoreIrValue, Jaxpr, JaxprConstructionRuntime, JaxprEqnContext,
    JaxprEqnContextProvider, JaxprParams, ShapedArray, SourceError, Var, new_jaxpr_eqn, primitive,
    primitive_ref,
};
use jax::_src::effects::Effects;
use jax::_src::jaxpr_util::{
    collect_eqns, eqns_using_var, jaxpr_to_html, primitives, primitives_by_shape,
    var_defs_and_refs,
};
use jax::_src::dtypes::DType;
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

fn jaxpr_fixture() -> (Jaxpr, Var) {
    let aval = AbstractValueRef::new(ShapedArray::new(vec![BigInt::from(1)], DType::Float32, false));
    let input = Var::new(aval.clone());
    let output = Var::new(aval);
    let equation = new_jaxpr_eqn(
        vec![Atom::Var(input.clone())],
        vec![output.clone()],
        primitive_ref(&primitive("add")),
        JaxprParams::default(),
        Effects::new(),
        None,
        JaxprEqnContext::new(&Ctx).unwrap(),
    );
    (
        Jaxpr::new_normal(
            &Ctx,
            vec![],
            vec![input.clone()],
            vec![Atom::Var(output)],
            vec![equation],
            Effects::new(),
            None,
            false,
            None,
        )
        .unwrap(),
        input,
    )
}

#[test]
fn basearray_exposes_array_contract_without_copying_storage() {
    let array = Array::from_host(ndarray::aview1(&[1.0_f32, 2.0, 3.0, 4.0]).into_dyn()).unwrap();
    assert_eq!(<Array as BaseArray>::dtype(&array), AvalDType::new(DType::Float32));
    assert_eq!(<Array as BaseArray>::shape(&array), &[4]);
    assert_eq!(<Array as BaseArray>::ndim(&array), 1);
    assert_eq!(<Array as BaseArray>::size(&array), 4);
    assert_eq!(array.nbytes().unwrap(), 16);
    assert!(array.is_fully_addressable().unwrap());
    assert!(array.is_fully_replicated());
    assert!(array.as_buffer().is_some());
    assert_eq!(
        array.to_host::<f32>().unwrap(),
        ndarray::array![1.0_f32, 2.0, 3.0, 4.0].into_dyn()
    );
}

#[test]
fn cache_key_filters_non_semantic_xla_flags() {
    let flags = vec![
        "--xla_gpu_autotune_level=2".to_owned(),
        "--xla_force_host_platform_device_count=8".to_owned(),
    ];
    assert!(XLA_FLAGS_TO_EXCLUDE_FROM_CACHE_KEY.contains(&"--xla_force_host_platform_device_count"));
    assert_eq!(filtered_xla_flags(&flags), vec!["--xla_gpu_autotune_level=2"]);
    assert_ne!(compute_cache_key("module", "cpu", "a"), compute_cache_key("module", "cpu", "b"));
}

#[test]
fn jaxpr_util_contracts_cover_grouping_references_and_html() {
    let (jaxpr, input) = jaxpr_fixture();
    assert_eq!(primitives(&jaxpr).unwrap()["add"], 1);
    assert_eq!(primitives_by_shape(&jaxpr).unwrap().len(), 1);
    assert_eq!(collect_eqns(&jaxpr, |eqn| eqn.primitive().name().unwrap()).unwrap().len(), 1);
    assert_eq!(eqns_using_var(&jaxpr, &input).unwrap().len(), 1);
    assert_eq!(var_defs_and_refs(&jaxpr).unwrap().len(), 1);
    assert!(jaxpr_to_html(&jaxpr).unwrap().contains("<pre>"));
}
