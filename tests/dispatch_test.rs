use jax::_src::compiler::compile_jaxpr;
use jax::_src::core::{
    AbstractValueRef, Atom, CoreIrValue, Jaxpr, JaxprConstructionRuntime, JaxprEqnContext,
    JaxprEqnContextProvider, JaxprParams, ShapedArray, SourceError, Var, new_jaxpr_eqn,
    primitive, primitive_ref,
};
use jax::_src::dispatch::{
    bytes_to_host, device_to_host, execute_compiled, host_to_bytes, host_to_device,
    jaxpr_has_primitive, jaxpr_has_primitive_name, should_tuple_args,
};
use jax::_src::dtypes::DType;
use jax::_src::effects::Effects;
use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
use jax::_src::source_info_util::new_source_info;
use jax::_src::xla_bridge::{PJRT_PLUGIN_PATH_ENV, PjrtBackend, default_backend_plugin_path};
use num_bigint::BigInt;

#[test]
fn host_bytes_round_trip_f32_and_i32_and_bool() {
    let f = NdArrayValue::from_vec_f32(vec![1.5, -2.25, 3.0, 0.0])
        .reshape(&[2, 2])
        .unwrap();
    let f_bytes = host_to_bytes(&f);
    assert_eq!(f_bytes.len(), 16);
    let f_back = bytes_to_host(&f_bytes, vec![2, 2], DType::Float32).unwrap();
    assert_eq!(f_back.storage(), f.storage());
    assert_eq!(f_back.shape(), &[2, 2]);

    let i = NdArrayValue::from_storage(vec![3], NdArrayStorage::I32(vec![-10, 0, 42])).unwrap();
    let i_back = bytes_to_host(&host_to_bytes(&i), vec![3], DType::Int32).unwrap();
    assert_eq!(i_back.storage(), i.storage());

    let b = NdArrayValue::from_storage(vec![2], NdArrayStorage::Bool(vec![true, false])).unwrap();
    let b_back = bytes_to_host(&host_to_bytes(&b), vec![2], DType::Bool).unwrap();
    assert_eq!(b_back.storage(), b.storage());

    assert!(bytes_to_host(&[0u8; 3], vec![2], DType::Float32).is_err());
}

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
fn optional_live_plugin_executes_add_end_to_end() {
    if std::env::var_os(PJRT_PLUGIN_PATH_ENV).is_none() {
        return;
    }
    let path = default_backend_plugin_path().expect("non-empty plugin path");
    let backend = unsafe { PjrtBackend::load(path) }.expect("load PJRT plugin");
    let device = &backend.local_devices().expect("local devices")[0];

    let aval = AbstractValueRef::new(ShapedArray::new(vec![BigInt::from(4)], DType::Float32, false));
    let x = Var::new(aval.clone());
    let y = Var::new(aval.clone());
    let out = Var::new(aval);
    let eqn = new_jaxpr_eqn(
        vec![Atom::Var(x.clone()), Atom::Var(y.clone())],
        vec![out.clone()],
        primitive_ref(&primitive("add")),
        JaxprParams::default(),
        Effects::new(),
        Some(new_source_info()),
        JaxprEqnContext::new(&Ctx).unwrap(),
    );
    let jaxpr = Jaxpr::new_normal(
        &Ctx,
        vec![],
        vec![x, y],
        vec![Atom::Var(out)],
        vec![eqn],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();

    let loaded = compile_jaxpr(&backend.client, "add_e2e", &jaxpr, &[]).expect("compile");
    let a_host = NdArrayValue::from_vec_f32(vec![1.0, 2.0, 3.0, 4.0]);
    let b_host = NdArrayValue::from_vec_f32(vec![10.0, 20.0, 30.0, 40.0]);
    let a_dev = host_to_device(&backend.client, device, &a_host).expect("upload a");
    let b_dev = host_to_device(&backend.client, device, &b_host).expect("upload b");
    let outputs = execute_compiled(&loaded, &[&a_dev, &b_dev], Some(device)).expect("execute");
    assert_eq!(outputs.len(), 1);
    let out_host = device_to_host(&outputs[0]).expect("download output");
    assert_eq!(
        out_host.storage(),
        &NdArrayStorage::F32(vec![11.0, 22.0, 33.0, 44.0])
    );
}

fn dispatch_test_jaxpr(primitive: &jax::_src::core::PrimitiveRef) -> Jaxpr {
    let aval = AbstractValueRef::new(ShapedArray::new(
        vec![BigInt::from(4)],
        DType::Float32,
        false,
    ));
    let input = Var::new(aval.clone());
    let output = Var::new(aval);
    let equation = new_jaxpr_eqn(
        vec![Atom::Var(input.clone())],
        vec![output.clone()],
        primitive.clone(),
        JaxprParams::default(),
        Effects::new(),
        Some(new_source_info()),
        JaxprEqnContext::new(&Ctx).unwrap(),
    );
    Jaxpr::new_normal(
        &Ctx,
        Vec::new(),
        vec![input],
        vec![Atom::Var(output)],
        vec![equation],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap()
}

fn dispatch_test_jaxpr_with_subjaxpr(
    primitive: &jax::_src::core::PrimitiveRef,
    subjaxpr: Jaxpr,
) -> Jaxpr {
    let aval = AbstractValueRef::new(ShapedArray::new(
        vec![BigInt::from(4)],
        DType::Float32,
        false,
    ));
    let input = Var::new(aval.clone());
    let output = Var::new(aval);
    let mut params = std::collections::BTreeMap::new();
    params.insert("jaxpr".to_owned(), std::sync::Arc::new(subjaxpr) as CoreIrValue);
    let equation = new_jaxpr_eqn(
        vec![Atom::Var(input.clone())],
        vec![output.clone()],
        primitive.clone(),
        params,
        Effects::new(),
        Some(new_source_info()),
        JaxprEqnContext::new(&Ctx).unwrap(),
    );
    Jaxpr::new_normal(
        &Ctx,
        Vec::new(),
        vec![input],
        vec![Atom::Var(output)],
        vec![equation],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap()
}

#[test]
fn dispatch_frontend_contracts_cover_tuple_policy_and_nested_primitives() {
    assert!(!should_tuple_args(2_000, "tpu"));
    assert!(should_tuple_args(2_001, "tpu"));
    assert!(!should_tuple_args(10_000, "cpu"));

    let nested_primitive = primitive("nested");
    let outer_primitive = primitive("outer");
    let absent_primitive = primitive("absent");
    let nested = dispatch_test_jaxpr(&primitive_ref(&nested_primitive));
    let outer = dispatch_test_jaxpr_with_subjaxpr(&primitive_ref(&outer_primitive), nested);
    assert!(jaxpr_has_primitive(&outer, &primitive_ref(&outer_primitive)));
    assert!(jaxpr_has_primitive(&outer, &primitive_ref(&nested_primitive)));
    assert!(!jaxpr_has_primitive(&outer, &primitive_ref(&absent_primitive)));
    assert!(jaxpr_has_primitive_name(&outer, "nest"));
    assert!(!jaxpr_has_primitive_name(&outer, "missing"));
    assert!(bytes_to_host(&[], vec![usize::MAX, 2], DType::Uint8).is_err());
}
