use jax::_src::compiler::compile_jaxpr;
use jax::_src::core::{
    AbstractValueRef, Atom, CoreIrValue, Jaxpr, JaxprConstructionRuntime, JaxprEqnContext,
    JaxprEqnContextProvider, JaxprParams, ShapedArray, SourceError, Var, new_jaxpr_eqn,
    primitive, primitive_ref,
};
use jax::_src::dispatch::{
    bytes_to_host, device_to_host, execute_compiled, host_to_bytes, host_to_device,
};
use jax::_src::dtypes::DType;
use jax::_src::effects::Effects;
use jax::_src::host_array::{HostArray, HostStorage};
use jax::_src::source_info_util::new_source_info;
use jax::_src::xla_bridge::{PJRT_PLUGIN_PATH_ENV, PjrtBackend, default_backend_plugin_path};
use num_bigint::BigInt;

#[test]
fn host_bytes_round_trip_f32_and_i32_and_bool() {
    let f = HostArray::from_vec_f32(vec![1.5, -2.25, 3.0, 0.0])
        .reshape(&[2, 2])
        .unwrap();
    let f_bytes = host_to_bytes(&f);
    assert_eq!(f_bytes.len(), 16);
    let f_back = bytes_to_host(&f_bytes, vec![2, 2], DType::Float32).unwrap();
    assert_eq!(f_back.storage(), f.storage());
    assert_eq!(f_back.shape(), &[2, 2]);

    let i = HostArray::from_storage(vec![3], HostStorage::I32(vec![-10, 0, 42])).unwrap();
    let i_back = bytes_to_host(&host_to_bytes(&i), vec![3], DType::Int32).unwrap();
    assert_eq!(i_back.storage(), i.storage());

    let b = HostArray::from_storage(vec![2], HostStorage::Bool(vec![true, false])).unwrap();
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
    let a_host = HostArray::from_vec_f32(vec![1.0, 2.0, 3.0, 4.0]);
    let b_host = HostArray::from_vec_f32(vec![10.0, 20.0, 30.0, 40.0]);
    let a_dev = host_to_device(&backend.client, device, &a_host).expect("upload a");
    let b_dev = host_to_device(&backend.client, device, &b_host).expect("upload b");
    let outputs = execute_compiled(&loaded, &[&a_dev, &b_dev], Some(device)).expect("execute");
    assert_eq!(outputs.len(), 1);
    let out_host = device_to_host(&outputs[0]).expect("download output");
    assert_eq!(
        out_host.storage(),
        &HostStorage::F32(vec![11.0, 22.0, 33.0, 44.0])
    );
}
