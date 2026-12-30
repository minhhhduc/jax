use jax::_src::api::{device_get, device_put};
use jax::_src::compiler::compile_jaxpr;
use jax::_src::core::{
    AbstractValueRef, Atom, CoreIrValue, Jaxpr, JaxprConstructionRuntime, JaxprEqnContext,
    JaxprEqnContextProvider, JaxprParams, ShapedArray, SourceError, Var, new_jaxpr_eqn,
    primitive, primitive_ref,
};
use jax::_src::dispatch::{
    bytes_to_host, check_transfer_guard_device_to_device, check_transfer_guard_device_to_host,
    check_transfer_guard_host_to_device, device_to_device, device_to_host, execute_compiled,
    host_to_bytes, host_to_device, jaxpr_has_primitive, jaxpr_has_primitive_name,
    should_tuple_args,
};
use jax::_src::dtypes::DType;
use jax::_src::effects::Effects;
use jax::_src::source_info_util::new_source_info;
use jax::_src::xla_bridge::{PJRT_PLUGIN_PATH_ENV, PjrtBackend, default_backend_plugin_path};
use jaxlib::_jax::guard_lib::{self, TransferGuardLevel};
use ndarray::{ArrayD, IxDyn, arr0, arr1, arr2, s};
use num_bigint::BigInt;
use num_complex::{Complex32, Complex64};

#[test]
fn host_bytes_round_trip_f32_and_i32_and_bool() {
    let f = arr2(&[[1.5_f32, -2.25], [3.0, 0.0]]).into_dyn();
    let f_bytes = host_to_bytes(f.view());
    assert_eq!(f_bytes.len(), 16);
    let f_back = bytes_to_host::<f32>(&f_bytes, vec![2, 2]).unwrap();
    assert_eq!(f_back, f);

    // Non-contiguous transposed and reversed views encode in logical row-major order.
    let transposed = f.view().reversed_axes();
    let t_bytes = host_to_bytes(transposed);
    assert_eq!(
        bytes_to_host::<f32>(&t_bytes, vec![2, 2]).unwrap(),
        arr2(&[[1.5_f32, 3.0], [-2.25, 0.0]]).into_dyn()
    );
    let rev_src = arr1(&[10_i32, 20, 30, 40]);
    let rev = rev_src.slice(s![..;-1]).into_dyn();
    assert_eq!(
        bytes_to_host::<i32>(&host_to_bytes(rev), vec![4]).unwrap(),
        arr1(&[40_i32, 30, 20, 10]).into_dyn()
    );

    let i = arr1(&[-10_i32, 0, 42]).into_dyn();
    let i_back = bytes_to_host::<i32>(&host_to_bytes(i.view()), vec![3]).unwrap();
    assert_eq!(i_back, i);

    let b = arr1(&[true, false]).into_dyn();
    let b_back = bytes_to_host::<bool>(&host_to_bytes(b.view()), vec![2]).unwrap();
    assert_eq!(b_back, b);
    // Foreign non-0/1 predicate bytes normalize safely to `bool` without UB.
    assert_eq!(
        bytes_to_host::<bool>(&[0_u8, 2, 255], vec![3]).unwrap(),
        arr1(&[false, true, true]).into_dyn()
    );

    // Complex, 0-D scalar, and empty shapes.
    let c64 = arr1(&[Complex32::new(1.5, -2.5)]).into_dyn();
    assert_eq!(
        bytes_to_host::<Complex32>(&host_to_bytes(c64.view()), vec![1]).unwrap(),
        c64
    );
    let c128 = arr1(&[Complex64::new(-3.25, 4.75)]).into_dyn();
    assert_eq!(
        bytes_to_host::<Complex64>(&host_to_bytes(c128.view()), vec![1]).unwrap(),
        c128
    );
    let scalar = arr0(7.5_f32).into_dyn();
    assert_eq!(
        bytes_to_host::<f32>(&host_to_bytes(scalar.view()), vec![]).unwrap(),
        scalar
    );
    let empty = ArrayD::<f32>::from_shape_vec(IxDyn(&[2, 0, 3]), Vec::new()).unwrap();
    assert!(host_to_bytes(empty.view()).is_empty());
    let empty_back = bytes_to_host::<f32>(&[], vec![2, 0, 3]).unwrap();
    assert_eq!(empty_back.shape(), &[2, 0, 3]);
    assert!(empty_back.is_empty());

    assert!(bytes_to_host::<f32>(&[0u8; 3], vec![2]).is_err());
}

#[test]
fn transfer_guards_enforce_allow_disallow_and_explicit_scopes() {
    struct GuardReset {
        h2d: Option<TransferGuardLevel>,
        d2d: Option<TransferGuardLevel>,
        d2h: Option<TransferGuardLevel>,
        exp_put: bool,
        exp_get: bool,
    }
    impl Drop for GuardReset {
        fn drop(&mut self) {
            let tls = guard_lib::thread_local_state();
            tls.set_host_to_device(self.h2d);
            tls.set_device_to_device(self.d2d);
            tls.set_device_to_host(self.d2h);
            tls.set_explicit_device_put(self.exp_put);
            tls.set_explicit_device_get(self.exp_get);
        }
    }

    let tls = guard_lib::thread_local_state();
    let _reset = GuardReset {
        h2d: tls.host_to_device(),
        d2d: tls.device_to_device(),
        d2h: tls.device_to_host(),
        exp_put: tls.explicit_device_put(),
        exp_get: tls.explicit_device_get(),
    };
    tls.set_explicit_device_put(false);
    tls.set_explicit_device_get(false);

    // Default / Allow allows implicit transfers.
    tls.set_host_to_device(Some(TransferGuardLevel::Allow));
    tls.set_device_to_device(Some(TransferGuardLevel::Allow));
    tls.set_device_to_host(Some(TransferGuardLevel::Allow));
    check_transfer_guard_host_to_device(&[4], DType::Float32).unwrap();
    check_transfer_guard_device_to_device(&[4], DType::Float32).unwrap();
    check_transfer_guard_device_to_host(&[4], DType::Float32).unwrap();

    // Disallow blocks implicit transfers but allows explicit scopes.
    tls.set_host_to_device(Some(TransferGuardLevel::Disallow));
    tls.set_device_to_device(Some(TransferGuardLevel::Disallow));
    tls.set_device_to_host(Some(TransferGuardLevel::Disallow));
    assert!(
        check_transfer_guard_host_to_device(&[4], DType::Float32)
            .unwrap_err()
            .to_string()
            .contains("Disallowed host-to-device transfer")
    );
    assert!(
        check_transfer_guard_device_to_device(&[4], DType::Float32)
            .unwrap_err()
            .to_string()
            .contains("Disallowed device-to-device transfer")
    );
    assert!(
        check_transfer_guard_device_to_host(&[4], DType::Float32)
            .unwrap_err()
            .to_string()
            .contains("Disallowed device-to-host transfer")
    );
    tls.set_explicit_device_put(true);
    tls.set_explicit_device_get(true);
    check_transfer_guard_host_to_device(&[4], DType::Float32).unwrap();
    check_transfer_guard_device_to_device(&[4], DType::Float32).unwrap();
    check_transfer_guard_device_to_host(&[4], DType::Float32).unwrap();

    // DisallowExplicit blocks both implicit and explicit transfers.
    tls.set_host_to_device(Some(TransferGuardLevel::DisallowExplicit));
    tls.set_device_to_device(Some(TransferGuardLevel::DisallowExplicit));
    tls.set_device_to_host(Some(TransferGuardLevel::DisallowExplicit));
    assert!(check_transfer_guard_host_to_device(&[4], DType::Float32).is_err());
    assert!(check_transfer_guard_device_to_device(&[4], DType::Float32).is_err());
    assert!(check_transfer_guard_device_to_host(&[4], DType::Float32).is_err());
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
    let a_host = arr1(&[1.0_f32, 2.0, 3.0, 4.0]).into_dyn();
    let b_host = arr1(&[10.0_f32, 20.0, 30.0, 40.0]).into_dyn();
    let a_dev = host_to_device(&backend.client, device, a_host.view()).expect("upload a");
    let b_dev = host_to_device(&backend.client, device, b_host.view()).expect("upload b");
    let outputs = execute_compiled(&loaded, &[&a_dev, &b_dev], Some(device)).expect("execute");
    assert_eq!(outputs.len(), 1);
    let out_host = device_to_host::<f32>(&outputs[0]).expect("download output");
    assert_eq!(out_host, arr1(&[11.0_f32, 22.0, 33.0, 44.0]).into_dyn());
    // Safe dtype check rejects wrong target element type.
    assert!(device_to_host::<i32>(&outputs[0]).is_err());

    // Strided, empty, bool, and device-to-device round-trips on live PJRT.
    let mat = arr2(&[[1.0_f32, 2.0], [3.0, 4.0]]).into_dyn();
    let mat_t = device_put(&backend.client, device, mat.view().reversed_axes()).expect("strided put");
    assert_eq!(
        device_get::<f32>(&mat_t).expect("strided get"),
        arr2(&[[1.0_f32, 3.0], [2.0, 4.0]]).into_dyn()
    );
    let empty = ArrayD::<f32>::from_shape_vec(IxDyn(&[2, 0, 3]), Vec::new()).unwrap();
    let empty_dev = device_put(&backend.client, device, empty.view()).expect("empty put");
    let empty_back = device_get::<f32>(&empty_dev).expect("empty get");
    assert_eq!(empty_back.shape(), &[2, 0, 3]);
    let flags = arr1(&[true, false, true]).into_dyn();
    let flags_dev = device_put(&backend.client, device, flags.view()).expect("bool put");
    assert_eq!(device_get::<bool>(&flags_dev).expect("bool get"), flags);
    let same_dev = device_to_device(&backend.client, device, &a_dev).expect("same-device reuse");
    assert_eq!(device_to_host::<f32>(&same_dev).expect("same-device get"), a_host);
    let devices = backend.local_devices().expect("local devices");
    if devices.len() >= 2 {
        let moved = device_to_device(&backend.client, &devices[1], &a_dev).expect("d2d copy");
        assert_eq!(device_to_host::<f32>(&moved).expect("d2d get"), a_host);
    }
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
    assert!(bytes_to_host::<u8>(&[], vec![usize::MAX, 2]).is_err());
}
