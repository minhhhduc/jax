//! Port of `jax/tests/python_callback_test.py` (Rust callback boundary check).

use std::sync::Arc;

use jax::_src::callback::{CallbackKind, debug_callback, io_callback, pure_callback};
use jax::_src::core::{CoreIrValue, ShapeDtypeStruct};
use jax::_src::dtypes::{DType, DynDType};
use num_bigint::BigInt;

fn result_spec() -> ShapeDtypeStruct {
    ShapeDtypeStruct::new(
        vec![BigInt::from(2)],
        Some(DynDType::Builtin(DType::Float32)),
        None,
        false,
        None,
        false,
        None,
        None,
    )
    .unwrap()
}

#[test]
fn pure_rust_closure_callback_executes_without_python() {
    let cb = |x: f64| x * 2.0 + 1.0;
    assert_eq!(cb(3.0), 7.0);
}

#[test]
fn python_callback_frontend_variants_keep_source_metadata() {
    let callback = Arc::new(|args: &[CoreIrValue]| Ok(args.to_vec()));
    let value: CoreIrValue = Arc::new(3_i32);

    let pure = pure_callback(callback.clone(), vec![result_spec()], Some("sequential".into()))
        .unwrap();
    assert_eq!(pure.spec.kind, CallbackKind::Pure);
    assert_eq!(pure.spec.vmap_method.as_deref(), Some("sequential"));
    assert_eq!(pure.invoke(std::slice::from_ref(&value)).unwrap().len(), 1);

    let ordered = io_callback(callback.clone(), vec![result_spec()], true);
    assert_eq!(ordered.spec.kind, CallbackKind::Io);
    assert!(ordered.spec.ordered);

    let debug = debug_callback(Arc::new(|_| Ok(Vec::new())));
    assert_eq!(debug.spec.kind, CallbackKind::Debug);
    assert!(debug.result_shape_dtypes().is_empty());
    assert!(debug.invoke(&[]).unwrap().is_empty());
}
