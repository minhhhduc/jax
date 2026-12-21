use std::sync::Arc;

use jax::_src::callback::{CallbackKind, CallbackSpec, io_callback, pure_callback};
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
fn callback_frontend_descriptor_validates_and_forwards() {
    let callback = Arc::new(|args: &[CoreIrValue]| Ok(args.to_vec()));
    let descriptor = pure_callback(callback.clone(), vec![result_spec()], Some("expand_dims".into()))
        .unwrap();
    assert_eq!(descriptor.spec.kind, CallbackKind::Pure);
    assert_eq!(descriptor.spec.vmap_method.as_deref(), Some("expand_dims"));
    assert_eq!(descriptor.result_shape_dtypes().len(), 1);

    let value: CoreIrValue = Arc::new(7_i32);
    assert_eq!(
        *descriptor.invoke(std::slice::from_ref(&value)).unwrap()[0]
            .downcast_ref::<i32>()
            .unwrap(),
        7
    );
    assert!(pure_callback(callback.clone(), vec![result_spec()], Some("bad".into())).is_err());

    let ordered = io_callback(callback, vec![result_spec()], true);
    assert_eq!(ordered.spec.kind, CallbackKind::Io);
    assert!(ordered.spec.ordered);
    assert_eq!(CallbackSpec::debug().kind, CallbackKind::Debug);
}
