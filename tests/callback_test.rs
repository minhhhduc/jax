use std::sync::Arc;

use jax::_src::callback::{
    CallbackKind, CallbackSpec, io_callback, io_callback_jvp_error,
    io_callback_transpose_error, pure_callback, pure_callback_jvp_error,
    pure_callback_transpose_error, validate_io_callback_vmap,
};
use jax::_src::core::{CoreIrError, CoreIrValue, ShapeDtypeStruct, SourceError, SourceErrorClass};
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
    let invalid = pure_callback(callback.clone(), vec![result_spec()], Some("bad".into()))
        .err()
        .unwrap();
    assert_eq!(invalid.source_class(), Some(SourceErrorClass::ValueError));
    assert!(invalid.to_string().contains("must be on of the allowed methods"));

    let ordered = io_callback(callback, vec![result_spec()], true);
    assert_eq!(ordered.spec.kind, CallbackKind::Io);
    assert!(ordered.spec.ordered);
    assert_eq!(CallbackSpec::debug().kind, CallbackKind::Debug);
}

#[test]
fn callback_frontend_preserves_output_count_and_callback_errors() {
    let value: CoreIrValue = Arc::new(7_i32);
    let descriptor = pure_callback(
        Arc::new(|_| Ok(Vec::new())),
        vec![result_spec()],
        None,
    )
    .unwrap();
    let error = match descriptor.invoke(std::slice::from_ref(&value)) {
        Ok(_) => panic!("callback unexpectedly returned the wrong output count"),
        Err(error) => error,
    };
    assert_eq!(error.source_class(), Some(SourceErrorClass::RuntimeError));
    assert!(error.to_string().contains("Expected: 1, Actual: 0"));

    let descriptor = pure_callback(
        Arc::new(|_| {
            Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::RuntimeError,
                "callback failed",
            )))
        }),
        Vec::new(),
        None,
    )
    .unwrap();
    let error = match descriptor.invoke(&[]) {
        Ok(_) => panic!("callback unexpectedly succeeded"),
        Err(error) => error,
    };
    assert_eq!(error.to_string(), "callback failed");
}

#[test]
fn callback_frontend_preserves_transform_restrictions() {
    assert!(pure_callback_jvp_error().to_string().contains("do not support JVP"));
    assert!(pure_callback_transpose_error()
        .to_string()
        .contains("do not support transpose"));
    assert_eq!(io_callback_jvp_error().to_string(), "IO callbacks do not support JVP.");
    assert_eq!(
        io_callback_transpose_error().to_string(),
        "IO callbacks do not support transpose."
    );
    assert!(validate_io_callback_vmap(false).is_ok());
    assert_eq!(
        validate_io_callback_vmap(true).unwrap_err().to_string(),
        "Cannot `vmap` ordered IO callback."
    );
}
