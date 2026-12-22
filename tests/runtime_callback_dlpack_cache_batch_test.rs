use std::sync::Arc;

use jax::_src::buffer_callback::{
    BufferCallbackOptions, buffer_callback,
};
use jax::_src::callback::{debug_callback, io_callback, pure_callback};
use jax::_src::compilation_cache::{
    combine_executable_and_time, extract_executable_and_time,
};
use jax::_src::core::{CoreIrValue, ShapeDtypeStruct};
use jax::_src::dlpack::{DLPACK_VERSION, MIN_DLPACK_VERSION, validate_max_version};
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
fn callback_and_buffer_descriptors_preserve_frontend_contracts() {
    let callback = Arc::new(|args: &[CoreIrValue]| Ok(args.to_vec()));
    assert_eq!(debug_callback(callback.clone()).result_shape_dtypes().len(), 0);
    assert!(io_callback(callback.clone(), vec![result_spec()], true).spec.ordered);
    assert!(pure_callback(callback, vec![result_spec()], Some("bad".into())).is_err());

    let called = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let called_for_callback = Arc::clone(&called);
    let descriptor = buffer_callback(
        Arc::new(move || {
            called_for_callback.store(true, std::sync::atomic::Ordering::SeqCst);
            Ok(())
        }),
        vec![result_spec()],
        BufferCallbackOptions::new(true, true),
        [(0, 0)],
    )
    .unwrap();
    assert!(descriptor.options.has_side_effect());
    descriptor.validate_input_count(1).unwrap();
    descriptor.invoke().unwrap();
    assert!(called.load(std::sync::atomic::Ordering::SeqCst));
}

#[test]
fn dlpack_version_and_compilation_cache_packing_are_source_compatible() {
    assert!(DLPACK_VERSION >= MIN_DLPACK_VERSION);
    validate_max_version(Some(DLPACK_VERSION)).unwrap();
    assert!(validate_max_version(Some((0, 4))).is_err());
    let entry = combine_executable_and_time(b"executable", 1234);
    assert_eq!(extract_executable_and_time(&entry).unwrap(), (b"executable".to_vec(), 1234));
    assert!(extract_executable_and_time(&[1, 2]).is_err());
}
