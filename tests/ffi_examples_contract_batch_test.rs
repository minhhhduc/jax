#[path = "../examples/ffi/src/jax_ffi_example/mod.rs"]
mod jax_ffi_example;

use std::collections::BTreeMap;

use jax::_src::core::{CoreIrError, SourceErrorClass};
use jax::_src::dtypes::DType;
use jax::ffi::lookup_ffi_target;
use jax_ffi_example::{ArraySpec, Attribute};

#[test]
fn cpu_examples_preserve_registration_attributes_and_aliasing() {
    jax_ffi_example::cpu_examples::register();
    assert!(lookup_ffi_target("array_attr").is_some());
    let call = jax_ffi_example::cpu_examples::array_attr(5).unwrap();
    assert_eq!(call.descriptor.options.target_name, "array_attr");
    assert_eq!(call.platform, None);
    assert_eq!(call.attributes["array"], Attribute::I32Array(vec![0, 1, 2, 3, 4]));
    assert_eq!(call.outputs, vec![ArraySpec::new([], DType::Int32)]);

    let mut attrs = BTreeMap::new();
    attrs.insert("secret".to_owned(), Attribute::I32(5));
    attrs.insert("a_string".to_owned(), Attribute::String("hello".to_owned()));
    assert_eq!(jax_ffi_example::cpu_examples::dictionary_attr(&attrs).unwrap().outputs.len(), 2);
    assert!(jax_ffi_example::cpu_examples::dictionary_attr(&BTreeMap::new()).unwrap_err().to_string().contains("Unexpected attribute"));
    let bad = BTreeMap::from([(String::from("secret"), Attribute::String("bad".to_owned()))]);
    assert!(matches!(
        jax_ffi_example::cpu_examples::dictionary_attr(&bad).unwrap_err(),
        CoreIrError::Source(error) if error.class() == SourceErrorClass::ValueError
    ));

    let x = ArraySpec::new([2, 3], DType::Float32);
    let alias = jax_ffi_example::cpu_examples::aliasing(&x).unwrap();
    assert_eq!(alias.descriptor.aliases, vec![(0, 0)]);
    assert_eq!(alias.outputs, vec![x]);
    let counter = jax_ffi_example::cpu_examples::counter(7).unwrap();
    assert_eq!(counter.attributes["index"], Attribute::I64(7));
}

#[test]
fn rms_norm_keeps_static_eps_vmap_and_backward_shapes() {
    jax_ffi_example::rms_norm::register();
    assert_eq!(jax_ffi_example::rms_norm::NONDIFF_ARGNUMS, &[1]);
    let x = ArraySpec::new([4, 8], DType::Float32);
    let call = jax_ffi_example::rms_norm::rms_norm(&x, 1e-5).unwrap();
    assert_eq!(call.platform, None);
    assert_eq!(call.descriptor.options.vmap_method.as_deref(), Some("broadcast_all"));
    assert_eq!(call.attributes["eps"], Attribute::F32(1e-5_f32));
    let (fwd, residual) = jax_ffi_example::rms_norm::rms_norm_fwd(&x, 1e-5).unwrap();
    assert_eq!(fwd.outputs, vec![x.clone(), ArraySpec::new([4], DType::Float32)]);
    let bwd = jax_ffi_example::rms_norm::rms_norm_bwd(1e-5, &residual, &x).unwrap();
    assert_eq!(bwd.descriptor.options.target_name, "rms_norm_bwd");
    let bad = ArraySpec::new([4, 7], DType::Float32);
    assert!(jax_ffi_example::rms_norm::rms_norm_bwd(1e-5, &residual, &bad).is_err());
}

#[test]
fn cuda_and_gpu_examples_validate_frontend_contracts_only() {
    jax_ffi_example::cuda_examples::register();
    jax_ffi_example::gpu_examples::register();
    let a = ArraySpec::new([2, 3], DType::Float32);
    let (fwd, residual) = jax_ffi_example::cuda_examples::foo_fwd(&a, &a).unwrap();
    assert_eq!(fwd.attributes["n"], Attribute::U64(6));
    assert_eq!(fwd.descriptor.options.target_name, "foo-fwd");
    assert_eq!(jax_ffi_example::cuda_examples::foo_bwd(&residual, &a).unwrap().descriptor.options.target_name, "foo-bwd");
    assert_eq!(jax_ffi_example::gpu_examples::read_state().unwrap().outputs, vec![ArraySpec::new([], DType::Int32)]);
    let wrong = ArraySpec::new([2, 3], DType::Float64);
    assert!(jax_ffi_example::cuda_examples::foo(&a, &wrong).is_err());
}
