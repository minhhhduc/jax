use std::sync::Arc;

use jax::docs::docs_101 as docs;

#[test]
fn docs_101_directory_contract_is_complete() {
    let contract = docs::docs_101_contract();
    assert!(contract.arrays && contract.default_dtypes && contract.rusttrees);
    assert!(contract.random && contract.state);
    assert_eq!(docs::DOCS_101.len(), 5);
    assert!(docs::docs_101_exported("Array"));
    assert!(docs::docs_101_exported("jax.random.split"));
    assert!(docs::docs_101_exported("jax.new_ref"));
}

#[test]
fn docs_101_reuses_array_dtype_rusttree_and_random_contracts() {
    let host = ndarray::array![1.0_f32, 2.0, 3.0].into_dyn();
    let array = docs::Array::from_host(host.view()).unwrap();
    assert_eq!(array.shape(), &[3]);
    assert_eq!(array.dtype(), docs::DType::Float32);
    assert_eq!(array.size(), 3);
    assert!(array.is_on_device());
    assert_eq!(array.to_host::<f32>().unwrap(), host);

    let config = docs::default_dtype_config();
    assert!(!config.enable_x64);
    assert_eq!(docs::default_int_dtype(&config), docs::DType::Int32);
    assert_eq!(docs::default_float_dtype(&config), docs::DType::Float32);
    assert_eq!(docs::DType::parse("float32"), Some(docs::DType::Float32));
    assert_eq!(
        docs::promote_types(
            &config,
            docs::DTypeInput::Strong(docs::DType::Int32),
            docs::DTypeInput::Strong(docs::DType::Float32),
        )
        .unwrap(),
        docs::DType::Float32
    );

    let leaf = Arc::new(7_i32) as docs::RustTreeValue;
    let tree = Arc::new(docs::RustTreeList(vec![leaf.clone()])) as docs::RustTreeValue;
    let (leaves, treedef) = docs::flatten(&tree, None).unwrap();
    assert_eq!(leaves.len(), 1);
    assert_eq!(treedef.num_leaves(), 1);
    assert_eq!(docs::leaves(&tree, None).unwrap().len(), 1);
    assert!(docs::unflatten(&treedef, leaves).is_ok());

    let key = docs::random_key(42).unwrap();
    assert_eq!(docs::key_shape(), &[2]);
    assert_eq!(docs::keys_shape(&key).unwrap(), Vec::<usize>::new());
    let children = docs::split(&key, &[3]).unwrap();
    assert_eq!(docs::keys_shape(&children).unwrap(), vec![3]);
    assert!(docs::fold_in(&key, 1).is_ok());
}

#[test]
fn docs_101_reuses_ref_and_state_contracts() {
    let reference = docs::new_ref(1_i32, Some(docs::MemorySpace::Host), None, false).unwrap();
    assert_eq!(docs::get(&reference, None).unwrap(), 1);
    docs::set(&reference, None, 2).unwrap();
    docs::addupdate(&reference, None, 3).unwrap();
    assert_eq!(docs::freeze(&reference).unwrap(), 5);
    assert!(!reference.is_alive());
    assert!(docs::get(&reference, None).is_err());
}
