use jax::docs::docs_501 as docs;

#[test]
fn docs_501_directory_contract_is_complete() {
    let contract = docs::docs_501_contract();
    assert!(contract.persistent_compilation_cache && contract.cache_key_contract);
    assert!(contract.multi_process_cache && contract.distributed_data_loading);
    assert!(contract.data_parallelism && contract.model_parallelism);
    assert!(contract.process_initialization && contract.global_mesh);
    assert!(contract.addressable_data && contract.native_backend_boundary);
    assert_eq!(docs::DOCS_501.len(), 3);
    assert!(docs::docs_501_exported("jax.distributed.initialize"));
    assert!(docs::docs_501_exported("jax.make_array_from_process_local_data"));
    assert!(docs::docs_501_exported("jax.sharding.NamedSharding"));
}

#[test]
fn compilation_cache_contract_preserves_state_key_and_payload_boundaries() {
    docs::set_cache_dir("target/docs-501-cache");
    assert_eq!(
        docs::cache_dir(),
        Some(std::path::PathBuf::from("target/docs-501-cache"))
    );
    let cache = docs::MemoryCache::new();
    docs::put(&cache, "program", b"executable").unwrap();
    assert_eq!(
        docs::get(&cache, "program").unwrap().as_deref(),
        Some(b"executable".as_slice())
    );
    let packed = docs::combine_executable_and_time(b"hlo", 17);
    assert_eq!(docs::extract_executable_and_time(&packed).unwrap(), (b"hlo".to_vec(), 17));
    assert!(!docs::compute_cache_key("hlo", "cpu", "").is_empty());
    docs::reset_cache();
    assert!(!docs::is_initialized());
}

#[test]
fn process_and_data_loading_contracts_preserve_local_shape_and_dtype_checks() {
    docs::shutdown();
    assert_eq!(docs::process_index(), 0);
    assert_eq!(docs::process_count(), 1);
    docs::initialize(Some("127.0.0.1:12345".to_owned()), 2, 1).unwrap();
    assert!(!docs::is_primary_process());
    assert_eq!(docs::process_index(), 1);
    assert_eq!(docs::process_count(), 2);
    assert_eq!(docs::current_state().unwrap().process_id, 1);

    let host = docs::NdArrayValue::from_vec_f32(vec![0.0, 1.0, 2.0, 3.0])
        .reshape(&[2, 2])
        .unwrap();
    let array = docs::Array::from_host(host);
    assert_eq!(array.shape(), &[2, 2]);
    assert!(array.is_fully_addressable().unwrap());
    docs::validate_per_device_array_contract(
        &[(&[2, 2][..], array.dtype()), (&[2, 2][..], array.dtype())],
        &[2, 2],
        array.dtype(),
    )
    .unwrap();
    assert_eq!(docs::process_allgather_f64(&[1.0, 2.0]), vec![vec![1.0, 2.0]; 2]);
    docs::shutdown();
}
