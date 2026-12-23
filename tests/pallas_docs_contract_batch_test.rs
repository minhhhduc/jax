use jax::docs::pallas as docs;

#[test]
fn pallas_docs_cover_the_complete_directory_contract() {
    let contract = docs::docs_contract();
    assert!(contract.grid_and_block_specs && contract.refs_and_memory_spaces);
    assert!(contract.async_operations && contract.software_pipelining);
    assert!(contract.gpu_pipeline_boundary && contract.tpu_pipeline_boundary);
    assert!(contract.sparse_prefetch && contract.sparsecore_boundary);
    assert_eq!(docs::PALLAS_DOCS.len(), 17);
    assert!(docs::NOTEBOOK_EXPORTS.contains(&"pallas_call"));
    assert_eq!(docs::native_boundaries().len(), 4);
}

#[test]
fn pallas_docs_reuse_grid_block_and_pipeline_validation() {
    assert_eq!(docs::grid_program_count(&[4, 2, 3]).unwrap(), 24);
    let spec = docs::block_spec(&[8, 16], docs::MemorySpace::Any);
    docs::validate_block_spec(&spec, "x", &[32, 64]).unwrap();
    assert!(docs::validate_block_spec(&spec, "x", &[32]).is_err());
    assert_eq!(docs::MemorySpace::Any.value(), "any");
    assert!(docs::Buffered::with_count(docs::BufferCount::Single(2)).is_ok());
}

#[test]
fn pallas_docs_preserve_gpu_tpu_and_sparsecore_provider_names() {
    assert_eq!(docs::mosaic_gpu::GMEM.as_str(), "gmem");
    assert_eq!(docs::mosaic_gpu::SMEM.as_str(), "smem");
    assert_eq!(docs::tpu::HBM.value(), "hbm");
    assert_eq!(docs::tpu::VMEM.value(), "vmem");
    assert!(docs::tpu_sc::TPU_SC_PUBLIC_EXPORTS.contains(&"get_sparse_core_info"));
}
