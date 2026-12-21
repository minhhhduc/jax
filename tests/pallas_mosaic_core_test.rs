//! Port checks for the `jax/_src/pallas/mosaic/core.py` data model.

use jax::_src::core::CoreIrError;
use jax::_src::dtypes::DType;
use jax::_src::pallas::mosaic::core::{
    AccMemorySpace, AccessAssumption, AccessAssumptionTransform, CoreType, MemorySpace,
    MemorySpaceValue, SemaphoreType, memory_ref_array_aval, memory_space_to_tpu_memory_space,
    unwrap_core_memory_space,
};
use jax::_src::pallas::core::MemorySpace as PallasMemorySpace;
use jax::_src::state::types::Transform;
use jax::_src::tpu_info::{ChipVersion, TpuInfo};

fn source_error(error: CoreIrError) -> jax::_src::core::SourceError {
    match error {
        CoreIrError::Source(error) => error,
        other => panic!("expected a source error, got {other:?}"),
    }
}

fn tpu_info(num_accumulators: usize) -> TpuInfo {
    TpuInfo {
        chip_version: ChipVersion::TpuV5p,
        generation: 5,
        num_cores: 2,
        num_lanes: 128,
        num_sublanes: 8,
        mxu_column_size: 128,
        num_mxus: 2,
        num_accumulators,
        vmem_capacity_bytes: 0,
        cmem_capacity_bytes: 0,
        smem_capacity_bytes: 0,
        hbm_capacity_bytes: 0,
        mem_bw_bytes_per_second: 0,
        bf16_ops_per_second: 0,
        int8_ops_per_second: 0,
        fp8_ops_per_second: 0,
        int4_ops_per_second: 0,
        sparse_core: None,
    }
}

#[test]
fn memory_spaces_expose_values_and_refs() {
    assert_eq!(MemorySpace::Vmem.value(), "vmem");
    assert_eq!(MemorySpace::Semaphore.value(), "semaphore_mem");
    assert_eq!(MemorySpace::Hbm.memory_kind(), "device");
    let reference = MemorySpace::Vmem.array(&[2, 3], DType::Float32);
    assert_eq!(
        reference.inner_aval().comparison().unwrap().dtype,
        DType::Float32
    );
    let aval = memory_ref_array_aval(&reference).unwrap();
    assert_eq!(
        aval.comparison().unwrap().memory_space,
        jax::_src::core::MemorySpace::Device
    );

    let semaphore = SemaphoreType::Dma.array(&[4]);
    assert_eq!(
        reference_shape(&semaphore),
        vec![num_bigint::BigInt::from(4)]
    );
    assert_eq!(SemaphoreType::Dma.dtype(), jax::_src::pallas::mosaic::core::SemaphoreDType::Dma);
    assert_eq!(
        SemaphoreType::Regular.get_array_aval().unwrap().comparison().unwrap().dtype,
        DType::Int16
    );
}

fn reference_shape(
    reference: &jax::_src::pallas::core::MemoryRef<MemorySpace>,
) -> Vec<num_bigint::BigInt> {
    reference
        .inner_aval()
        .comparison()
        .unwrap()
        .shape
        .clone()
}

#[test]
fn accumulator_refs_validate_against_the_tpu_info() {
    let info = tpu_info(2);
    let space = AccMemorySpace { mxu_id: 1 };
    let reference = space.array(&[16, 128], DType::Float32, &info).unwrap();
    assert_eq!(reference.memory_space(), Some(&MemorySpace::Cmem));
    assert_eq!(space.to_string(), "ACC(mxu_id=1)");

    // Rank, dtype, availability, mxu id, minor dim and major product checks.
    let error = space.array(&[128], DType::Float32, &info).unwrap_err();
    assert!(source_error(error).message().contains("Acc ref must be at least 2D"));
    let error = space.array(&[16, 128], DType::Int8, &info).unwrap_err();
    assert!(source_error(error)
        .message()
        .contains("Acc ref dtype must be float32 or int32"));
    let no_acc = tpu_info(0);
    let error = space.array(&[16, 128], DType::Float32, &no_acc).unwrap_err();
    assert!(source_error(error)
        .message()
        .contains("Accumulators are not available on TPU v5p"));
    let bad_mxu = AccMemorySpace { mxu_id: 2 };
    let error = bad_mxu.array(&[16, 128], DType::Float32, &info).unwrap_err();
    assert!(source_error(error)
        .message()
        .contains("mxu_id must be in [0, 2), got mxu_id=2"));
    let error = space.array(&[16, 64], DType::Float32, &info).unwrap_err();
    assert!(source_error(error)
        .message()
        .contains("minor dimension size of an accumulator ref must be 128 but got 64"));
    let error = space.array(&[15, 128], DType::Float32, &info).unwrap_err();
    assert!(source_error(error)
        .message()
        .contains("product of the major dimensions must be a multiple of 8, but got 15"));
    let error = space
        .array(&[usize::MAX, 2, 128], DType::Float32, &info)
        .unwrap_err();
    assert_eq!(
        source_error(error).class(),
        jax::_src::core::SourceErrorClass::OverflowError
    );
}

#[test]
fn access_assumptions_validate_and_union() {
    assert!(AccessAssumption::new(true, false, false, false).is_ok());
    let error = AccessAssumption::new(true, false, true, false).unwrap_err();
    assert!(source_error(error)
        .message()
        .contains("reference is marked 'no_store' yet also specifies RAW hazard flags"));
    let error = AccessAssumption::new(false, false, true, true).unwrap_err();
    assert!(source_error(error)
        .message()
        .contains("reference specifies both 'no_hazard' and 'no_hazard_no_deps'"));

    let left = AccessAssumption::new(false, true, false, false).unwrap();
    let right = AccessAssumption::new(false, false, false, true).unwrap();
    let union = left.union(right);
    assert!(union.no_bank_conflict && union.no_hazard_no_deps);
    assert!(!union.no_store && !union.no_hazard);

    let transform = AccessAssumptionTransform { assumption: left };
    let aval = MemorySpace::Vmem.array(&[2], DType::Float32);
    assert!(transform.transform_type(aval.inner_aval()).is_ok());
    assert!(transform.undo(aval.inner_aval()).is_ok());
}

#[test]
fn memory_spaces_convert_for_each_core_type() {
    use MemorySpaceValue as V;
    assert_eq!(
        memory_space_to_tpu_memory_space(&V::None, CoreType::Tc).unwrap(),
        V::Pallas(PallasMemorySpace::Any)
    );
    assert_eq!(
        memory_space_to_tpu_memory_space(&V::None, CoreType::ScScalarSubcore).unwrap(),
        V::Mosaic(MemorySpace::Hbm)
    );
    assert_eq!(
        memory_space_to_tpu_memory_space(&V::Pallas(PallasMemorySpace::Default), CoreType::Tc)
            .unwrap(),
        V::Mosaic(MemorySpace::Vmem)
    );
    assert_eq!(
        memory_space_to_tpu_memory_space(
            &V::Pallas(PallasMemorySpace::Default),
            CoreType::ScScalarSubcore
        )
        .unwrap(),
        V::Mosaic(MemorySpace::Smem)
    );
    assert_eq!(
        memory_space_to_tpu_memory_space(&V::Pallas(PallasMemorySpace::Error), CoreType::Tc)
            .unwrap(),
        V::Mosaic(MemorySpace::Smem)
    );
    assert_eq!(
        memory_space_to_tpu_memory_space(&V::Aval(jax::_src::core::MemorySpace::Host), CoreType::Tc)
            .unwrap(),
        V::Aval(jax::_src::core::MemorySpace::Host)
    );

    // A core-wrapped space unwraps only for its own core type.
    let wrapped = V::CoreWrapped {
        memory_space: Box::new(V::Mosaic(MemorySpace::Vmem)),
        mesh_core_type: Some(CoreType::Tc),
    };
    assert_eq!(
        memory_space_to_tpu_memory_space(&wrapped, CoreType::Tc).unwrap(),
        V::Mosaic(MemorySpace::Vmem)
    );
    assert_eq!(
        memory_space_to_tpu_memory_space(&wrapped, CoreType::ScVectorSubcore).unwrap(),
        wrapped
    );
    assert_eq!(
        unwrap_core_memory_space(wrapped.clone()),
        V::Mosaic(MemorySpace::Vmem)
    );
}
