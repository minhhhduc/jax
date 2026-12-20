//! Port checks for `jax/_src/pallas/mosaic/sc_core.py`.

use jax::_src::core::{AbstractValueRef, CoreIrError, ShapedArray, SourceError};
use jax::_src::dtypes::DType;
use jax::_src::pallas::mosaic::core::{GridDimensionSemantics, MemorySpace, MemorySpaceValue, TensorCoreMesh};
use jax::_src::pallas::mosaic::sc_core::{
    Indices, MeshKind, ScalarSubcoreMesh, SharedMemRefSliceTransform, VectorSubcoreMesh,
    get_sparse_core_info, supported_shapes,
};
use jax::_src::state::types::Transform;
use jax::_src::tpu_info::SparseCoreInfo;

fn source_error(error: CoreIrError) -> SourceError {
    match error {
        CoreIrError::Source(error) => error,
        other => panic!("expected a source error, got {other:?}"),
    }
}

fn v5p_sparse_core() -> SparseCoreInfo {
    SparseCoreInfo {
        num_cores: 4,
        num_subcores: 16,
        num_lanes: 8,
        vmem_capacity_bytes: 512 * 1024,
        dma_granule_size_bytes: 32,
    }
}

fn scalar_mesh() -> ScalarSubcoreMesh {
    ScalarSubcoreMesh {
        axis_name: "core".to_owned(),
        num_cores: 4,
    }
}

fn vector_mesh() -> VectorSubcoreMesh {
    VectorSubcoreMesh {
        core_axis_name: "core".to_owned(),
        subcore_axis_name: "subcore".to_owned(),
        num_cores: 4,
        num_subcores: 16,
    }
}

#[test]
fn meshes_expose_the_source_properties() {
    let scalar = scalar_mesh();
    assert_eq!(
        scalar.core_type(),
        jax::_src::pallas::mosaic::core::CoreType::ScScalarSubcore
    );
    assert_eq!(scalar.shape(), vec![("core".to_owned(), 4)]);
    assert_eq!(scalar.size(), 4);
    assert_eq!(scalar.dimension_semantics(), vec![GridDimensionSemantics::CoreParallel]);
    assert!(!scalar.discharges_effect());
    assert_eq!(scalar.default_memory_space(), MemorySpaceValue::Mosaic(MemorySpace::Hbm));
    assert_eq!(scalar.supported_memory_spaces().len(), 3);

    let vector = vector_mesh();
    assert_eq!(vector.size(), 64);
    assert_eq!(
        vector.dimension_semantics(),
        vec![GridDimensionSemantics::CoreParallel, GridDimensionSemantics::SubcoreParallel]
    );
    assert_eq!(vector.supported_memory_spaces().len(), 4);
    assert!(!vector.discharges_effect());

    let tensor = TensorCoreMesh {
        axis_name: "tc".to_owned(),
        num_cores: 2,
    };
    assert_eq!(tensor.shape(), vec![("tc".to_owned(), 2)]);
    assert!(tensor.check_is_compatible_with(&tensor).unwrap());
    let other_tensor = TensorCoreMesh {
        axis_name: "tc2".to_owned(),
        num_cores: 2,
    };
    assert!(source_error(tensor.check_is_compatible_with(&other_tensor).unwrap_err())
        .message()
        .contains("You can't use two different TensorCoreMeshes."));
}

#[test]
fn compatibility_rules_name_axes() {
    let scalar = scalar_mesh();
    assert!(scalar.check_is_compatible_with(MeshKind::Vector(&vector_mesh())).unwrap());
    let mismatched = VectorSubcoreMesh {
        core_axis_name: "other".to_owned(),
        ..vector_mesh()
    };
    assert!(source_error(
        scalar.check_is_compatible_with(MeshKind::Vector(&mismatched)).unwrap_err()
    )
    .message()
    .contains("should have the same core axis name and number of cores"));

    let tensor = TensorCoreMesh {
        axis_name: "core".to_owned(),
        num_cores: 2,
    };
    assert!(source_error(scalar.check_is_compatible_with(MeshKind::TensorCore(&tensor)).unwrap_err())
        .message()
        .contains("should have a different axis name from the TensorCoreMesh"));
    let ok_tensor = TensorCoreMesh {
        axis_name: "tc".to_owned(),
        num_cores: 2,
    };
    assert!(scalar.check_is_compatible_with(MeshKind::TensorCore(&ok_tensor)).unwrap());

    let vector = vector_mesh();
    assert!(vector.check_is_compatible_with(MeshKind::Scalar(&scalar_mesh())).unwrap());
    assert!(source_error(vector.check_is_compatible_with(MeshKind::Scalar(&ScalarSubcoreMesh {
        axis_name: "wrong".to_owned(),
        num_cores: 4,
    }))
    .unwrap_err())
    .message()
    .contains("ScalarSubcoreMesh"));
    assert!(vector.check_is_compatible_with(MeshKind::TensorCore(&ok_tensor)).unwrap());
}

#[test]
fn sparse_core_info_and_supported_shapes() {
    let info = v5p_sparse_core();
    assert_eq!(get_sparse_core_info(Some(&info)).unwrap().num_subcores, 16);
    assert!(source_error(get_sparse_core_info(None).unwrap_err())
        .message()
        .contains("The current TPU does not have SparseCores"));

    assert_eq!(supported_shapes(DType::Float32, 8).unwrap(), vec![vec![8]]);
    assert_eq!(
        supported_shapes(DType::Float16, 8).unwrap(),
        vec![vec![16], vec![2, 8]]
    );
    assert_eq!(supported_shapes(DType::Int8, 8).unwrap(), vec![vec![32], vec![4, 8]]);
    assert!(source_error(supported_shapes(DType::Float64, 8).unwrap_err())
        .message()
        .contains("Unsupported dtype: float64"));
    let overflow = source_error(supported_shapes(DType::Int8, usize::MAX).unwrap_err());
    assert_eq!(overflow.class(), jax::_src::core::SourceErrorClass::OverflowError);
}

#[test]
fn indices_pretty_print_and_shared_mem_ref_slice() {
    let values = AbstractValueRef::new(ShapedArray::new(
        vec![num_bigint::BigInt::from(4)],
        DType::Int32,
        false,
    ));
    let indices = Indices {
        values: values.clone(),
        ignored_value: None,
    };
    assert_eq!(indices.pretty_print("idx"), "idx");
    let indices = Indices {
        values,
        ignored_value: Some(3),
    };
    assert_eq!(indices.pretty_print("idx"), "idx~3");

    let transform = SharedMemRefSliceTransform;
    let context = jax::_src::core::JaxprPpContext::new(None);
    assert_eq!(
        format!("{:?}", transform.pretty_print(&context)),
        format!("{:?}", jax::_src::pretty_printer::text("{shared_memref_slice}", None, None, None))
    );
    let aval = AbstractValueRef::new(ShapedArray::new(
        vec![num_bigint::BigInt::from(2), num_bigint::BigInt::from(32)],
        DType::Float32,
        false,
    ));
    // No sparse-core information is reachable in this environment, so the
    // transform reports the device boundary.
    assert!(source_error(transform.transform_type(&aval).unwrap_err())
        .message()
        .contains("The current TPU does not have SparseCores"));
}
