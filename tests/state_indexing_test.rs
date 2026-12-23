//! Tests for `src/_src/state/indexing.rs` (`NDIndexer`, `DShapedArray`).

use std::sync::Arc;

use num_bigint::BigInt;

use jax::_src::core::{
    AbstractValue, AbstractValueRef, CoreIrError, CoreIrValue, JaxprPpContext, MemorySpace,
    PySliceSpec, ShapedArray, SourceErrorClass,
};
use jax::_src::indexing::{DimValue, Slice};
use jax::_src::pretty_printer::OutputFormat;
use jax::_src::pretty_printer::format_doc;
use jax::_src::state::indexing::{
    DShapedArray, DimIndexerInput, IndexerValue, NDIndexer, unpack_ndindexer,
};
use jax::_src::state::types::AbstractRef;

fn dims(values: &[i64]) -> Vec<BigInt> {
    values.iter().map(|value| BigInt::from(*value)).collect()
}

fn scalar(value: i64) -> IndexerValue {
    IndexerValue::new(Arc::new(BigInt::from(value)) as CoreIrValue, Vec::new())
}

fn array_index(shape: &[i64]) -> IndexerValue {
    IndexerValue::new(Arc::new(BigInt::from(0)) as CoreIrValue, dims(shape))
}

fn full(length: i64) -> DimIndexerInput {
    DimIndexerInput::Slice(PySliceSpec::new(
        Some(BigInt::from(0)),
        Some(BigInt::from(length)),
        None,
    ))
}

#[test]
fn from_indices_shape_expands_ellipsis_and_pads() {
    let indexer = NDIndexer::from_indices_shape(
        &[DimIndexerInput::Value(scalar(1)), DimIndexerInput::Ellipsis],
        &dims(&[2, 3, 4]),
    )
    .unwrap();
    assert_eq!(indexer.indices().len(), 3);
    assert!(indexer.validate());

    let padded =
        NDIndexer::from_indices_shape(&[DimIndexerInput::Value(scalar(0))], &dims(&[2, 3]))
            .unwrap();
    assert_eq!(padded.indices().len(), 2);

    let ellipsis_error = NDIndexer::from_indices_shape(
        &[DimIndexerInput::Ellipsis, DimIndexerInput::Ellipsis],
        &dims(&[2]),
    )
    .unwrap_err();
    assert_eq!(ellipsis_error.class(), SourceErrorClass::ValueError);
    assert_eq!(ellipsis_error.message(), "Only one ellipsis is supported.");

    let too_long = NDIndexer::from_indices_shape(
        &[
            DimIndexerInput::Value(scalar(0)),
            DimIndexerInput::Value(scalar(0)),
        ],
        &dims(&[2]),
    )
    .unwrap_err();
    assert!(
        too_long
            .message()
            .contains("`indices` must not be longer than `shape`")
    );
}

#[test]
fn indexer_validation_reports_source_errors() {
    let out_of_bound_slice = NDIndexer::from_indices_shape(
        &[DimIndexerInput::Slice(PySliceSpec::new(
            Some(BigInt::from(5)),
            None,
            None,
        ))],
        &dims(&[3]),
    )
    .unwrap_err();
    assert_eq!(
        out_of_bound_slice.message(),
        "Out of bound slice: start=3, dim=3."
    );

    let oversized_slice = NDIndexer::from_indices_shape(
        &[DimIndexerInput::DimSlice(
            Slice::new(
                DimValue::Static(BigInt::from(2)),
                DimValue::Static(BigInt::from(3)),
                BigInt::from(2),
            )
            .unwrap(),
        )],
        &dims(&[3]),
    )
    .unwrap_err();
    assert_eq!(
        oversized_slice.message(),
        "Out of bound slice: start=2, size=3, stride=2, dim=3."
    );

    let out_of_bound_index =
        NDIndexer::from_indices_shape(&[DimIndexerInput::Value(scalar(5))], &dims(&[3]))
            .unwrap_err();
    assert_eq!(
        out_of_bound_index.message(),
        "Out of bound indexer: idx=5, dim=3."
    );

    let rank_mismatch = NDIndexer::new(
        vec![jax::_src::state::indexing::DimIndexer::Int(array_index(&[
            2,
        ]))],
        dims(&[4]),
        Vec::new(),
        true,
    )
    .unwrap_err();
    assert!(
        rank_mismatch
            .message()
            .starts_with("Indexer must have rank 1:")
    );

    let broadcast_error = NDIndexer::from_indices_shape(
        &[
            DimIndexerInput::Value(array_index(&[2])),
            DimIndexerInput::Value(array_index(&[3])),
        ],
        &dims(&[4, 4]),
    )
    .unwrap_err();
    assert!(
        broadcast_error
            .message()
            .starts_with("Cannot broadcast shapes for indexing:")
    );

    let length_mismatch = NDIndexer::new(
        vec![jax::_src::state::indexing::DimIndexer::Int(scalar(0))],
        dims(&[2, 3]),
        Vec::new(),
        false,
    )
    .unwrap_err();
    assert!(
        length_mismatch
            .message()
            .starts_with("`indices` must be the same length as `Ref` shape.")
    );
}

#[test]
fn indexer_shapes_follow_contiguity() {
    let contiguous = NDIndexer::from_indices_shape(
        &[
            DimIndexerInput::Value(scalar(1)),
            DimIndexerInput::Slice(PySliceSpec::new(
                Some(BigInt::from(0)),
                Some(BigInt::from(2)),
                None,
            )),
        ],
        &dims(&[2, 3]),
    )
    .unwrap();
    assert_eq!(contiguous.int_indexer_shape(), &[]);
    assert_eq!(contiguous.get_indexer_shape_static().unwrap(), dims(&[2]));

    let broadcasted = NDIndexer::from_indices_shape(
        &[
            DimIndexerInput::Value(array_index(&[2])),
            DimIndexerInput::Value(array_index(&[])),
        ],
        &dims(&[4, 4]),
    )
    .unwrap();
    assert_eq!(
        broadcasted.int_indexer_shape(),
        &[DimValue::Static(BigInt::from(2))]
    );
    assert_eq!(broadcasted.get_indexer_shape_static().unwrap(), dims(&[2]));

    let trivial = NDIndexer::make_trivial_indexer(&dims(&[2, 3])).unwrap();
    assert_eq!(trivial.get_indexer_shape_static().unwrap(), dims(&[2, 3]));

    let dynamic = NDIndexer::from_indices_shape(
        &[
            DimIndexerInput::DimSlice(
                Slice::new(
                    DimValue::Dynamic(Arc::new(BigInt::from(0)) as CoreIrValue),
                    DimValue::Static(BigInt::from(2)),
                    BigInt::from(1),
                )
                .unwrap(),
            ),
            full(3),
        ],
        &dims(&[4, 3]),
    )
    .unwrap();
    // A dynamic start with a static size keeps the output shape static.
    assert!(!dynamic.is_dynamic_size());
    assert_eq!(dynamic.get_indexer_shape_static().unwrap(), dims(&[2, 3]));
}

#[test]
fn pallas_indexing_unpack_preserves_mixed_index_order() {
    let indexer = NDIndexer::from_indices_shape(
        &[
            DimIndexerInput::Value(scalar(1)),
            DimIndexerInput::Slice(PySliceSpec::new(
                Some(BigInt::from(0)),
                Some(BigInt::from(3)),
                None,
            )),
            DimIndexerInput::Value(array_index(&[2])),
        ],
        &dims(&[4, 3, 5]),
    )
    .unwrap();

    let (is_int, slices, ints) = unpack_ndindexer(&indexer);
    assert_eq!(is_int, [true, false, true]);
    assert_eq!(slices.len(), 1);
    assert_eq!(ints.len(), 2);
    assert_eq!(indexer.get_indexer_shape_static().unwrap(), dims(&[2, 3]));
}

#[test]
fn transform_type_updates_refs_and_shaped_arrays() {
    let indexer = NDIndexer::from_indices_shape(
        &[
            DimIndexerInput::Value(scalar(2)),
            DimIndexerInput::Slice(PySliceSpec::new(
                Some(BigInt::from(1)),
                Some(BigInt::from(3)),
                None,
            )),
        ],
        &dims(&[4, 5]),
    )
    .unwrap();
    let inner = AbstractValueRef::new(ShapedArray::new(
        dims(&[4, 5]),
        jax::_src::dtypes::DType::Float32,
        false,
    ));
    let transformed = jax::_src::state::types::Transform::transform_type(&indexer, &inner).unwrap();
    assert_eq!(transformed.str_short(false, false).unwrap(), "float32[2]");

    let ref_aval = AbstractRef::new(inner.clone(), Some(MemorySpace::Host), None).unwrap();
    let ref_value = AbstractValueRef::new(ref_aval);
    let transformed_ref =
        jax::_src::state::types::Transform::transform_type(&indexer, &ref_value).unwrap();
    assert_eq!(
        transformed_ref.str_short(false, false).unwrap(),
        "Ref<MemorySpace.Host>{float32[2]}"
    );

    let dynamic = NDIndexer::from_indices_shape(
        &[
            DimIndexerInput::DimSlice(
                Slice::new(
                    DimValue::Static(BigInt::from(0)),
                    DimValue::Dynamic(Arc::new(BigInt::from(2)) as CoreIrValue),
                    BigInt::from(1),
                )
                .unwrap(),
            ),
            full(5),
        ],
        &dims(&[4, 5]),
    )
    .unwrap();
    assert!(dynamic.is_dynamic_size());
    let transformed = jax::_src::state::types::Transform::transform_type(&dynamic, &inner).unwrap();
    assert_eq!(
        transformed.str_short(false, false).unwrap(),
        "DShapedArray(shape=(<dynamic>, 5), dtype=float32, weak_type=False)"
    );

    let sharded_inner = AbstractValueRef::new(ShapedArray::new_with(
        dims(&[4, 5]),
        jax::_src::dtypes::DType::Float32,
        false,
        Some(Arc::new(1_u8) as CoreIrValue),
        None,
        MemorySpace::Device,
        None,
    ));
    match jax::_src::state::types::Transform::transform_type(&indexer, &sharded_inner) {
        Err(CoreIrError::UnsupportedProvider { operation }) => {
            assert_eq!(operation, "sharding spec indexing")
        }
        other => panic!("unexpected result {other:?}"),
    }
}

#[test]
fn pretty_print_renders_index_syntax() {
    let indexer = NDIndexer::from_indices_shape(
        &[
            DimIndexerInput::Value(scalar(1)),
            DimIndexerInput::Slice(PySliceSpec::new(
                Some(BigInt::from(0)),
                Some(BigInt::from(2)),
                None,
            )),
            full(4),
        ],
        &dims(&[3, 4, 4]),
    )
    .unwrap();
    let context = JaxprPpContext::new(None);
    let doc = jax::_src::state::types::Transform::pretty_print(&indexer, &context);
    assert_eq!(
        format_doc(&doc, 80, false, OutputFormat::Text, false, "", None).trim(),
        "[1,:2,:]"
    );
}

#[test]
fn dshaped_array_reports_dynamic_shapes() {
    let static_dims = vec![
        DimValue::Static(BigInt::from(2)),
        DimValue::Static(BigInt::from(3)),
    ];
    let aval = DShapedArray::new(static_dims.clone(), jax::_src::dtypes::DType::Float32, true);
    assert_eq!(aval.ndim(), 2);
    assert_eq!(aval.size(), Some(BigInt::from(6)));
    assert_eq!(
        aval.repr(),
        "DShapedArray(DShapedArray(shape=(2, 3), dtype=float32, weak_type=True), weak_type=True)"
    );
    assert!(aval.str_value().starts_with('~'));
    assert!(AbstractValue::weak_type(&aval).unwrap());

    let dynamic = DShapedArray::new(
        vec![
            DimValue::Static(BigInt::from(2)),
            DimValue::Dynamic(Arc::new(BigInt::from(0)) as CoreIrValue),
        ],
        jax::_src::dtypes::DType::Float32,
        false,
    );
    assert_eq!(dynamic.size(), None);
    assert_eq!(dynamic.len().unwrap(), DimValue::Static(BigInt::from(2)));

    let empty = DShapedArray::new(Vec::new(), jax::_src::dtypes::DType::Float32, false);
    let error = empty.len().unwrap_err();
    assert_eq!(error.class(), SourceErrorClass::TypeError);
    assert_eq!(error.message(), "len() of unsized object");

    let zero = DShapedArray::new(
        vec![
            DimValue::Static(BigInt::from(0)),
            DimValue::Static(BigInt::from(3)),
        ],
        jax::_src::dtypes::DType::Float32,
        false,
    );
    assert_eq!(zero.size(), Some(BigInt::from(0)));

    assert!(!aval.update(None, None, Some(false)).weak_type());
    let wrapped = AbstractValueRef::new(aval.clone());
    assert_eq!(
        wrapped
            .update_weak_type(false)
            .str_short(false, false)
            .unwrap(),
        "DShapedArray(shape=(2, 3), dtype=float32, weak_type=False)"
    );
}
