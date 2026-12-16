//! Tests for `TransformedRef`/`RefIndexer` (`jax/_src/state/types.py`).

use std::sync::Arc;

use num_bigint::BigInt;

use jax::_src::core::{
    AbstractValueRef, CoreIrError, CoreIrValue, MemorySpace, PySliceSpec, ShapedArray,
    SourceErrorClass, typeof_value,
};
use jax::_src::dtypes::DType;
use jax::_src::indexing::DimValue;
use jax::_src::state::indexing::{DimIndexerInput, IndexerValue};
use jax::_src::state::types::{
    AbstractRef, MemorySpaceCastTransform, RefTarget, SelectTransform, TransformedRef,
    apply_transform, register_transformed_ref_aval,
};

fn dims(values: &[i64]) -> Vec<BigInt> {
    values.iter().map(|value| BigInt::from(*value)).collect()
}

fn ref_value(shape: &[i64], dtype: DType) -> CoreIrValue {
    Arc::new(AbstractValueRef::new(
        AbstractRef::new(
            AbstractValueRef::new(ShapedArray::new(dims(shape), dtype, false)),
            None,
            None,
        )
        .unwrap(),
    )) as CoreIrValue
}

#[test]
fn views_track_reshape_and_transpose() {
    let value = ref_value(&[2, 3], DType::Float32);
    let view = TransformedRef::new(RefTarget::Single(value), Vec::new()).unwrap();
    assert!(!view.multiref());
    assert_eq!(
        view.shape().unwrap(),
        vec![
            DimValue::Static(BigInt::from(2)),
            DimValue::Static(BigInt::from(3))
        ]
    );
    assert_eq!(view.dtype().unwrap(), DType::Float32);
    assert_eq!(view.ndim().unwrap(), 2);
    assert_eq!(view.size().unwrap(), Some(BigInt::from(6)));
    assert_eq!(view.memory_space().unwrap(), None);
    assert_eq!(
        view.aval().unwrap().str_short(false, false).unwrap(),
        "Ref{float32[2,3]}"
    );

    let reshaped = view.reshape(&dims(&[6])).unwrap();
    assert_eq!(
        reshaped.aval().unwrap().str_short(false, false).unwrap(),
        "Ref{float32[6]}"
    );

    let transposed = view.transpose(vec![1, 0]).unwrap();
    assert_eq!(
        transposed.aval().unwrap().str_short(false, false).unwrap(),
        "Ref{float32[3,2]}"
    );
    let default_transpose = view.transpose_default().unwrap();
    assert_eq!(default_transpose.shape_static().unwrap(), dims(&[3, 2]));

    let chained = apply_transform(
        &reshaped,
        Arc::new(MemorySpaceCastTransform {
            memory_space: MemorySpace::Host,
        }),
    )
    .unwrap();
    assert_eq!(
        chained.aval().unwrap().str_short(false, false).unwrap(),
        "Ref<MemorySpace.Host>{float32[6]}"
    );
}

#[test]
fn ref_indexer_builds_ndindexer_views() {
    let view = TransformedRef::new(
        RefTarget::Single(ref_value(&[4, 5], DType::Float32)),
        Vec::new(),
    )
    .unwrap();
    let indexed = view
        .at()
        .getitem(&[
            DimIndexerInput::Value(IndexerValue::new(
                Arc::new(BigInt::from(2)) as CoreIrValue,
                Vec::new(),
            )),
            DimIndexerInput::Slice(PySliceSpec::new(
                Some(BigInt::from(1)),
                Some(BigInt::from(3)),
                None,
            )),
        ])
        .unwrap();
    assert_eq!(indexed.shape_static().unwrap(), dims(&[2]));
    assert_eq!(
        indexed.aval().unwrap().str_short(false, false).unwrap(),
        "Ref{float32[2]}"
    );
    assert_eq!(indexed.transforms().len(), 1);
}

#[test]
fn multiref_rules_match_the_source() {
    let first = ref_value(&[3], DType::Float32);
    let second = ref_value(&[3], DType::Float32);
    let select: Arc<dyn jax::_src::state::types::Transform> = Arc::new(SelectTransform {
        idx: Arc::new(BigInt::from(0)) as CoreIrValue,
    });
    let multi = TransformedRef::new(
        RefTarget::Multi(vec![first.clone(), second.clone()]),
        vec![Arc::clone(&select)],
    )
    .unwrap();
    assert!(multi.multiref());
    assert_eq!(
        multi.aval().unwrap().str_short(false, false).unwrap(),
        "Ref{float32[3]}"
    );

    let no_transform = TransformedRef::new(
        RefTarget::Multi(vec![first.clone(), second.clone()]),
        Vec::new(),
    )
    .unwrap_err();
    assert_eq!(
        no_transform.message(),
        "Multi-ref TransformedRef requires a single transform: \
         TransformedRef(ref=(Ref{float32[3]}, Ref{float32[3]}), transforms=())"
    );

    let two_transforms = TransformedRef::new(
        RefTarget::Multi(vec![first.clone(), second]),
        vec![
            Arc::clone(&select),
            Arc::new(jax::_src::state::types::ReshapeTransform { shape: dims(&[3]) }),
        ],
    )
    .unwrap_err();
    assert!(
        two_transforms
            .message()
            .starts_with("Multi-ref TransformedRef requires a single transform:")
    );

    let single_with_select =
        TransformedRef::new(RefTarget::Single(first), vec![select]).unwrap_err();
    assert!(
        single_with_select
            .message()
            .starts_with("Multi-ref TransformedRef requires a single multiref transform:")
    );
}

#[test]
fn multiple_memory_space_casts_are_rejected() {
    let view = TransformedRef::new(
        RefTarget::Single(ref_value(&[3], DType::Float32)),
        Vec::new(),
    )
    .unwrap();
    let once = view.memory_space_cast(MemorySpace::Host).unwrap();
    let twice = apply_transform(
        &once,
        Arc::new(MemorySpaceCastTransform {
            memory_space: MemorySpace::Any,
        }),
    )
    .unwrap_err();
    assert_eq!(
        twice.message(),
        "Multiple memory_space_casts are not allowed."
    );
}

#[test]
fn value_operations_and_bitcast_report_provider_boundaries() {
    let view = TransformedRef::new(
        RefTarget::Single(ref_value(&[3], DType::Float32)),
        Vec::new(),
    )
    .unwrap();
    match view.get(None) {
        Err(CoreIrError::UnsupportedProvider { operation }) => {
            assert_eq!(operation, "ref_get")
        }
        other => panic!("unexpected result {other:?}"),
    }
    assert!(matches!(
        view.set(None, Arc::new(1_i64) as CoreIrValue),
        Err(CoreIrError::UnsupportedProvider {
            operation: "ref_set"
        })
    ));
    assert!(matches!(
        view.swap(None, Arc::new(1_i64) as CoreIrValue),
        Err(CoreIrError::UnsupportedProvider {
            operation: "ref_swap"
        })
    ));
    let error = view.bitcast(DType::Int32).unwrap_err();
    assert_eq!(error.class(), SourceErrorClass::NotImplementedError);
    assert_eq!(error.message(), "ref bitcast needs eval_bitcast_shape");
}

#[test]
fn transformed_refs_cannot_be_abstractified() {
    register_transformed_ref_aval();
    let view = TransformedRef::new(
        RefTarget::Single(ref_value(&[3], DType::Float32)),
        Vec::new(),
    )
    .unwrap();
    let value = Arc::new(view) as CoreIrValue;
    let error = typeof_value(&value).unwrap_err();
    assert_eq!(error.class(), SourceErrorClass::RuntimeError);
    assert_eq!(error.message(), "TransformedRefs cannot be abstractified.");
}
