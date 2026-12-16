//! Tests for ref transforms in `src/_src/state/types.rs`
//! (upstream `jax/_src/state/types.py`).

use std::sync::Arc;

use num_bigint::BigInt;

use jax::_src::core::{
    AbstractValueRef, CoreIrError, CoreIrValue, JaxprPpContext, MemorySpace, ShapedArray,
    SourceErrorClass, abstract_token,
};
use jax::_src::dtypes::DType;
use jax::_src::pretty_printer::{OutputFormat, format_doc};
use jax::_src::state::types::{
    AbstractRef, BitcastTransform, MemorySpaceCastTransform, MultiRefTransform, ReshapeTransform,
    SelectTransform, Transform, TransposeTransform, canonicalize_reshape, perm_inverse,
    transform_type,
};

fn dims(values: &[i64]) -> Vec<BigInt> {
    values.iter().map(|value| BigInt::from(*value)).collect()
}

fn shaped(shape: &[i64], dtype: DType) -> AbstractValueRef {
    AbstractValueRef::new(ShapedArray::new(dims(shape), dtype, false))
}

fn render(doc: &jax::_src::pretty_printer::Doc) -> String {
    format_doc(doc, 80, false, OutputFormat::Text, false, "", None)
        .trim()
        .to_owned()
}

#[test]
fn reshape_canonicalization_matches_the_source() {
    assert_eq!(
        canonicalize_reshape(&dims(&[2, 3]), &dims(&[6])).unwrap(),
        dims(&[6])
    );
    assert_eq!(
        canonicalize_reshape(&dims(&[6]), &dims(&[2, -1])).unwrap(),
        dims(&[2, 3])
    );
    let mismatch = canonicalize_reshape(&dims(&[2, 3]), &dims(&[4])).unwrap_err();
    assert_eq!(
        mismatch.message(),
        "cannot reshape shape (2, 3) into shape (4,)"
    );
    let two_unknowns = canonicalize_reshape(&dims(&[6]), &dims(&[-1, -1])).unwrap_err();
    assert_eq!(
        two_unknowns.message(),
        "At most one dimension can be -1, but got (-1, -1)"
    );
    let ragged = canonicalize_reshape(&dims(&[6]), &dims(&[4, -1])).unwrap_err();
    assert_eq!(
        ragged.message(),
        "Specified dims (4, -1) do not evenly divide the size of the ref (6)."
    );
    assert_eq!(perm_inverse(&[1, 0, 2]), vec![1, 0, 2]);
    assert_eq!(perm_inverse(&[2, 0, 1]), vec![1, 2, 0]);
}

#[test]
fn reshape_transform_updates_shaped_arrays_and_refs() {
    let transform = ReshapeTransform { shape: dims(&[6]) };
    let aval = shaped(&[2, 3], DType::Float32);
    let transformed = transform.transform_type(&aval).unwrap();
    assert_eq!(transformed.str_short(false, false).unwrap(), "float32[6]");

    let ref_aval = AbstractValueRef::new(
        AbstractRef::new(
            shaped(&[2, 3], DType::Float32),
            Some(MemorySpace::Host),
            None,
        )
        .unwrap(),
    );
    let transformed_ref = transform.transform_type(&ref_aval).unwrap();
    assert_eq!(
        transformed_ref.str_short(false, false).unwrap(),
        "Ref<MemorySpace.Host>{float32[6]}"
    );

    let ragged = ReshapeTransform { shape: dims(&[5]) };
    let error = ragged.transform_type(&aval).unwrap_err();
    match error {
        CoreIrError::Source(source) => {
            assert_eq!(source.class(), SourceErrorClass::ValueError);
            assert_eq!(
                source.message(),
                "cannot reshape ref of shape (2, 3) into shape (5,)"
            );
        }
        other => panic!("unexpected error {other:?}"),
    }

    let sharded = AbstractValueRef::new(ShapedArray::new_with(
        dims(&[2, 3]),
        DType::Float32,
        false,
        Some(Arc::new(1_u8) as CoreIrValue),
        None,
        MemorySpace::Device,
        None,
    ));
    match transform.transform_type(&sharded) {
        Err(CoreIrError::UnsupportedProvider { operation }) => {
            assert_eq!(operation, "explicit sharding transform")
        }
        other => panic!("unexpected result {other:?}"),
    }

    let context = JaxprPpContext::new(None);
    assert_eq!(render(&transform.pretty_print(&context)), "{reshape([6])}");
}

#[test]
fn transpose_transform_permutes_and_undoes() {
    let transform = TransposeTransform {
        permutation: vec![1, 0],
    };
    let aval = shaped(&[2, 3], DType::Float32);
    let transformed = transform.transform_type(&aval).unwrap();
    assert_eq!(transformed.str_short(false, false).unwrap(), "float32[3,2]");

    let undo = transform.undo(&transformed).unwrap();
    let restored = undo.transform_type(&transformed).unwrap();
    assert_eq!(restored.str_short(false, false).unwrap(), "float32[2,3]");

    let wrong_rank = TransposeTransform {
        permutation: vec![1],
    };
    match wrong_rank.transform_type(&aval).unwrap_err() {
        CoreIrError::Source(source) => assert_eq!(
            source.message(),
            "Permutation [1] does not match the rank of the type (2)"
        ),
        other => panic!("unexpected error {other:?}"),
    }

    let context = JaxprPpContext::new(None);
    assert_eq!(
        render(&transform.pretty_print(&context)),
        "{transpose([1, 0])}"
    );

    let chained = transform_type(
        &[
            &transform as &dyn Transform,
            &ReshapeTransform { shape: dims(&[6]) } as &dyn Transform,
        ],
        &aval,
    )
    .unwrap();
    assert_eq!(chained.str_short(false, false).unwrap(), "float32[6]");
}

#[test]
fn memory_space_and_select_transforms() {
    let inner = shaped(&[3], DType::Float32);
    let ref_aval = AbstractValueRef::new(AbstractRef::new(inner.clone(), None, None).unwrap());
    let cast = MemorySpaceCastTransform {
        memory_space: MemorySpace::Host,
    };
    let transformed = cast.transform_type(&ref_aval).unwrap();
    assert_eq!(
        transformed.str_short(false, false).unwrap(),
        "Ref<MemorySpace.Host>{float32[3]}"
    );
    // Shaped arrays are unchanged by a memory-space cast.
    let unchanged = cast.transform_type(&inner).unwrap();
    assert_eq!(unchanged.str_short(false, false).unwrap(), "float32[3]");

    let token = abstract_token();
    match cast.transform_type(&token).unwrap_err() {
        CoreIrError::Source(source) => assert_eq!(source.class(), SourceErrorClass::TypeError),
        other => panic!("unexpected error {other:?}"),
    }

    let select = SelectTransform {
        idx: Arc::new(BigInt::from(0)) as CoreIrValue,
    };
    let first =
        AbstractValueRef::new(AbstractRef::new(shaped(&[3], DType::Float32), None, None).unwrap());
    let second =
        AbstractValueRef::new(AbstractRef::new(shaped(&[3], DType::Float32), None, None).unwrap());
    let selected = select.transform_types(&[first, second]).unwrap();
    assert_eq!(selected.str_short(false, false).unwrap(), "Ref{float32[3]}");

    let other_dtype =
        AbstractValueRef::new(AbstractRef::new(shaped(&[3], DType::Float64), None, None).unwrap());
    let differ = select
        .transform_types(&[
            AbstractValueRef::new(
                AbstractRef::new(shaped(&[3], DType::Float32), None, None).unwrap(),
            ),
            other_dtype,
        ])
        .unwrap_err();
    assert!(differ.to_string().contains("Refs of different types"));

    match select.transform_types(&[shaped(&[3], DType::Float32)]) {
        Err(CoreIrError::NotImplemented { .. }) => {}
        other => panic!("unexpected result {other:?}"),
    }

    let context = JaxprPpContext::new(None);
    assert_eq!(render(&select.pretty_print(&context)), "{select(0)}");
}

#[test]
fn bitcast_reports_the_shape_provider_boundary() {
    let transform = BitcastTransform {
        dtype: DType::Int32,
    };
    let aval = shaped(&[4], DType::Float32);
    match transform.transform_type(&aval) {
        Err(CoreIrError::UnsupportedProvider { operation }) => {
            assert_eq!(operation, "eval_bitcast_shape")
        }
        other => panic!("unexpected result {other:?}"),
    }
    match transform.transform_type(&abstract_token()).unwrap_err() {
        CoreIrError::Source(source) => assert_eq!(source.class(), SourceErrorClass::TypeError),
        other => panic!("unexpected error {other:?}"),
    }
    let context = JaxprPpContext::new(None);
    assert_eq!(
        render(&transform.pretty_print(&context)),
        "{bitcast(int32)}"
    );
}
