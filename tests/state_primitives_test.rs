//! Tests for the translated abstract-evaluation core of
//! `jax/_src/state/primitives.py`.

use std::sync::Arc;

use num_bigint::BigInt;

use jax::_src::core::{
    AbstractValueRef, CoreIrError, CoreIrValue, PySliceSpec, ShapedArray, SourceErrorClass,
    abstract_token,
};
use jax::_src::dtypes::DType;
use jax::_src::state::indexing::{DimIndexerInput, IndexerValue, NDIndexer};
use jax::_src::state::primitives::{
    RefInput, addupdate_abstract_eval, addupdate_p, get_abstract_eval, get_p,
    get_ref_and_transforms, pin, swap_abstract_eval, swap_p, trivial_indexer, unpin,
    validate_pin_target,
};
use jax::_src::state::types::{AbstractRef, AccumEffect, ReadEffect, Transform, WriteEffect};

fn dims(values: &[i64]) -> Vec<BigInt> {
    values.iter().map(|value| BigInt::from(*value)).collect()
}

fn ref_aval(shape: &[i64], dtype: DType) -> AbstractValueRef {
    AbstractValueRef::new(
        AbstractRef::new(
            AbstractValueRef::new(ShapedArray::new(dims(shape), dtype, false)),
            None,
            None,
        )
        .unwrap(),
    )
}

fn shaped(shape: &[i64], dtype: DType) -> AbstractValueRef {
    AbstractValueRef::new(ShapedArray::new(dims(shape), dtype, false))
}

fn slice_indexer(shape: &[i64]) -> Arc<dyn Transform> {
    let indexer = NDIndexer::from_indices_shape(
        &[
            DimIndexerInput::Value(IndexerValue::new(
                Arc::new(BigInt::from(2)) as CoreIrValue,
                Vec::new(),
            )),
            DimIndexerInput::Slice(PySliceSpec::new(
                Some(BigInt::from(1)),
                Some(BigInt::from(3)),
                None,
            )),
        ],
        &dims(shape),
    )
    .unwrap();
    Arc::new(indexer)
}

#[test]
fn primitive_names_match_the_source() {
    assert_eq!(get_p().name().unwrap(), "get");
    assert_eq!(swap_p().name().unwrap(), "swap");
    assert_eq!(addupdate_p().name().unwrap(), "addupdate");
}

#[test]
fn get_abstract_eval_indexes_and_reports_read_effect() {
    let aval = ref_aval(&[4, 5], DType::Float32);
    let transforms = [slice_indexer(&[4, 5])];
    let (out, effects) = get_abstract_eval(&aval, &transforms).unwrap();
    assert_eq!(out.str_short(false, false).unwrap(), "float32[2]");
    assert_eq!(effects.len(), 1);
    let effect = effects[0].downcast_ref::<ReadEffect>().expect("ReadEffect");
    assert_eq!(effect.input(), 0);

    let error = get_abstract_eval(&shaped(&[4], DType::Float32), &[]).unwrap_err();
    assert_eq!(error.class(), SourceErrorClass::ValueError);
    assert!(
        error
            .message()
            .starts_with("`get` must be called on `Ref` types:")
    );

    let token_ref = AbstractValueRef::new(AbstractRef::new(abstract_token(), None, None).unwrap());
    let non_shaped = get_abstract_eval(&token_ref, &transforms).unwrap_err();
    assert_eq!(
        non_shaped.message(),
        "Cannot index non-shaped array with nontrivial indices."
    );
    let (out, effects) = get_abstract_eval(&token_ref, &[]).unwrap();
    assert!(!out.is_high());
    assert_eq!(effects.len(), 1);
}

#[test]
fn swap_abstract_eval_validates_shape_and_dtype() {
    let aval = ref_aval(&[4, 5], DType::Float32);
    let transforms = [slice_indexer(&[4, 5])];
    let (out, effects) = swap_abstract_eval(&aval, &shaped(&[2], DType::Float32), &transforms)
        .expect("matching value");
    assert_eq!(out.str_short(false, false).unwrap(), "float32[2]");
    assert!(effects[0].downcast_ref::<WriteEffect>().is_some());

    let shape_error =
        swap_abstract_eval(&aval, &shaped(&[3], DType::Float32), &transforms).unwrap_err();
    assert_eq!(shape_error.class(), SourceErrorClass::ValueError);
    assert!(
        shape_error
            .message()
            .starts_with("Invalid shape for `swap`.")
    );

    let dtype_error =
        swap_abstract_eval(&aval, &shaped(&[2], DType::Int32), &transforms).unwrap_err();
    assert_eq!(
        dtype_error.message(),
        "Invalid dtype for `swap`. Ref dtype: float32. Value dtype: int32."
    );

    let ref_into_ref =
        swap_abstract_eval(&aval, &ref_aval(&[2], DType::Float32), &transforms).unwrap_err();
    assert_eq!(
        ref_into_ref.message(),
        "Cannot store a Ref into another Ref. Did you forget to load from it using `[...]`?"
    );

    let token_ref = AbstractValueRef::new(AbstractRef::new(abstract_token(), None, None).unwrap());
    let token_shape =
        swap_abstract_eval(&token_ref, &shaped(&[2], DType::Float32), &transforms).unwrap_err();
    assert_eq!(
        token_shape.message(),
        "Cannot index non-shaped array with nontrivial indices."
    );
}

#[test]
fn addupdate_abstract_eval_validates_and_reports_accum_effect() {
    let aval = ref_aval(&[4, 5], DType::Float32);
    let transforms = [slice_indexer(&[4, 5])];
    let effects =
        addupdate_abstract_eval(&aval, &shaped(&[2], DType::Float32), &transforms).unwrap();
    assert_eq!(effects.len(), 1);
    assert!(effects[0].downcast_ref::<AccumEffect>().is_some());

    let shape_error =
        addupdate_abstract_eval(&aval, &shaped(&[3], DType::Float32), &transforms).unwrap_err();
    assert!(
        shape_error
            .message()
            .starts_with("Invalid shape for `addupdate`.")
    );

    let dtype_error =
        addupdate_abstract_eval(&aval, &shaped(&[2], DType::Int32), &transforms).unwrap_err();
    assert_eq!(
        dtype_error.message(),
        "Invalid dtype for `addupdate`. Ref dtype: float32. Value shape: int32."
    );
}

#[test]
fn get_ref_and_transforms_appends_indexers() {
    let aval = ref_aval(&[4, 5], DType::Float32);
    let input = RefInput::new(aval.clone());
    let (out, transforms) = get_ref_and_transforms(&input, &[], None, "ref_get").unwrap();
    assert!(transforms.is_empty());
    assert_eq!(
        out.aval.str_short(false, false).unwrap(),
        "Ref{float32[4,5]}"
    );

    let indices = [DimIndexerInput::Slice(PySliceSpec::new(
        Some(BigInt::from(0)),
        Some(BigInt::from(2)),
        None,
    ))];
    let (_, transforms) = get_ref_and_transforms(&input, &[], Some(&indices), "ref_get").unwrap();
    assert_eq!(transforms.len(), 1);
    let doc = transforms[0]
        .as_ref()
        .pretty_print(&jax::_src::core::JaxprPpContext::new(None));
    assert!(
        !jax::_src::pretty_printer::format_doc(
            &doc,
            80,
            false,
            jax::_src::pretty_printer::OutputFormat::Text,
            false,
            "",
            None
        )
        .is_empty()
    );

    let non_ref = RefInput::new(shaped(&[4], DType::Float32));
    let error = get_ref_and_transforms(&non_ref, &[], None, "jax.ref.get")
        .err()
        .expect("non-ref error");
    assert_eq!(
        error.message(),
        "Can only call `jax.ref.get` on a `Ref`: ShapedArray(float32[4])."
    );

    let token_ref = AbstractValueRef::new(AbstractRef::new(abstract_token(), None, None).unwrap());
    let (_, transforms) =
        get_ref_and_transforms(&RefInput::new(token_ref), &[], Some(&indices), "ref_get").unwrap();
    assert!(transforms.is_empty());

    let indexer = trivial_indexer(&dims(&[2, 3])).unwrap();
    assert_eq!(indexer.get_indexer_shape_static().unwrap(), dims(&[2, 3]));
}

#[test]
fn pin_and_unpin_validate_frontend_options_and_keep_native_boundaries() {
    for target in [None, Some("hbm"), Some("vmem")] {
        assert!(validate_pin_target(target).is_ok());
    }
    let invalid = validate_pin_target(Some("smem")).unwrap_err();
    assert_eq!(
        match invalid {
            CoreIrError::Source(error) => error.class(),
            other => panic!("expected source error, got {other:?}"),
        },
        SourceErrorClass::ValueError
    );

    let value: CoreIrValue = Arc::new(1.0_f32);
    assert!(matches!(
        pin(&value, Some("vmem")),
        Err(CoreIrError::UnsupportedProvider {
            operation: "state.pin (native lowering)"
        })
    ));
    assert!(matches!(
        unpin(&value),
        Err(CoreIrError::UnsupportedProvider {
            operation: "state.unpin (native lowering)"
        })
    ));
}
