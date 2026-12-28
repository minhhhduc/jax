//! Port checks for `jax/_src/pallas/einshape.py`.

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::Arc;

use jax::_src::core::{AbstractValueRef, CoreIrValue, ShapedArray, SourceError};
use jax::_src::dtypes::DType;
use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
use jax::_src::pallas::einshape::{Transform, einshape, get_einshape_transforms};

fn source_error(error: jax::_src::core::CoreIrError) -> SourceError {
    match error {
        jax::_src::core::CoreIrError::Source(error) => error,
        other => panic!("expected a source error, got {other:?}"),
    }
}

fn f32_arr(shape: &[usize]) -> CoreIrValue {
    let size: usize = shape.iter().product();
    let data: Vec<f32> = (0..size).map(|index| index as f32).collect();
    let dims: Vec<isize> = shape.iter().map(|&dim| dim as isize).collect();
    Arc::new(NdArrayValue::from_vec_f32(data).reshape(&dims).unwrap()) as CoreIrValue
}

fn f32_data(value: &CoreIrValue) -> Vec<f32> {
    let host = (&**value as &dyn Any)
        .downcast_ref::<NdArrayValue>()
        .expect("host array");
    match host.storage() {
        NdArrayStorage::F32(values) => values.clone(),
        other => panic!("expected f32 storage, got {other:?}"),
    }
}

fn shape_of(value: &CoreIrValue) -> Vec<usize> {
    (&**value as &dyn Any)
        .downcast_ref::<NdArrayValue>()
        .expect("host array")
        .shape()
        .to_vec()
}

fn sizes(entries: &[(char, usize)]) -> BTreeMap<char, usize> {
    entries.iter().copied().collect()
}

#[test]
fn einshape_splits_transposes_and_merges() {
    // "ab(cd)->cabd": split the last axis into (4, 3), then reorder.
    let value = f32_arr(&[2, 3, 12]);
    let out = einshape("ab(cd)->cabd", &value, &sizes(&[('c', 4)])).unwrap();
    assert_eq!(shape_of(&out), vec![4, 2, 3, 3]);
    let values = f32_data(&out);
    // out[c, a, b, d]; source flat index a*36 + b*12 + c*3 + d.
    for a in 0..2 {
        for b in 0..3 {
            for c in 0..4 {
                for d in 0..3 {
                    let out_index = c * 18 + a * 9 + b * 3 + d;
                    let src_index = a * 36 + b * 12 + c * 3 + d;
                    assert_eq!(values[out_index], src_index as f32);
                }
            }
        }
    }

    // "ab(cd)->(ab)(cd)": split then merge both axes back.
    let out = einshape("ab(cd)->(ab)(cd)", &value, &sizes(&[('c', 4)])).unwrap();
    assert_eq!(shape_of(&out), vec![6, 12]);
    let values = f32_data(&out);
    assert_eq!(values.len(), 72);
    assert_eq!(values[0], 0.0);
    assert_eq!(values[71], 71.0);

    // A pure reorder keeps the element order permutation only.
    let value = f32_arr(&[2, 3]);
    let out = einshape("ab->ba", &value, &BTreeMap::new()).unwrap();
    assert_eq!(shape_of(&out), vec![3, 2]);
    assert_eq!(f32_data(&out), vec![0.0, 3.0, 1.0, 4.0, 2.0, 5.0]);

    // Transforms are exposed for callers that apply them to other backends.
    let transforms = get_einshape_transforms("ab(cd)->cabd", &[2, 3, 12], &sizes(&[('c', 4)]))
        .unwrap();
    assert!(matches!(transforms[0], Transform::Split(_)));
    assert!(matches!(transforms[1], Transform::Transpose(_)));
}

#[test]
fn einshape_reports_the_source_errors() {
    // LHS group count mismatch.
    let value = f32_arr(&[2, 3, 12]);
    let error = einshape("ab->ba", &value, &BTreeMap::new()).unwrap_err();
    assert!(source_error(error)
        .message()
        .contains("Equation LHS has 2 groups but input has 3 dims."));

    // Unknown RHS dimension.
    let error = einshape("ab->az", &f32_arr(&[2, 3]), &BTreeMap::new()).unwrap_err();
    assert!(source_error(error).message().contains("Unknown dimension z in RHS"));

    // Broadcast is not supported.
    let error = source_error(
        einshape("ab->abc", &f32_arr(&[2, 3]), &sizes(&[('c', 4)])).unwrap_err(),
    );
    assert_eq!(
        error.class(),
        jax::_src::core::SourceErrorClass::NotImplementedError
    );
    assert!(error
        .message()
        .contains("Only reordering/splitting/merging supported (no broadcast yet)."));

    // Ambiguous split.
    let error = einshape("(ab)->a", &f32_arr(&[12]), &BTreeMap::new()).unwrap_err();
    assert!(source_error(error)
        .message()
        .contains("Ambiguous split for ['a', 'b'] with size 12. Unknowns: ['a', 'b']."));
}

#[test]
fn einshape_lo_abstract_eval_reports_the_output_shape() {
    use jax::_src::pallas::einshape::einshape_lo_abstract_eval;
    let aval = AbstractValueRef::new(ShapedArray::new(
        vec![
            num_bigint::BigInt::from(2),
            num_bigint::BigInt::from(3),
            num_bigint::BigInt::from(12),
        ],
        DType::Float32,
        false,
    ));
    let out = einshape_lo_abstract_eval(&aval, "ab(cd)->cabd", &sizes(&[('c', 4)])).unwrap();
    let comparison = out.comparison().unwrap();
    assert_eq!(
        comparison.shape,
        vec![
            num_bigint::BigInt::from(4),
            num_bigint::BigInt::from(2),
            num_bigint::BigInt::from(3),
            num_bigint::BigInt::from(3)
        ]
    );
    assert_eq!(comparison.dtype, DType::Float32);
}

#[test]
fn einshape_reports_shape_bounds_and_overflow_as_source_errors() {
    use jax::_src::core::CoreIrError;
    use jax::_src::pallas::einshape::{MergeDims, Transform, get_einshape_dims};

    let bounds = Transform::Merge(MergeDims { index: 1, count: 2 })
        .try_transform_shape(&[2])
        .unwrap_err();
    assert!(source_error(bounds).message().contains("out of bounds"));

    let overflow = get_einshape_dims(
        &[vec!['a', 'b']],
        &[usize::MAX],
        &sizes(&[('a', usize::MAX), ('b', 2)]),
    )
    .unwrap_err();
    assert!(
        matches!(overflow, CoreIrError::Source(ref error) if error.class() == jax::_src::core::SourceErrorClass::OverflowError)
    );

    let invalid_aval = AbstractValueRef::new(ShapedArray::new(
        vec![num_bigint::BigInt::from(-1_i32)],
        DType::Float32,
        false,
    ));
    let error = jax::_src::pallas::einshape::einshape_lo_abstract_eval(
        &invalid_aval,
        "a->a",
        &BTreeMap::new(),
    )
    .unwrap_err();
    assert!(
        source_error(error)
            .message()
            .contains("requires concrete usize dimensions")
    );
}
