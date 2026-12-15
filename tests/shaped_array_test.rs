use std::sync::Arc;

use num_bigint::BigInt;

use jax::_src::core::{
    AbstractValue, AbstractValueRef, CoreIrError, CoreIrValue, ShapedArray, mapped_aval,
    unmapped_aval,
};
use jax::_src::dtypes::DType;
use jax::_src::tree_util::PyTreeTuple;

fn dims(values: &[i64]) -> Vec<BigInt> {
    values.iter().map(|value| BigInt::from(*value)).collect()
}

#[test]
fn short_strings_use_source_dtype_names() {
    let array = ShapedArray::new(dims(&[2, 3]), DType::Float32, false);
    assert_eq!(array.str_short(false, false).unwrap(), "float32[2,3]");
    assert_eq!(array.str_short(true, false).unwrap(), "f32[2,3]");

    let scalar = ShapedArray::new(Vec::new(), DType::Int64, true);
    assert_eq!(scalar.str_short(false, false).unwrap(), "int64[]");
    assert_eq!(scalar.str_short(true, false).unwrap(), "i64[]");
    assert!(scalar.weak_type());

    // `void` dtypes render as `float0`, matching `str_short_aval`.
    let float0 = ShapedArray::new(dims(&[1]), DType::Float0, false);
    assert_eq!(float0.str_short(false, false).unwrap(), "float0[1]");

    // The trait object keeps the concrete implementation.
    let reference = AbstractValueRef::new(array.clone());
    assert_eq!(reference.str_short(true, false).unwrap(), "f32[2,3]");
    assert_eq!(reference.str_short(false, false).unwrap(), "float32[2,3]");
}

#[test]
fn update_keeps_unspecified_components() {
    let array = ShapedArray::new(dims(&[2]), DType::Float32, false);
    let updated = array.update(Some(dims(&[3, 4])), None, None, None);
    assert_eq!(updated.shape(), &dims(&[3, 4]));
    assert_eq!(updated.dtype(), DType::Float32);
    assert!(!updated.weak_type());

    let retyped = array.update(None, Some(DType::Int32), Some(true), None);
    assert_eq!(retyped.shape(), &dims(&[2]));
    assert_eq!(retyped.dtype(), DType::Int32);
    assert!(retyped.weak_type());

    let reference = AbstractValueRef::new(array.clone());
    let weak = reference.update_weak_type(true);
    assert_eq!(weak.str_short(false, false).unwrap(), "float32[2]");
    assert_eq!(
        reference
            .update(&[("weak_type".to_owned(), Arc::new(true) as CoreIrValue)])
            .unwrap()
            .str_short(false, false)
            .unwrap(),
        "float32[2]"
    );
    assert_eq!(
        reference
            .update(&[
                (
                    "shape".to_owned(),
                    Arc::new(PyTreeTuple(vec![
                        Arc::new(BigInt::from(4)) as CoreIrValue,
                        Arc::new(BigInt::from(5)) as CoreIrValue,
                    ])) as CoreIrValue,
                ),
                ("dtype".to_owned(), Arc::new(DType::Int8) as CoreIrValue),
            ])
            .unwrap()
            .str_short(false, false)
            .unwrap(),
        "int8[4,5]"
    );
}

#[test]
fn equality_and_hashing_follow_the_fields() {
    let base = ShapedArray::new(dims(&[2]), DType::Float32, false);
    let same = ShapedArray::new(dims(&[2]), DType::Float32, false);
    assert_eq!(base, same);

    let weak = ShapedArray::new(dims(&[2]), DType::Float32, true);
    assert_ne!(base, weak);
    let other_dtype = ShapedArray::new(dims(&[2]), DType::Float64, false);
    assert_ne!(base, other_dtype);
    let other_shape = ShapedArray::new(dims(&[3]), DType::Float32, false);
    assert_ne!(base, other_shape);

    let sharded = base.update(None, None, None, Some(Some(Arc::new(1_u8) as CoreIrValue)));
    assert_ne!(base, sharded);
    let same_handle = sharded.sharding().unwrap().clone();
    let sharded_again = base.update(None, None, None, Some(Some(same_handle)));
    assert_eq!(sharded, sharded_again);
}

#[test]
fn mapped_and_unmapped_aval_move_a_single_axis() {
    let array = ShapedArray::new(dims(&[2, 3]), DType::Float32, false);
    let mapped = mapped_aval(2, 0, &array).unwrap();
    assert_eq!(mapped.shape(), &dims(&[3]));

    let restored = unmapped_aval(2, 0, &mapped).unwrap();
    assert_eq!(restored, array);

    match unmapped_aval(2, 3, &mapped) {
        Err(CoreIrError::ValueError { message }) => {
            assert!(message.contains("out of bounds"), "{message}")
        }
        other => panic!("unexpected result {other:?}"),
    }

    let mismatch = mapped_aval(5, 0, &array).unwrap_err();
    match mismatch {
        CoreIrError::ValueError { message } => {
            assert!(
                message.contains("does not match the batch size"),
                "{message}"
            )
        }
        other => panic!("unexpected error {other:?}"),
    }
}
