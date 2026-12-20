//! Port checks for the bitcast/roll rules of
//! `jax/_src/pallas/mosaic/primitives.py`.

use jax::_src::core::{AbstractValueRef, CoreIrError, ShapedArray, SourceError};
use jax::_src::dtypes::DType;
use jax::_src::pallas::mosaic::primitives::{
    bitcast_abstract_eval, canonicalize_bitcast_dim, repeat_reps, roll_abstract_eval, validate_roll,
};

fn source_error(error: CoreIrError) -> SourceError {
    match error {
        CoreIrError::Source(error) => error,
        other => panic!("expected a source error, got {other:?}"),
    }
}

#[test]
fn bitcast_scales_the_selected_dimension() {
    assert_eq!(canonicalize_bitcast_dim(2, -2).unwrap(), 0);
    assert_eq!(canonicalize_bitcast_dim(3, -2).unwrap(), 1);
    assert_eq!(canonicalize_bitcast_dim(3, -1).unwrap(), 2);

    assert_eq!(
        bitcast_abstract_eval(&[2, 4], DType::Float32, DType::Float64, 1).unwrap(),
        vec![2, 2]
    );
    assert_eq!(
        bitcast_abstract_eval(&[2, 4], DType::Float64, DType::Float32, 1).unwrap(),
        vec![2, 8]
    );

    assert!(source_error(canonicalize_bitcast_dim(1, -2).unwrap_err())
        .message()
        .contains("Cannot bitcast a 1D array along the second minor dimension. Pass dim=-1"));
    assert!(source_error(canonicalize_bitcast_dim(4, 0).unwrap_err())
        .message()
        .contains("Cannot bitcast along a dimension other than the second minor or the minormost one: dim=0, x.ndim=4"));
    assert!(source_error(bitcast_abstract_eval(&[3], DType::Float32, DType::Float64, 0).unwrap_err())
        .message()
        .contains("dim 0 of size 3 cannot be perfectly packed or unpacked from float32 to float64"));
}

#[test]
fn roll_validation_and_identity_abstract_eval() {
    assert!(validate_roll(2, Some(0), 0, None, None).is_ok());
    assert!(validate_roll(2, Some(1), 1, Some(2), Some(0)).is_ok());

    assert!(source_error(validate_roll(2, Some(-1), 0, None, None).unwrap_err())
        .message()
        .contains("shift must be non-negative."));
    assert!(source_error(validate_roll(2, None, 2, None, None).unwrap_err())
        .message()
        .contains("axis is out of range."));
    assert!(source_error(validate_roll(2, None, 0, Some(1), None).unwrap_err())
        .message()
        .contains("stride and stride_axis must be both specified or not."));
    assert!(source_error(validate_roll(2, None, 0, Some(-1), Some(1)).unwrap_err())
        .message()
        .contains("stride must be non-negative."));
    assert!(source_error(validate_roll(2, None, 0, Some(1), Some(2)).unwrap_err())
        .message()
        .contains("stride_axis is out of range"));
    assert!(source_error(validate_roll(2, None, 0, Some(1), Some(0)).unwrap_err())
        .message()
        .contains("expected axis and stride_axis are different."));

    let aval = AbstractValueRef::new(ShapedArray::new(
        vec![num_bigint::BigInt::from(4)],
        DType::Float32,
        false,
    ));
    let rolled = roll_abstract_eval(&aval);
    assert!(rolled.ptr_eq(&aval));
    let comparison = rolled.comparison().expect("shaped aval");
    assert_eq!(comparison.dtype, DType::Float32);
    assert_eq!(comparison.shape, vec![num_bigint::BigInt::from(4)]);
    assert_eq!(repeat_reps(3, 2, -1).unwrap(), vec![1, 1, 2]);
}
