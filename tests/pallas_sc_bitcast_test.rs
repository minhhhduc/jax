use jax::_src::core::{CoreIrError, SourceError};
use jax::_src::dtypes::DType;
use jax::_src::pallas::mosaic::sc_primitives::bitcast_shape;

fn source_error(error: CoreIrError) -> SourceError {
    match error {
        CoreIrError::Source(error) => error,
        other => panic!("expected a source error, got {other:?}"),
    }
}

#[test]
fn sparsecore_bitcast_uses_minormost_shape_contract() {
    assert_eq!(
        bitcast_shape(&[2, 4], DType::Float32, DType::Float64).unwrap(),
        vec![2, 2]
    );
    assert_eq!(
        bitcast_shape(&[2, 4], DType::Float64, DType::Float32).unwrap(),
        vec![2, 8]
    );
    let error = source_error(bitcast_shape(&[3], DType::Float32, DType::Float64).unwrap_err());
    assert!(
        error
            .message()
            .contains("dim 0 of size 3 cannot be perfectly packed or unpacked")
    );
}
