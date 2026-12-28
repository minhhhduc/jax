use jax::_src::dtypes::DType;
use jax::_src::numpy::einsum::einsum;
use jax::_src::numpy::index_tricks::{c_concat, r_concat, slice_range};
use jax::_src::numpy::scalar_types;

#[test]
fn numpy_extras_einsum_index_tricks_and_scalars() {
    let (shape, data) = einsum(
        "ij,jk->ik",
        &[
            (&[2, 2], &[1.0, 2.0, 3.0, 4.0]),
            (&[2, 2], &[5.0, 6.0, 7.0, 8.0]),
        ],
    )
    .unwrap();
    assert_eq!(shape, vec![2, 2]);
    assert_eq!(data, vec![19.0, 22.0, 43.0, 50.0]);

    let (tr_shape, tr_data) = einsum("ii->", &[(&[2, 2], &[3.0, 1.0, 2.0, 7.0])]).unwrap();
    assert_eq!(tr_shape, Vec::<usize>::new());
    assert_eq!(tr_data, vec![10.0]);

    assert_eq!(r_concat(&[&[1.0, 2.0], &[3.0]]), vec![1.0, 2.0, 3.0]);
    let (c, r, cols) = c_concat(&[&[1.0, 2.0], &[10.0, 20.0]]).unwrap();
    assert_eq!((r, cols, c), (2, 2, vec![1.0, 10.0, 2.0, 20.0]));
    assert!(c_concat(&[&[1.0, 2.0], &[10.0]]).is_err());
    assert_eq!(slice_range(0.0, 3.0, 1.0).unwrap(), vec![0.0, 1.0, 2.0]);
    assert!(slice_range(0.0, 3.0, 0.0).is_err());

    assert_eq!(scalar_types::FLOAT32, DType::Float32);
    assert_eq!(scalar_types::BFLOAT16, DType::Bfloat16);
    assert_eq!(scalar_types::COMPLEX128, DType::Complex128);
    assert_eq!(scalar_types::SINGLE, DType::Float32);
    assert_eq!(scalar_types::DOUBLE, DType::Float64);
    assert_eq!(scalar_types::CSINGLE, DType::Complex64);
    assert_eq!(scalar_types::CDOUBLE, DType::Complex128);
    assert_eq!(scalar_types::INT_, DType::Int64);
    assert_eq!(scalar_types::UINT, DType::Uint64);
    assert_eq!(scalar_types::FLOAT_, DType::Float64);
    assert_eq!(scalar_types::COMPLEX_, DType::Complex128);
}

#[test]
fn numpy_scalar_type_aliases_cover_extended_dtypes() {
    assert_eq!(scalar_types::INT2, DType::Int2);
    assert_eq!(scalar_types::INT4, DType::Int4);
    assert_eq!(scalar_types::UINT2, DType::Uint2);
    assert_eq!(scalar_types::UINT4, DType::Uint4);
    assert_eq!(scalar_types::FLOAT4_E2M1FN, DType::Float4E2M1Fn);
    assert_eq!(scalar_types::FLOAT6_E2M3FN, DType::Float6E2M3Fn);
    assert_eq!(scalar_types::FLOAT6_E3M2FN, DType::Float6E3M2Fn);
    assert_eq!(scalar_types::FLOAT8_E3M4, DType::Float8E3M4);
    assert_eq!(scalar_types::FLOAT8_E4M3FNUZ, DType::Float8E4M3Fnuz);
    assert_eq!(scalar_types::FLOAT8_E5M2FNUZ, DType::Float8E5M2Fnuz);
    assert_eq!(scalar_types::FLOAT8_E5M3FNU, DType::Float8E5M3Fnu);
    assert_eq!(scalar_types::FLOAT8_E8M0FNU, DType::Float8E8M0Fnu);
    assert_eq!(scalar_types::BCOMPLEX32, DType::Bcomplex32);
    assert_eq!(scalar_types::COMPLEX32, DType::Complex32);
}

#[test]
fn numpy_error_helpers_match_upstream() {
    use jax::_src::numpy::error::{
        check_divide_by_zero_slice, check_nan_slice, check_precondition_oob_gather, Behavior,
        ErrorCheckingSettings,
    };

    let s = ErrorCheckingSettings::resolve(Some(Behavior::Ignore), Some(Behavior::Raise), None, None);
    assert_eq!(s.nan, Some(Behavior::Raise));
    assert_eq!(s.divide, Some(Behavior::Ignore));
    assert_eq!(s.oob, Some(Behavior::Ignore));

    assert!(check_nan_slice(&[f64::NAN], Behavior::Ignore).is_ok());
    assert!(check_nan_slice(&[f64::NAN], Behavior::Raise).unwrap_err().to_string().contains("NaN encountered"));
    assert!(check_divide_by_zero_slice(&[0.0], Behavior::Ignore).is_ok());
    assert!(check_divide_by_zero_slice(&[0.0], Behavior::Raise).unwrap_err().to_string().contains("Division by zero encountered"));
    assert!(check_precondition_oob_gather(&[4], &[0, 3], Behavior::Raise).is_ok());
    assert!(check_precondition_oob_gather(&[4], &[4], Behavior::Ignore).is_ok());
    assert!(check_precondition_oob_gather(&[4], &[4], Behavior::Raise).unwrap_err().to_string().contains("Out of bounds"));
    assert!(check_precondition_oob_gather(&[4], &[-5], Behavior::Raise).is_err());

    use jax::_src::numpy::util::{
        canonicalize_axis, check_no_float0s, rank_promotion_error, ref_arg_error, shape_size,
    };
    assert_eq!(canonicalize_axis(-1, 3).unwrap(), 2);
    assert!(canonicalize_axis(3, 3).is_err());
    assert_eq!(shape_size(&[2, 3, 4]), 24);
    assert!(rank_promotion_error("add", &[&[2], &[3, 4]]).to_string().contains("jax_numpy_rank_promotion='raise'"));
    assert!(ref_arg_error("add", "Ref{f32[2]}", Some(0)).to_string().contains("at position 0"));
    assert!(check_no_float0s("add", &[DType::Float32]).is_ok());
    assert!(check_no_float0s("add", &[DType::Float0]).unwrap_err().to_string().contains("float0 array"));
}

#[test]
fn numpy_util_shape_contracts_broadcast_and_reject_overflow() {
    use jax::_src::numpy::util::{broadcast_shapes, checked_shape_size};

    assert_eq!(
        broadcast_shapes(&[&[2, 1, 4], &[1, 3, 4], &[4][..]]).unwrap(),
        vec![2, 3, 4]
    );
    let error = broadcast_shapes(&[&[2, 3], &[4, 3]]).unwrap_err();
    assert!(error.to_string().contains("broadcast"));
    assert_eq!(checked_shape_size(&[2, 3, 4]).unwrap(), 24);
    assert!(checked_shape_size(&[usize::MAX, 2]).is_err());
}

#[test]
fn array_constructor_shape_contract_rejects_mismatched_values() {
    use jax::_src::numpy::array_constructors::array_with_shape;

    let value = array_with_shape(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).unwrap();
    assert_eq!(
        (&*value as &dyn std::any::Any)
            .downcast_ref::<jax::_src::ndarray_host::NdArrayValue>()
            .unwrap()
            .shape(),
        &[2, 2]
    );
    assert!(array_with_shape(vec![1.0, 2.0], vec![3]).is_err());
    assert!(array_with_shape(Vec::new(), vec![usize::MAX, 2]).is_err());
}

#[test]
fn index_tricks_slice_contract_rejects_non_finite_bounds() {
    use jax::_src::numpy::index_tricks::slice_range;

    assert!(slice_range(0.0, f64::INFINITY, 1.0).is_err());
    assert!(slice_range(f64::NEG_INFINITY, 1.0, 1.0).is_err());
    assert!(slice_range(0.0, 1.0, f64::NAN).is_err());
}

#[test]
fn einsum_contract_rejects_empty_expression_and_operands() {
    use jax::_src::numpy::einsum::einsum;

    assert!(einsum("", &[]).is_err());
    assert!(einsum("ij->ij", &[]).is_err());
}
