use std::collections::BTreeSet;
use std::sync::Arc;

use num_bigint::BigInt;

use jax::_src::core::{AbstractValueRef, CoreIrValue, ShapedArray, abstract_token};
use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
use jax::_src::lax::{other, scaled_dot, utils};
use jax::_src::partition_spec::{PartitionInput, PartitionSpec};

fn f32_scalar(value: f32) -> CoreIrValue {
    Arc::new(NdArrayValue::from_vec_f32(vec![value])) as CoreIrValue
}

#[test]
fn lax_utility_contract_batch_preserves_stable_math_and_validation() {
    let result = other::logaddexp(&f32_scalar(1.0), &f32_scalar(2.0)).unwrap();
    let result = result
        .downcast_ref::<NdArrayValue>()
        .expect("logaddexp should keep the host-array boundary");
    let NdArrayStorage::F32(values) = result.storage() else {
        panic!("logaddexp should return f32 storage")
    };
    assert!((values[0] - 2.3132617).abs() < 1e-5);

    let dimensions = ((vec![1], vec![1]), (vec![0], vec![0]));
    assert!(scaled_dot::scaled_dot_validate_inputs(
        &[2, 4],
        &[2, 4],
        Some(&[2, 2]),
        Some(&[2, 2]),
        &dimensions,
    )
    .is_ok());
    let error = scaled_dot::scaled_dot_validate_inputs(
        &[2, 3],
        &[2, 4],
        Some(&[2, 3]),
        Some(&[2, 4]),
        &dimensions,
    )
    .unwrap_err();
    assert!(error.to_string().contains("contracting dim"));
}

#[test]
fn lax_utils_dtype_shape_and_partition_contracts_match_source() {
    let small = BigInt::from(16);
    let large = BigInt::from(i32::MAX) + 1;
    assert_eq!(
        utils::int_dtype_for_dim(&small, true),
        jax::_src::dtypes::DType::Int32
    );
    assert_eq!(
        utils::int_dtype_for_dim(&large, true),
        jax::_src::dtypes::DType::Int64
    );
    assert_eq!(
        utils::int_dtype_for_shape(&[small.clone(), large.clone()], false),
        jax::_src::dtypes::DType::Uint32
    );
    assert_eq!(
        utils::index_dtype_for_axis_size(jax::_src::dtypes::DType::Int32, &large, true),
        jax::_src::dtypes::DType::Int64
    );
    assert_eq!(
        utils::index_dtype_for_axis_size(jax::_src::dtypes::DType::Uint32, &large, true),
        jax::_src::dtypes::DType::Uint32
    );

    let weak = AbstractValueRef::new(ShapedArray::new(
        vec![BigInt::from(2)],
        jax::_src::dtypes::DType::Int32,
        true,
    ));
    let strong = AbstractValueRef::new(ShapedArray::new(
        vec![BigInt::from(2)],
        jax::_src::dtypes::DType::Int32,
        false,
    ));
    assert_eq!(
        utils::input_dtype(&weak, None).unwrap(),
        jax::_src::dtypes::DType::Int32
    );
    assert!(utils::argnum_weak_type(&[0], &[&weak, &strong]).unwrap());
    assert!(!utils::argnum_weak_type(&[1], &[&weak, &strong]).unwrap());
    let shaped = utils::ensure_shaped(&[&weak, &strong]).unwrap();
    assert!(shaped[0].ptr_eq(&weak));
    assert!(utils::ensure_shaped(&[&abstract_token()]).is_err());

    let spec = PartitionSpec::new(
        vec![
            PartitionInput::None,
            PartitionInput::Axes(vec!["x".to_owned(), "y".to_owned()]),
        ],
        BTreeSet::new(),
        BTreeSet::new(),
        None,
    )
    .unwrap();
    assert_eq!(utils::axis_pos(&spec, "y"), Some((1, vec!["x".to_owned()])));
    assert_eq!(utils::axis_pos(&spec, "z"), None);
}
