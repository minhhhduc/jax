//! Port checks for `jax/_src/lax/parallel.py` and the fixed `lax.reduce_*`
//! primitives it composes.

use std::any::Any;
use std::sync::Arc;

use jax::_src::core::{AbstractValueRef, CoreIrValue, ShapedArray, SourceError};
use jax::_src::dtypes::DType;
use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
use jax::_src::lax::parallel::{
    AxisName, AxisSizes, all_to_all_axes, allreduce_abstract_eval, check_unreduced_kind,
    pbroadcast_dynamic_checks, pmax, pmean, pmin, precv_abstract_value, psum,
    validate_collective_axes, validate_reduce_axis_index_groups,
};
use jax::_src::lax::lax;
use num_bigint::BigInt;

fn f32_arr(shape: &[usize], data: Vec<f32>) -> CoreIrValue {
    let dims: Vec<isize> = shape.iter().map(|dim| *dim as isize).collect();
    Arc::new(NdArrayValue::from_vec_f32(data).reshape(&dims).unwrap()) as CoreIrValue
}

fn bool_arr(shape: &[usize], data: Vec<bool>) -> CoreIrValue {
    let dims: Vec<isize> = shape.iter().map(|dim| *dim as isize).collect();
    Arc::new(NdArrayValue::from_vec_bool(data).reshape(&dims).unwrap()) as CoreIrValue
}

fn host(value: &CoreIrValue) -> &NdArrayValue {
    (&**value as &dyn Any)
        .downcast_ref::<NdArrayValue>()
        .expect("expected NdArrayValue")
}

fn f32_data(value: &CoreIrValue) -> Vec<f32> {
    match host(value).storage() {
        NdArrayStorage::F32(values) => values.clone(),
        other => panic!("expected f32 storage, got {other:?}"),
    }
}

fn i32_data(value: &CoreIrValue) -> Vec<i32> {
    match host(value).storage() {
        NdArrayStorage::I32(values) => values.clone(),
        other => panic!("expected i32 storage, got {other:?}"),
    }
}

fn source_error(error: jax::_src::core::CoreIrError) -> SourceError {
    match error {
        jax::_src::core::CoreIrError::Source(error) => error,
        other => panic!("expected a source error, got {other:?}"),
    }
}

fn aval(shape: &[usize], dtype: DType) -> AbstractValueRef {
    AbstractValueRef::new(ShapedArray::new(
        shape.iter().map(|&dim| BigInt::from(dim)).collect(),
        dtype,
        false,
    ))
}

#[test]
fn axis_index_groups_must_cover_all_indices_once() {
    assert!(validate_reduce_axis_index_groups(None).is_ok());
    assert!(validate_reduce_axis_index_groups(Some(&[vec![0, 1], vec![2, 3]])).is_ok());
    let error = validate_reduce_axis_index_groups(Some(&[vec![0, 1], vec![1, 2]])).unwrap_err();
    assert!(source_error(error)
        .message()
        .contains("axis_index_groups must cover all indices exactly once"));
    let error = validate_reduce_axis_index_groups(Some(&[vec![0, 2]])).unwrap_err();
    assert!(source_error(error)
        .message()
        .contains("axis_index_groups must cover all indices exactly once"));

    let error = validate_collective_axes(
        &[AxisName::named("i"), AxisName::Positional(0)],
        Some(&[vec![0, 1]]),
    )
    .unwrap_err();
    assert!(source_error(error)
        .message()
        .contains("axis_index_groups only supported for sums over just named axes"));
}

#[test]
fn psum_uses_the_concrete_fast_path() {
    let x = f32_arr(&[3], vec![1.0, 2.0, 3.0]);
    let sizes = AxisSizes::new().with("i", 4);
    let out = psum(&x, &[AxisName::named("i")], None, &sizes).unwrap();
    assert_eq!(f32_data(&out), vec![4.0, 8.0, 12.0]);

    // Size-one axis is the identity.
    let sizes = AxisSizes::new().with("i", 1);
    let out = psum(&x, &[AxisName::named("i")], None, &sizes).unwrap();
    assert_eq!(f32_data(&out), vec![1.0, 2.0, 3.0]);

    // Replica groups use the group size.
    let sizes = AxisSizes::new();
    let groups = vec![vec![0, 1], vec![2, 3]];
    let out = psum(&x, &[AxisName::named("i")], Some(&groups), &sizes).unwrap();
    assert_eq!(f32_data(&out), vec![2.0, 4.0, 6.0]);

    // Boolean operands are converted to int32 first.
    let mask = bool_arr(&[2], vec![true, false]);
    let sizes = AxisSizes::new().with("i", 3);
    let out = psum(&mask, &[AxisName::named("i")], None, &sizes).unwrap();
    assert_eq!(host(&out).dtype(), DType::Int32);
    assert_eq!(i32_data(&out), vec![3, 0]);

    // Positional axes reduce the array locally.
    let matrix = f32_arr(&[2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    let out = psum(&matrix, &[AxisName::Positional(0)], None, &AxisSizes::new()).unwrap();
    assert_eq!(host(&out).shape(), &[2]);
    assert_eq!(f32_data(&out), vec![4.0, 6.0]);

    // Unbound named axes report the source NameError.
    let error = source_error(
        psum(&x, &[AxisName::named("missing")], None, &AxisSizes::new()).unwrap_err(),
    );
    assert_eq!(
        error.class(),
        jax::_src::core::SourceErrorClass::NameError
    );
    assert!(error.message().contains("Found an unbound axis name: missing."));
}

#[test]
fn pmean_chooses_and_collectives_match_the_source_paths() {
    let x = f32_arr(&[2], vec![2.0, 6.0]);
    let sizes = AxisSizes::new().with("i", 4);
    let out = pmean(&x, &[AxisName::named("i")], None, &sizes).unwrap();
    assert_eq!(f32_data(&out), vec![2.0, 6.0]);

    // Positional pmax/pmin reduce locally; named axes need a mapped context.
    let matrix = f32_arr(&[2, 2], vec![1.0, 4.0, 3.0, 2.0]);
    let out = pmax(&matrix, &[AxisName::Positional(0)], None).unwrap();
    assert_eq!(f32_data(&out), vec![3.0, 4.0]);
    let out = pmin(&matrix, &[AxisName::Positional(1)], None).unwrap();
    assert_eq!(f32_data(&out), vec![1.0, 2.0]);

    let error = pmax(&matrix, &[AxisName::named("i")], None).unwrap_err();
    assert!(source_error(error)
        .message()
        .contains("requires a mapped axis context/device mesh"));
}

#[test]
fn allreduce_abstract_eval_keeps_named_axes_and_drops_positional_ones() {
    let operand = aval(&[3, 4], DType::Float32);
    let named = allreduce_abstract_eval(&operand, &[AxisName::named("i")], None).unwrap();
    let comparison = named.comparison().expect("shaped result");
    assert_eq!(
        comparison.shape,
        vec![BigInt::from(3), BigInt::from(4)]
    );
    assert_eq!(comparison.dtype, DType::Float32);

    let positional =
        allreduce_abstract_eval(&operand, &[AxisName::Positional(0)], None).unwrap();
    let comparison = positional.comparison().expect("shaped result");
    assert_eq!(comparison.shape, vec![BigInt::from(4)]);
}

#[test]
fn fixed_reductions_match_the_reduce_op_shape_rule() {
    let matrix = f32_arr(&[2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let sums = lax::reduce_sum(&matrix, &[0]).unwrap();
    assert_eq!(f32_data(&sums), vec![5.0, 7.0, 9.0]);
    let maxima = lax::reduce_max(&matrix, &[1]).unwrap();
    assert_eq!(f32_data(&maxima), vec![3.0, 6.0]);
    let minima = lax::reduce_min(&matrix, &[0, 1]).unwrap();
    assert_eq!(f32_data(&minima), vec![1.0]);
    let products = lax::reduce_prod(&matrix, &[1]).unwrap();
    assert_eq!(f32_data(&products), vec![6.0, 120.0]);

    // Duplicate and out-of-bounds axes use the source messages.
    let error = lax::reduce_sum(&matrix, &[0, 0]).unwrap_err();
    assert!(source_error(error)
        .message()
        .contains("duplicate value in 'axes' of reduction: (0, 0)"));
    let error = lax::reduce_sum(&matrix, &[2]).unwrap_err();
    assert!(source_error(error)
        .message()
        .contains("reduction axes (2,) contains out-of-bounds indices for float32[2,3]."));
}

#[test]
fn all_to_all_axis_rules_match_the_source() {
    // Until-tiled: group size must equal the split dimension.
    assert_eq!(
        all_to_all_axes(&[4, 8], 0, 1, 4, "i", false).unwrap(),
        (0, 2)
    );
    assert_eq!(
        all_to_all_axes(&[4, 8], 1, 0, 8, "i", false).unwrap(),
        (1, 0)
    );
    assert_eq!(
        all_to_all_axes(&[4, 8], -2, -1, 4, "i", false).unwrap(),
        (0, 2)
    );
    assert!(source_error(all_to_all_axes(&[4, 8], 0, 1, 2, "i", false).unwrap_err())
        .message()
        .contains("all_to_all requires the size of the mapped axis axis_name to equal x.shape[split_axis], but they are 2 and 4 respectively."));

    // Tiled: the split dimension must divide the group size.
    assert_eq!(
        all_to_all_axes(&[8, 4], 0, 1, 4, "i", true).unwrap(),
        (0, 1)
    );
    assert!(source_error(all_to_all_axes(&[6, 4], 0, 1, 4, "i", true).unwrap_err())
        .message()
        .contains("The size of all_to_all split_axis (6) has to be divisible by the size of the named axis i (4)"));
    assert!(source_error(all_to_all_axes(&[6, 4], 2, 0, 4, "i", true).unwrap_err())
        .message()
        .contains("axis 2 is out of bounds for array of dimension 2"));
}

#[test]
fn unreduced_kind_and_pbroadcast_precv_rules() {
    assert!(check_unreduced_kind("pmean", "reduced", "reduced").is_ok());
    assert!(source_error(check_unreduced_kind("pmean", "vary", "reduced").unwrap_err())
        .message()
        .contains(
            "pmean cannot accept args with unreduced_kind=vary. Expected unreduced_kind=reduced"
        ));

    assert!(pbroadcast_dynamic_checks(DType::Int32, 0).is_ok());
    assert!(source_error(pbroadcast_dynamic_checks(DType::Float32, 0).unwrap_err())
        .message()
        .contains("pbroadcast dynamic source must be an i32 array, got float32"));
    assert!(source_error(pbroadcast_dynamic_checks(DType::Int32, 1).unwrap_err())
        .message()
        .contains("pbroadcast dynamic source must be a scalar"));

    let recv = precv_abstract_value(&[3, 4], DType::Float32);
    let comparison = recv.comparison().expect("shaped aval");
    assert_eq!(comparison.shape, vec![BigInt::from(3), BigInt::from(4)]);
    assert_eq!(comparison.dtype, DType::Float32);
}
