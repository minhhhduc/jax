//! Tests for `src/_src/lax_reference.rs` (upstream `jax/_src/lax_reference.py`).

use jax::_src::dtypes::DType;
use jax::_src::ndarray_host::{NdArrayValue, NdArrayScalar, NdArrayStorage};
use jax::_src::lax_reference as refs;

fn f32s(values: &[f32]) -> NdArrayValue {
    NdArrayValue::from_vec_f32(values.to_vec())
}

fn f64s(values: &[f64]) -> NdArrayValue {
    NdArrayValue::from_vec_f64(values.to_vec())
}

fn i32s(values: &[i32]) -> NdArrayValue {
    NdArrayValue::from_vec_i32(values.to_vec())
}

fn f64_values(array: &NdArrayValue) -> Vec<f64> {
    match array.storage() {
        NdArrayStorage::F64(values) => values.clone(),
        NdArrayStorage::F32(values) => values.iter().map(|value| f64::from(*value)).collect(),
        other => panic!("expected float storage, found {:?}", other.dtype()),
    }
}

fn i64_values(array: &NdArrayValue) -> Vec<i64> {
    match array.storage() {
        NdArrayStorage::I64(values) => values.clone(),
        NdArrayStorage::I32(values) => values.iter().map(|value| i64::from(*value)).collect(),
        NdArrayStorage::U8(values) => values.iter().map(|value| i64::from(*value)).collect(),
        other => panic!("expected integer storage, found {:?}", other.dtype()),
    }
}

fn assert_close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "expected {expected}, got {actual}"
    );
}

#[test]
fn elemental_math_matches_the_reference() {
    let values = f64s(&[2.5, -2.5, 0.5, -0.5, 1.4]);
    let rounded = refs::round(&values).unwrap();
    assert_eq!(f64_values(&rounded), vec![3.0, -3.0, 1.0, -1.0, 1.0]);

    let squares = refs::square(&f64s(&[3.0])).unwrap();
    assert_eq!(f64_values(&squares), vec![9.0]);
    let reciprocal = refs::reciprocal(&f64s(&[4.0])).unwrap();
    assert_eq!(f64_values(&reciprocal), vec![0.25]);
    let cbrt = refs::cbrt(&f64s(&[27.0])).unwrap();
    assert_close(f64_values(&cbrt)[0], 3.0, 1e-12);
    let rsqrt = refs::rsqrt(&f64s(&[4.0])).unwrap();
    assert_eq!(f64_values(&rsqrt), vec![0.5]);

    let exp2m1 = refs::exp2m1(&f64s(&[0.0, 1.0, 3.0])).unwrap();
    let values = f64_values(&exp2m1);
    assert_close(values[0], 0.0, 1e-15);
    assert_close(values[1], 1.0, 1e-15);
    assert_close(values[2], 7.0, 1e-12);
    let log2p1 = refs::log2p1(&f64s(&[0.0, 1.0, 3.0])).unwrap();
    let values = f64_values(&log2p1);
    assert_close(values[0], 0.0, 1e-15);
    assert_close(values[1], 1.0, 1e-15);
    assert_close(values[2], 2.0, 1e-12);

    let next = refs::nextafter(&f64s(&[1.0]), &f64s(&[2.0])).unwrap();
    assert_eq!(f64_values(&next), vec![1.0 + f64::EPSILON]);
    let finite = refs::is_finite(&f64s(&[1.0, f64::INFINITY, f64::NAN])).unwrap();
    match finite.storage() {
        NdArrayStorage::Bool(values) => assert_eq!(values, &vec![true, false, false]),
        other => panic!("unexpected storage {:?}", other.dtype()),
    }
}

#[test]
fn pi_trigonometry_matches_the_reference() {
    let x = f64s(&[0.0, 0.25, 0.5, 1.0, 1.5]);
    let sinpi = f64_values(&refs::sinpi(&x).unwrap());
    assert_eq!(sinpi[0], 0.0);
    assert_close(sinpi[1], std::f64::consts::FRAC_1_SQRT_2, 1e-12);
    assert_close(sinpi[2], 1.0, 1e-12);
    assert_eq!(sinpi[3], 0.0);

    let cospi = f64_values(&refs::cospi(&x).unwrap());
    assert_close(cospi[0], 1.0, 1e-12);
    assert_close(cospi[1], std::f64::consts::FRAC_1_SQRT_2, 1e-12);
    assert_eq!(cospi[2], 0.0);

    let tanpi = f64_values(&refs::tanpi(&f64s(&[0.25, 0.5])).unwrap());
    assert_close(tanpi[0], 1.0, 1e-12);
    assert_eq!(tanpi[1], f64::INFINITY);

    assert_close(
        f64_values(&refs::asinpi(&f64s(&[1.0])).unwrap())[0],
        0.5,
        1e-12,
    );
    assert_close(
        f64_values(&refs::acospi(&f64s(&[0.0])).unwrap())[0],
        0.5,
        1e-12,
    );
    assert_close(
        f64_values(&refs::atanpi(&f64s(&[1.0])).unwrap())[0],
        0.25,
        1e-12,
    );
    assert_close(
        f64_values(&refs::atan2pi(&f64s(&[1.0]), &f64s(&[1.0])).unwrap())[0],
        0.25,
        1e-12,
    );
    assert_close(
        f64_values(&refs::logistic(&f64s(&[0.0])).unwrap())[0],
        0.5,
        1e-12,
    );
}

#[test]
fn special_functions_match_known_values() {
    assert_close(
        f64_values(&refs::erf(&f64s(&[0.0, 1.0])).unwrap())[1],
        0.842_700_792_949_714_9,
        1e-14,
    );
    assert_close(
        f64_values(&refs::erfc(&f64s(&[1.0])).unwrap())[0],
        0.157_299_207_050_285_13,
        1e-14,
    );
    let erf_round_trip = refs::erf_inv(&refs::erf(&f64s(&[0.7])).unwrap()).unwrap();
    assert_close(f64_values(&erf_round_trip)[0], 0.7, 1e-12);
    assert_close(
        f64_values(&refs::lgamma(&f64s(&[5.0])).unwrap())[0],
        24.0_f64.ln(),
        1e-13,
    );
    assert_close(
        f64_values(&refs::digamma(&f64s(&[1.0])).unwrap())[0],
        -std::f64::consts::EULER_GAMMA,
        1e-14,
    );
    assert_close(
        f64_values(&refs::betainc(&f64s(&[2.0]), &f64s(&[3.0]), &f64s(&[0.5])).unwrap())[0],
        0.6875,
        1e-13,
    );
    assert_close(
        f64_values(&refs::igamma(&f64s(&[2.0]), &f64s(&[1.0])).unwrap())[0],
        0.264_241_117_657_115_4,
        1e-14,
    );
    assert_close(
        f64_values(&refs::igammac(&f64s(&[2.0]), &f64s(&[1.0])).unwrap())[0],
        0.735_758_882_342_884_6,
        1e-14,
    );
    assert_close(
        f64_values(&refs::bessel_i0e(&f64s(&[2.0])).unwrap())[0],
        0.308_508_322_553_671,
        1e-14,
    );
    assert_close(
        f64_values(&refs::bessel_i1e(&f64s(&[2.0])).unwrap())[0],
        0.215_269_289_248_936_1,
        1e-14,
    );
}

#[test]
fn integer_math_follows_source_semantics() {
    let mulhi = refs::mulhi(&i32s(&[1_073_741_824]), &i32s(&[8])).unwrap();
    assert_eq!(i64_values(&mulhi), vec![2]);
    let signed = refs::mulhi(&i32s(&[-2]), &i32s(&[-2])).unwrap();
    assert_eq!(i64_values(&signed), vec![0]);
    assert!(refs::mulhi(&f32s(&[1.0]), &f32s(&[1.0])).is_err());

    let div = refs::div(&i32s(&[-7]), &i32s(&[2])).unwrap();
    assert_eq!(i64_values(&div), vec![-3]);
    let rem = refs::rem(&i32s(&[-7, 7]), &i32s(&[2, -2])).unwrap();
    assert_eq!(i64_values(&rem), vec![-1, 1]);

    let popcount = refs::population_count(&i32s(&[-1, 0])).unwrap();
    assert_eq!(i64_values(&popcount), vec![32, 0]);
    let clz = refs::clz(&i32s(&[1, 0])).unwrap();
    assert_eq!(i64_values(&clz), vec![31, 32]);

    let fma = refs::fma(&f32s(&[1.0]), &f32s(&[2.0]), &f32s(&[3.0])).unwrap();
    match fma.storage() {
        NdArrayStorage::F32(values) => assert_eq!(values, &vec![5.0]),
        other => panic!("unexpected storage {:?}", other.dtype()),
    }
    let nan = refs::fma(&f32s(&[f32::NAN]), &f32s(&[1.0]), &f32s(&[1.0])).unwrap();
    match nan.storage() {
        NdArrayStorage::F32(values) => assert!(values[0].is_nan()),
        other => panic!("unexpected storage {:?}", other.dtype()),
    }
}

#[test]
fn bitcast_and_conversion_preserve_bits() {
    let bits = refs::bitcast_convert_type(&f32s(&[1.0]), DType::Int32).unwrap();
    assert_eq!(i64_values(&bits), vec![1_065_353_216]);
    let back = refs::bitcast_convert_type(&i32s(&[1_065_353_216]), DType::Float32).unwrap();
    assert_eq!(f64_values(&back), vec![1.0]);
    let wide =
        refs::bitcast_convert_type(&NdArrayValue::from_vec_u8(vec![0, 0, 128, 63]), DType::Float32)
            .unwrap();
    assert_eq!(f64_values(&wide), vec![1.0]);

    let converted = refs::convert_element_type(&f64s(&[1.9]), DType::Int32).unwrap();
    assert_eq!(i64_values(&converted), vec![1]);
    let clamped = refs::clamp(&f64s(&[0.0]), &f64s(&[-1.0, 2.0]), &f64s(&[1.0])).unwrap();
    assert_eq!(f64_values(&clamped), vec![0.0, 1.0]);
}

#[test]
fn shape_and_slicing_references_match_numpy() {
    let broadcasted = refs::broadcast(&i32s(&[1, 2]), &[2, 3]).unwrap();
    assert_eq!(broadcasted.shape(), &[2, 3, 2]);
    let in_dim = refs::broadcast_in_dim(&i32s(&[1, 2]), &[3, 2], &[1]).unwrap();
    assert_eq!(in_dim.shape(), &[3, 2]);

    let matrix = NdArrayValue::from_vec_i32(vec![1, 2, 3, 4, 5, 6])
        .reshape(&[2, 3])
        .unwrap();
    let reshaped = refs::reshape(&matrix, &[6], Some(&[1, 0])).unwrap();
    match reshaped.storage() {
        NdArrayStorage::I32(values) => assert_eq!(values, &vec![1, 4, 2, 5, 3, 6]),
        other => panic!("unexpected storage {:?}", other.dtype()),
    }

    let padded = refs::pad(&matrix, NdArrayScalar::F64(0.0), &[(1, 1, 0), (0, 2, 0)]).unwrap();
    assert_eq!(padded.shape(), &[4, 5]);
    let row = NdArrayValue::from_vec_i32(vec![1, 2]);
    let dilated = refs::pad(&row, NdArrayScalar::F64(0.0), &[(0, 0, 1)]).unwrap();
    match dilated.storage() {
        NdArrayStorage::I32(values) => assert_eq!(values, &vec![1, 0, 2]),
        other => panic!("unexpected storage {:?}", other.dtype()),
    }
    let trimmed = refs::pad(
        &NdArrayValue::from_vec_i32(vec![1, 2, 3, 4]),
        NdArrayScalar::F64(0.0),
        &[(-1, -1, 0)],
    )
    .unwrap();
    match trimmed.storage() {
        NdArrayStorage::I32(values) => assert_eq!(values, &vec![2, 3]),
        other => panic!("unexpected storage {:?}", other.dtype()),
    }

    let reversed = refs::rev(&NdArrayValue::from_vec_i32(vec![1, 2, 3]), &[0]).unwrap();
    match reversed.storage() {
        NdArrayStorage::I32(values) => assert_eq!(values, &vec![3, 2, 1]),
        other => panic!("unexpected storage {:?}", other.dtype()),
    }

    let strided = refs::slice(
        &NdArrayValue::from_vec_i32((0..6).collect()),
        &[0],
        &[6],
        Some(&[2]),
    )
    .unwrap();
    match strided.storage() {
        NdArrayStorage::I32(values) => assert_eq!(values, &vec![0, 2, 4]),
        other => panic!("unexpected storage {:?}", other.dtype()),
    }

    let section =
        refs::dynamic_slice(&NdArrayValue::from_vec_i32((1..7).collect()), &[1], &[3]).unwrap();
    match section.storage() {
        NdArrayStorage::I32(values) => assert_eq!(values, &vec![2, 3, 4]),
        other => panic!("unexpected storage {:?}", other.dtype()),
    }
    let truncated =
        refs::dynamic_slice(&NdArrayValue::from_vec_i32((1..7).collect()), &[4], &[3]).unwrap();
    match truncated.storage() {
        NdArrayStorage::I32(values) => assert_eq!(values, &vec![5, 6, 0]),
        other => panic!("unexpected storage {:?}", other.dtype()),
    }

    let updated = refs::dynamic_update_slice(
        &NdArrayValue::from_vec_i32(vec![1, 2, 3, 4, 5]),
        &NdArrayValue::from_vec_i32(vec![9, 9]),
        &[1],
    )
    .unwrap();
    match updated.storage() {
        NdArrayStorage::I32(values) => assert_eq!(values, &vec![1, 9, 9, 4, 5]),
        other => panic!("unexpected storage {:?}", other.dtype()),
    }

    let selected = refs::select(
        &NdArrayValue::from_vec_bool(vec![true, false]),
        &i32s(&[1, 2]),
        &i32s(&[3, 4]),
    )
    .unwrap();
    assert_eq!(i64_values(&selected), vec![1, 4]);
}

#[test]
fn reductions_sorting_and_contraction_match_numpy() {
    let reduced = refs::reduce(
        &i32s(&[1, 2, 3]),
        NdArrayScalar::I64(10),
        refs::ReduceComputation::Add,
        &[0],
    )
    .unwrap();
    assert_eq!(i64_values(&reduced), vec![16]);
    let maximum = refs::reduce(
        &i32s(&[1, 5, 3]),
        NdArrayScalar::I64(0),
        refs::ReduceComputation::Max,
        &[0],
    )
    .unwrap();
    assert_eq!(i64_values(&maximum), vec![5]);

    let sorted = refs::sort(&i32s(&[3, 1, 2]), -1).unwrap();
    assert_eq!(i64_values(&sorted), vec![1, 2, 3]);
    let (keys, values) = refs::sort_key_val(&i32s(&[3, 1, 2]), &i32s(&[30, 10, 20]), -1).unwrap();
    assert_eq!(i64_values(&keys), vec![1, 2, 3]);
    assert_eq!(i64_values(&values), vec![10, 20, 30]);

    let lhs = NdArrayValue::from_vec_f64(vec![1.0, 2.0, 3.0, 4.0])
        .reshape(&[2, 2])
        .unwrap();
    let rhs = NdArrayValue::from_vec_f64(vec![5.0, 6.0, 7.0, 8.0])
        .reshape(&[2, 2])
        .unwrap();
    let product = refs::dot_general(&lhs, &rhs, &((vec![1], vec![0]), (vec![], vec![]))).unwrap();
    assert_eq!(product.shape(), &[2, 2]);
    assert_eq!(f64_values(&product), vec![19.0, 22.0, 43.0, 50.0]);

    let batched_lhs = NdArrayValue::from_vec_f64(vec![1.0, 2.0, 3.0, 4.0])
        .reshape(&[2, 1, 2])
        .unwrap();
    let batched_rhs = NdArrayValue::from_vec_f64(vec![5.0, 6.0, 7.0, 8.0])
        .reshape(&[2, 2, 1])
        .unwrap();
    let batched = refs::dot_general(
        &batched_lhs,
        &batched_rhs,
        &((vec![2], vec![1]), (vec![0], vec![0])),
    )
    .unwrap();
    assert_eq!(batched.shape(), &[2, 1, 1]);
    assert_eq!(f64_values(&batched), vec![17.0, 53.0]);

    let complex_lhs = NdArrayValue::from_vec_c64(vec![num_complex::Complex32::new(1.0, 0.0)]);
    let complex_result = refs::dot_general(
        &complex_lhs,
        &complex_lhs,
        &((vec![], vec![]), (vec![], vec![])),
    )
    .expect("complex dot_general is supported");
    assert_eq!(complex_result.dtype(), DType::Complex64);
    assert_eq!(
        complex_result.storage(),
        &NdArrayStorage::C64(vec![num_complex::Complex32::new(1.0, 0.0)])
    );
}

#[test]
fn convolution_and_window_reductions_match_the_reference() {
    let ones = NdArrayValue::full(vec![1, 1, 3, 3], NdArrayScalar::F64(1.0)).unwrap();
    let kernel = NdArrayValue::from_vec_f64(vec![1.0, 2.0, 3.0, 4.0])
        .reshape(&[1, 1, 2, 2])
        .unwrap();
    let valid = refs::conv(&ones, &kernel, &[1, 1], &[(0, 0), (0, 0)]).unwrap();
    assert_eq!(valid.shape(), &[1, 1, 2, 2]);
    assert_eq!(f64_values(&valid), vec![10.0, 10.0, 10.0, 10.0]);

    let pads = refs::padtype_to_pads(&[3, 3], &[2, 2], &[1, 1], "SAME").unwrap();
    assert_eq!(pads, vec![(0, 1), (0, 1)]);
    let same = refs::conv(&ones, &kernel, &[1, 1], &pads).unwrap();
    assert_eq!(same.shape(), &[1, 1, 3, 3]);

    let general = refs::conv_general_dilated(
        &ones,
        &kernel,
        &[1, 1],
        "SAME",
        &[1, 1],
        &[1, 1],
        &("NCHW".to_owned(), "OIHW".to_owned(), "NCHW".to_owned()),
    )
    .unwrap();
    assert_eq!(general.shape(), &[1, 1, 3, 3]);

    let vector = NdArrayValue::from_vec_f64(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let summed = refs::reduce_window(
        &vector,
        NdArrayScalar::F64(0.0),
        refs::ReduceComputation::Add,
        &[2],
        &[1],
        "VALID",
        &[1],
    )
    .unwrap();
    assert_eq!(f64_values(&summed), vec![3.0, 5.0, 7.0, 9.0, 11.0]);
    let maximum = refs::reduce_window(
        &vector,
        NdArrayScalar::F64(f64::NEG_INFINITY),
        refs::ReduceComputation::Max,
        &[2],
        &[1],
        "VALID",
        &[1],
    )
    .unwrap();
    assert_eq!(f64_values(&maximum), vec![2.0, 3.0, 4.0, 5.0, 6.0]);
}

#[test]
fn top_k_returns_descending_values_and_indices() {
    let (values, indices) = refs::top_k(&f64s(&[1.0, 5.0, 3.0]), 2, -1, true).unwrap();
    assert_eq!(f64_values(&values), vec![5.0, 3.0]);
    assert_eq!(i64_values(&indices), vec![1, 2]);
}

#[test]
fn ragged_dot_groups_row_ranges() {
    // lhs rows 0..2 use rhs[0]; rows 2..3 use rhs[1].
    let lhs = NdArrayValue::from_vec_f64(vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0])
        .reshape(&[3, 2])
        .unwrap();
    let rhs = NdArrayValue::from_vec_f64(vec![
        10.0, 20.0, 30.0, 40.0, // group 0: [[10, 20], [30, 40]]
        1.0, 1.0, 2.0, 2.0, // group 1: [[1, 1], [2, 2]]
    ])
    .reshape(&[2, 2, 2])
    .unwrap();
    let group_sizes = NdArrayValue::from_vec_i64(vec![2, 1]);
    let out = refs::ragged_dot(&lhs, &rhs, &group_sizes).unwrap();
    assert_eq!(out.shape(), &[3, 2]);
    let values = f64_values(&out);
    // rows 0..2 get group 0 products, row 2 gets group 1.
    assert_eq!(values[0], 10.0);
    assert_eq!(values[1], 20.0);
    assert_eq!(values[2], 30.0);
    assert_eq!(values[3], 40.0);
    assert_eq!(values[4], 3.0);
    assert_eq!(values[5], 3.0);

    let mismatch = refs::ragged_dot(&lhs, &rhs, &NdArrayValue::from_vec_i64(vec![3, 1]));
    assert!(mismatch.is_err());
}
