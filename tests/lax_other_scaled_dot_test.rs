//! Ports of the `jax/_src/lax/other.py`, `convolution.py` dimension-number
//! helpers and `scaled_dot.py` behavior checks.

use std::any::Any;
use std::sync::Arc;

use jax::_src::core::{
    AbstractValueRef, CoreIrValue, ShapedArray, SourceError, SourceErrorClass,
};
use jax::_src::dtypes::DType;
use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
use jax::_src::lax::convolution::{
    ConvDimensionNumbers, ConvDimensionNumbersSpec, PaddingSpec, conv_dimension_numbers,
    conv_general_dilated, spec_roles,
};
use jax::_src::lax::{lax, other, scaled_dot};
use num_bigint::BigInt;

fn f32_arr(shape: &[usize], data: Vec<f32>) -> CoreIrValue {
    let dims: Vec<isize> = shape.iter().map(|dim| *dim as isize).collect();
    Arc::new(NdArrayValue::from_vec_f32(data).reshape(&dims).unwrap()) as CoreIrValue
}

fn f32_data(value: &CoreIrValue) -> Vec<f32> {
    let host = (&**value as &dyn Any)
        .downcast_ref::<NdArrayValue>()
        .expect("expected NdArrayValue");
    match host.storage() {
        NdArrayStorage::F32(values) => values.clone(),
        other => panic!("expected f32 storage, got {other:?}"),
    }
}

fn shape_of(value: &CoreIrValue) -> Vec<usize> {
    let host = (&**value as &dyn Any)
        .downcast_ref::<NdArrayValue>()
        .expect("expected NdArrayValue");
    host.shape().to_vec()
}

fn aval(shape: &[usize], dtype: DType) -> AbstractValueRef {
    AbstractValueRef::new(ShapedArray::new(
        shape.iter().map(|&dim| BigInt::from(dim)).collect(),
        dtype,
        false,
    ))
}

fn source_error(error: jax::_src::core::CoreIrError) -> SourceError {
    match error {
        jax::_src::core::CoreIrError::Source(error) => error,
        other => panic!("expected a source error, got {other:?}"),
    }
}

fn int_tuple(values: &[usize]) -> CoreIrValue {
    Arc::new(jax::_src::tree_util::RustTreeTuple(
        values
            .iter()
            .map(|&value| Arc::new(BigInt::from(value)) as CoreIrValue)
            .collect(),
    )) as CoreIrValue
}

fn dimension_numbers_param(
    dimension_numbers: &((Vec<usize>, Vec<usize>), (Vec<usize>, Vec<usize>)),
) -> CoreIrValue {
    let pair = |lhs: &[usize], rhs: &[usize]| {
        Arc::new(jax::_src::tree_util::RustTreeTuple(vec![
            int_tuple(lhs),
            int_tuple(rhs),
        ])) as CoreIrValue
    };
    Arc::new(jax::_src::tree_util::RustTreeTuple(vec![
        pair(&dimension_numbers.0.0, &dimension_numbers.0.1),
        pair(&dimension_numbers.1.0, &dimension_numbers.1.1),
    ])) as CoreIrValue
}

#[test]
fn logaddexp_and_logaddexp2_match_the_stable_formulas() {
    // Real branch: log(exp(x1) + exp(x2)) without overflow.
    let x1 = f32_arr(&[3], vec![1.0, 1000.0, f32::NEG_INFINITY]);
    let x2 = f32_arr(&[3], vec![2.0, -1000.0, f32::NEG_INFINITY]);
    let out = other::logaddexp(&x1, &x2).unwrap();
    let values = f32_data(&out);
    let expected = (1.0f32.exp() + 2.0f32.exp()).ln();
    assert!((values[0] - expected).abs() < 1e-6);
    assert_eq!(values[1], 1000.0);
    assert_eq!(values[2], f32::NEG_INFINITY);

    // NaNs of the same sign collapse to the unstable sum (source `select`).
    let inf = f32_arr(&[1], vec![f32::INFINITY]);
    let out = other::logaddexp(&inf, &inf).unwrap();
    assert_eq!(f32_data(&out), vec![f32::INFINITY]);

    // log2 branch.
    let x1 = f32_arr(&[2], vec![1.0, 0.0]);
    let x2 = f32_arr(&[2], vec![2.0, 0.0]);
    let out = other::logaddexp2(&x1, &x2).unwrap();
    let values = f32_data(&out);
    assert!((values[0] - 6.0f32.log2()).abs() < 1e-6);
    assert!((values[1] - 1.0).abs() < 1e-6);

    // Source JVP: d/dt logaddexp(x1, x2) = t1 * logistic(x1 - x2) + t2 * logistic(x2 - x1).
    let x1 = f32_arr(&[1], vec![1.0]);
    let x2 = f32_arr(&[1], vec![2.0]);
    let t1 = f32_arr(&[1], vec![1.0]);
    let t2 = f32_arr(&[1], vec![0.0]);
    let (primal, tangent) = other::logaddexp_jvp((&x1, &x2), (&t1, &t2)).unwrap();
    let expected_primal = (1.0f32.exp() + 2.0f32.exp()).ln();
    assert!((f32_data(&primal)[0] - expected_primal).abs() < 1e-6);
    let expected = 1.0 / (1.0 + 1.0f32.exp());
    assert!((f32_data(&tangent)[0] - expected).abs() < 1e-6);

    let (_, tangent) = other::logaddexp2_jvp((&x1, &x2), (&t1, &t2)).unwrap();
    let expected = 1.0 / (1.0 + 2.0f32);
    assert!((f32_data(&tangent)[0] - expected).abs() < 1e-6);
}

#[test]
fn logaddexp_complex_branch_reports_the_maximum_provider_boundary() {
    // The pinned source takes `lax.max(x1, x2)` before branching on the dtype
    // class, so the complex branch requires a complex `maximum`, which neither
    // StableHLO nor the host-array substrate defines. The port keeps the
    // source composition and reports the provider boundary instead of
    // inventing a complex ordering.
    let x1 = Arc::new(NdArrayValue::from_vec_c64(vec![num_complex::Complex32::new(1.0, 1.0)]))
        as CoreIrValue;
    let x2 = Arc::new(NdArrayValue::from_vec_c64(vec![num_complex::Complex32::new(2.0, 0.5)]))
        as CoreIrValue;
    let error = other::logaddexp(&x1, &x2).unwrap_err();
    assert!(
        source_error(error)
            .message()
            .contains("do not support maximum for dtype complex64"),
        "expected the complex `maximum` provider boundary"
    );
}

#[test]
fn conv_dimension_numbers_canonicalizes_specs_and_rejects_bad_ones() {
    // `None` keeps the identity permutations.
    let numbers = conv_dimension_numbers(&[1, 3, 5, 5], &[2, 3, 2, 2], None).unwrap();
    assert_eq!(
        numbers,
        ConvDimensionNumbers {
            lhs_spec: vec![0, 1, 2, 3],
            rhs_spec: vec![0, 1, 2, 3],
            out_spec: vec![0, 1, 2, 3],
        }
    );
    assert_eq!(spec_roles(&numbers.lhs_spec, 'N', 'C'), "NC01");
    assert_eq!(spec_roles(&numbers.rhs_spec, 'O', 'I'), "OI01");

    // Character specs become XLA permutations ordered by the rhs spatial labels.
    let spec = ConvDimensionNumbersSpec::Strings {
        lhs_spec: "NHWC",
        rhs_spec: "HWIO",
        out_spec: "NHWC",
    };
    let numbers = conv_dimension_numbers(&[1, 5, 5, 3], &[2, 2, 3, 8], Some(&spec)).unwrap();
    assert_eq!(numbers.lhs_spec, vec![0, 3, 1, 2]);
    assert_eq!(numbers.rhs_spec, vec![3, 2, 0, 1]);
    assert_eq!(numbers.out_spec, vec![0, 3, 1, 2]);
    assert_eq!(spec_roles(&numbers.lhs_spec, 'N', 'C'), "N01C");
    assert_eq!(spec_roles(&numbers.rhs_spec, 'O', 'I'), "01IO");
    assert_eq!(spec_roles(&numbers.out_spec, 'N', 'C'), "N01C");

    // Rank mismatch.
    let error = conv_dimension_numbers(&[1, 3], &[1, 3, 3], None).unwrap_err();
    assert_eq!(
        source_error(error).class(),
        SourceErrorClass::TypeError
    );
    // Duplicate spatial characters.
    let spec = ConvDimensionNumbersSpec::Strings {
        lhs_spec: "NCHH",
        rhs_spec: "HHIO",
        out_spec: "NCHW",
    };
    let error = conv_dimension_numbers(&[1, 5, 5, 3], &[2, 2, 3, 8], Some(&spec)).unwrap_err();
    assert!(source_error(error).message().contains("duplicate characters"));
    // Mismatched spatial label sets.
    let spec = ConvDimensionNumbersSpec::Strings {
        lhs_spec: "NCHW",
        rhs_spec: "HWIO",
        out_spec: "NCHD",
    };
    let error = conv_dimension_numbers(&[1, 3, 5, 5], &[2, 2, 3, 8], Some(&spec)).unwrap_err();
    assert!(source_error(error)
        .message()
        .contains("same set of spatial characters"));
    // Wrong spec length for the rank.
    let spec = ConvDimensionNumbersSpec::Strings {
        lhs_spec: "NC",
        rhs_spec: "OI",
        out_spec: "NC",
    };
    let error = conv_dimension_numbers(&[1, 3, 5, 5], &[2, 2, 3, 8], Some(&spec)).unwrap_err();
    assert!(source_error(error)
        .message()
        .contains("must have len equal to the ndim"));
}

#[test]
fn padtype_to_pads_resolves_same_same_lower_and_valid() {
    let shape = |values: &[i64]| -> Vec<BigInt> {
        values.iter().map(|&value| BigInt::from(value)).collect()
    };
    let pads = lax::padtype_to_pads(
        &shape(&[5]),
        &shape(&[2]),
        &shape(&[2]),
        lax::PaddingType::Same,
    )
    .unwrap();
    assert_eq!(pads, vec![(BigInt::from(0), BigInt::from(1))]);
    let pads = lax::padtype_to_pads(
        &shape(&[5]),
        &shape(&[2]),
        &shape(&[2]),
        lax::PaddingType::SameLower,
    )
    .unwrap();
    assert_eq!(pads, vec![(BigInt::from(1), BigInt::from(0))]);
    let pads = lax::padtype_to_pads(
        &shape(&[5, 4]),
        &shape(&[3, 2]),
        &shape(&[1, 2]),
        lax::PaddingType::Valid,
    )
    .unwrap();
    assert_eq!(
        pads,
        vec![
            (BigInt::from(0), BigInt::from(0)),
            (BigInt::from(0), BigInt::from(0))
        ]
    );
    assert!(lax::PaddingType::parse("bogus").is_err());
    assert_eq!(lax::PaddingType::parse("same_lower").unwrap(), lax::PaddingType::SameLower);
}

#[test]
fn conv_general_dilated_patches_extracts_windows() {
    // 1-D: lhs = [1, 2, 3] with one channel and a length-2 window.
    let lhs = f32_arr(&[1, 1, 3], vec![1.0, 2.0, 3.0]);
    let patches = other::conv_general_dilated_patches(
        &lhs,
        &[2],
        &[1],
        &PaddingSpec::Type(lax::PaddingType::Valid),
        None,
        None,
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(shape_of(&patches), vec![1, 2, 2]);
    assert_eq!(f32_data(&patches), vec![1.0, 2.0, 2.0, 3.0]);

    // `SAME` resolves to (0, 1) padding for this geometry.
    let patches = other::conv_general_dilated_patches(
        &lhs,
        &[2],
        &[2],
        &PaddingSpec::Type(lax::PaddingType::Same),
        None,
        None,
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(shape_of(&patches), vec![1, 2, 2]);
    assert_eq!(f32_data(&patches), vec![1.0, 3.0, 2.0, 0.0]);

    // 2-D patches flatten the receptive field into the channel axis.
    let lhs = f32_arr(&[1, 1, 2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    let patches = other::conv_general_dilated_patches(
        &lhs,
        &[2, 2],
        &[1, 1],
        &PaddingSpec::Type(lax::PaddingType::Valid),
        None,
        None,
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(shape_of(&patches), vec![1, 4, 1, 1]);
    assert_eq!(f32_data(&patches), vec![1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn conv_general_dilated_local_applies_unshared_kernels() {
    // lhs = [1, 2, 3]; each output position gets its own length-2 kernel.
    let lhs = f32_arr(&[1, 1, 3], vec![1.0, 2.0, 3.0]);
    let rhs = f32_arr(&[2, 2, 2], vec![1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0]);
    let out = other::conv_general_dilated_local(
        &lhs,
        &rhs,
        &[1],
        &PaddingSpec::Type(lax::PaddingType::Valid),
        &[2],
        None,
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(shape_of(&out), vec![1, 2, 2]);
    // out[o][s] = sum_i patches[i][s] * rhs[o][i][s].
    assert_eq!(f32_data(&out), vec![1.0, 3.0, 2.0, 2.0]);
}

#[test]
fn conv_general_dilated_rejects_batch_groups_and_string_dilation() {
    let lhs = f32_arr(&[1, 1, 3], vec![1.0, 2.0, 3.0]);
    let rhs = f32_arr(&[2, 1, 2], vec![1.0, 1.0, 1.0, 1.0]);
    let error = conv_general_dilated(
        &lhs,
        &rhs,
        &[1],
        &PaddingSpec::Type(lax::PaddingType::Valid),
        None,
        None,
        None,
        1,
        2,
        None,
    )
    .unwrap_err();
    assert_eq!(
        source_error(error).class(),
        SourceErrorClass::NotImplementedError
    );
    let error = conv_general_dilated(
        &lhs,
        &rhs,
        &[1],
        &PaddingSpec::Type(lax::PaddingType::Valid),
        Some(&[2]),
        None,
        None,
        1,
        1,
        None,
    )
    .unwrap_err();
    assert!(source_error(error)
        .message()
        .contains("String padding is not implemented for transposed convolution"));
}

#[test]
fn scaled_dot_validates_inputs_like_the_source() {
    let numbers = ((vec![1], vec![0]), (vec![], vec![]));
    // Contracting sizes must match.
    let error = scaled_dot::scaled_dot_validate_inputs(
        &[3, 4],
        &[5, 8],
        None,
        None,
        &numbers,
    )
    .unwrap_err();
    assert!(source_error(error)
        .message()
        .contains("LHS contracting dim 1 of size 4 does not match RHS contracting dim 0 of size 5."));

    // Rank mismatch across operands and scales.
    let error = scaled_dot::scaled_dot_validate_inputs(
        &[3, 4],
        &[4, 5],
        Some(&[3]),
        None,
        &numbers,
    )
    .unwrap_err();
    assert!(source_error(error)
        .message()
        .contains("All input tensors must have the same rank"));

    // Batch sizes must agree.
    let batched = ((vec![2], vec![2]), (vec![0], vec![0]));
    let error = scaled_dot::scaled_dot_validate_inputs(
        &[2, 3, 4],
        &[4, 4, 5],
        None,
        None,
        &batched,
    )
    .unwrap_err();
    assert!(source_error(error)
        .message()
        .contains("All input tensors must have the same batch dimension size for batch dims (0, 0)."));

    // Scale sub-channel ratio must be at least 2.
    let error = scaled_dot::validate_operand_scale("LHS", &[4, 4], &[4, 4], &[1]).unwrap_err();
    assert!(source_error(error)
        .message()
        .contains("The ratio of LHS contracting dim 1 to its scale's dim size (1) must be at least 2."));
    // Non-contracting dims must match the scale exactly.
    let error = scaled_dot::validate_operand_scale("RHS", &[4, 4], &[2, 1], &[1]).unwrap_err();
    assert!(source_error(error)
        .message()
        .contains("RHS dim 0 of size 4 does not match scale dim size 2."));
    // Valid sub-channel scale.
    assert!(scaled_dot::validate_operand_scale("LHS", &[4, 4], &[4, 2], &[1]).is_ok());
}

#[test]
fn scaled_dot_abstract_eval_reports_shape_and_default_dtype() {
    let params: jax::_src::core::JaxprParams = Arc::new(std::sync::RwLock::new(
        [(
            "dimension_numbers".to_owned(),
            dimension_numbers_param(&((vec![1], vec![0]), (vec![], vec![]))),
        )]
        .into_iter()
        .collect(),
    ));
    let lhs = aval(&[3, 4], DType::Float32);
    let rhs = aval(&[4, 5], DType::Float32);
    let lhs_scale = aval(&[3, 1], DType::Float8E8M0Fnu);
    let rhs_scale = aval(&[1, 5], DType::Float8E8M0Fnu);
    let out = scaled_dot::scaled_dot_abstract_eval(&[&lhs, &rhs, &lhs_scale, &rhs_scale], &params)
        .unwrap();
    let comparison = out.comparison().expect("shaped result");
    assert_eq!(comparison.shape, vec![BigInt::from(3), BigInt::from(5)]);
    assert_eq!(comparison.dtype, DType::Bfloat16);

    // Source rejects 0- and 1-rank operands through the public entry point.
    let vector = f32_arr(&[4], vec![1.0, 2.0, 3.0, 4.0]);
    let error = scaled_dot::scaled_dot(&vector, &vector, None, None, None, None).unwrap_err();
    assert!(source_error(error)
        .message()
        .contains("scaled_dot does not support 0-rank and 1-rank operands."));
}

#[test]
fn scaled_dot_scale_broadcast_repeats_subchannel_scales() {
    let scale = f32_arr(&[2, 1], vec![2.0, 3.0]);
    let out = scaled_dot::scale_broadcast(&scale, &[2, 4], &[1]).unwrap();
    assert_eq!(shape_of(&out), vec![2, 4]);
    assert_eq!(f32_data(&out), vec![2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0]);
}
