//! JAX 0.12.1 indexing, packing and array manipulation edge cases.
use jax::_src::core::{CoreIrError, CoreIrValue, SourceErrorClass};
use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
use jax::_src::lax::eval::value_as_ndarray_host;
use jax::numpy::lax_numpy as np;
use std::sync::Arc;

fn ints(v: &[i32]) -> CoreIrValue {
    Arc::new(NdArrayValue::from_vec_i32(v.to_vec()))
}
fn bytes(v: &[u8]) -> CoreIrValue {
    Arc::new(NdArrayValue::from_vec_u8(v.to_vec()))
}
fn floats(v: &[f32]) -> CoreIrValue {
    Arc::new(NdArrayValue::from_vec_f32(v.to_vec()))
}

#[track_caller]
fn array(result: Result<CoreIrValue, CoreIrError>) -> NdArrayValue {
    value_as_ndarray_host(&result.unwrap()).unwrap()
}

#[track_caller]
fn diagnostic(result: Result<CoreIrValue, CoreIrError>, class: SourceErrorClass, message: &str) {
    let err = result.unwrap_err();
    assert_eq!(err.source_class(), Some(class));
    assert!(err.to_string().contains(message), "{err}");
}

#[test]
fn digitize_decreasing_bins_respects_equal_edges() {
    let bins = ints(&[3, 2, 1]);
    let x = ints(&[0, 1, 2, 3, 4]);
    for (right, expected) in [(false, vec![3, 2, 1, 0, 0]), (true, vec![3, 3, 2, 1, 0])] {
        assert_eq!(
            array(np::digitize(&x, &bins, right)).storage(),
            &NdArrayStorage::I32(expected)
        );
    }
}

#[test]
fn digitize_requires_vector_bins() {
    let bins = np::array_from_i32(&[1, 2], &[1, 2]).unwrap();
    diagnostic(
        np::digitize(&ints(&[1]), &bins, false),
        SourceErrorClass::ValueError,
        "bins must be a 1-dimensional array",
    );
}

#[test]
fn unravel_negative_and_out_of_range_indices() {
    let coords = np::unravel_index(&ints(&[-7, -6, -1, 0, 5, 6, 7]), &[2, 3]).unwrap();
    assert_eq!(
        value_as_ndarray_host(&coords[0]).unwrap().storage(),
        &NdArrayStorage::I32(vec![0, 0, 1, 0, 1, 1, 1])
    );
    assert_eq!(
        value_as_ndarray_host(&coords[1]).unwrap().storage(),
        &NdArrayStorage::I32(vec![0, 0, 2, 0, 2, 2, 2])
    );
}

#[test]
fn take_default_fills_missing_float_values() {
    let out = array(np::take(&floats(&[1., 2.]), &[-3, -1, 0, 2], None));
    let NdArrayStorage::F32(v) = out.storage() else {
        panic!("expected float32")
    };
    assert!(v[0].is_nan() && v[3].is_nan());
    assert_eq!(&v[1..3], &[2., 1.]);
}

#[test]
fn take_default_fills_missing_signed_integers() {
    let out = array(np::take(&ints(&[1, 2]), &[-3, -1, 0, 2], None));
    assert_eq!(
        out.storage(),
        &NdArrayStorage::I32(vec![i32::MIN, 2, 1, i32::MIN])
    );
}

#[test]
fn bincount_clips_negatives_to_zero() {
    assert_eq!(
        array(np::bincount(&ints(&[-2, 0, 2]), None, 4)).storage(),
        &NdArrayStorage::I32(vec![2, 0, 1, 0])
    );
}

#[test]
fn weighted_bincount_clips_negatives_to_zero() {
    assert_eq!(
        array(np::bincount(
            &ints(&[-2, 0, 2]),
            Some(&floats(&[1., 3., 5.])),
            0
        ))
        .storage(),
        &NdArrayStorage::F32(vec![4., 0., 5.])
    );
}

#[test]
fn bincount_rejects_float() {
    diagnostic(
        np::bincount(&floats(&[0.5]), None, 0),
        SourceErrorClass::TypeError,
        "x argument to bincount must have an integer type",
    );
}

#[test]
fn bincount_rejects_matrix() {
    let x = np::array_from_i32(&[1, 2], &[1, 2]).unwrap();
    diagnostic(
        np::bincount(&x, None, 0),
        SourceErrorClass::ValueError,
        "only 1-dimensional input supported.",
    );
}

#[test]
fn choose_rejects_negative_indices() {
    diagnostic(
        np::choose(&ints(&[-1]), &[ints(&[4])]),
        SourceErrorClass::ValueError,
        "invalid entry in choice array",
    );
}

#[test]
fn choose_broadcasts_scalar_selector_to_choice_shape() {
    let x = array(np::choose(
        &np::scalar_i32_val(1),
        &[ints(&[1, 2]), ints(&[3, 4])],
    ));
    assert_eq!(x.shape(), &[2]);
    assert_eq!(x.storage(), &NdArrayStorage::I32(vec![3, 4]));
}

#[test]
fn meshgrid_invalid_indexing() {
    let err = np::meshgrid(&[ints(&[1, 2])], "yx").unwrap_err();
    assert_eq!(err.source_class(), Some(SourceErrorClass::ValueError));
    assert!(
        err.to_string()
            .contains("Valid values for indexing are 'xy' and 'ij'")
    );
}

#[test]
fn meshgrid_disallows_matrix_coordinates() {
    let x = np::array_from_i32(&[1, 2], &[1, 2]).unwrap();
    assert!(np::meshgrid(&[x], "xy").is_err());
}

#[test]
fn compress_requires_flat_mask() {
    let mask = np::array_from_i32(&[1, 0], &[1, 2]).unwrap();
    diagnostic(
        np::compress(&mask, &ints(&[7, 8]), None),
        SourceErrorClass::ValueError,
        "condition must be a 1D array",
    );
}

#[test]
fn compress_checks_extra_true_entries() {
    diagnostic(
        np::compress(&ints(&[0, 1, 1]), &ints(&[7, 8]), None),
        SourceErrorClass::ValueError,
        "condition contains entries that are out of bounds",
    );
}

#[test]
fn packbits_zero_pads_partial_byte() {
    for (order, expected) in [("big", 160), ("little", 5)] {
        assert_eq!(
            array(np::packbits(&ints(&[1, 0, -1]), order)).storage(),
            &NdArrayStorage::U8(vec![expected])
        );
    }
}

#[test]
fn unpackbits_preserves_unsigned_byte_type() {
    assert_eq!(
        array(np::unpackbits(&bytes(&[160]), "big")).storage(),
        &NdArrayStorage::U8(vec![1, 0, 1, 0, 0, 0, 0, 0])
    );
}

#[test]
fn packbits_rejects_float() {
    diagnostic(
        np::packbits(&floats(&[0.]), "big"),
        SourceErrorClass::TypeError,
        "Expected an input array of integer or boolean data type",
    );
}

#[test]
fn unpackbits_requires_uint8() {
    diagnostic(
        np::unpackbits(&ints(&[1]), "little"),
        SourceErrorClass::TypeError,
        "Expected an input array of unsigned byte data type",
    );
}

#[test]
fn packbits_rejects_invalid_bitorder() {
    diagnostic(
        np::packbits(&ints(&[0]), "native"),
        SourceErrorClass::ValueError,
        "'order' must be either 'little' or 'big'",
    );
}

#[test]
fn unpackbits_rejects_invalid_bitorder() {
    diagnostic(
        np::unpackbits(&bytes(&[0]), "native"),
        SourceErrorClass::ValueError,
        "'order' must be either 'little' or 'big'",
    );
}

#[test]
fn integer_extract_preserves_precision() {
    let x = ints(&[16777217, 1, 3]);
    assert_eq!(
        array(np::extract(&ints(&[1, 0, 1]), &x)).storage(),
        &NdArrayStorage::I32(vec![16777217, 3])
    );
}

#[test]
fn integer_resize_cycles_without_float_conversion() {
    assert_eq!(
        array(np::resize(&ints(&[16777217, 2]), &[3])).storage(),
        &NdArrayStorage::I32(vec![16777217, 2, 16777217])
    );
}

#[test]
fn ediff1d_preserves_integer_dtype() {
    assert_eq!(
        array(np::ediff1d(&ints(&[3, 5, 4]))).storage(),
        &NdArrayStorage::I32(vec![2, -1])
    );
}

#[test]
fn delete_preserves_integer_dtype() {
    assert_eq!(
        array(np::delete(&ints(&[1, 2, 3]), &[-1])).storage(),
        &NdArrayStorage::I32(vec![1, 2])
    );
}

#[test]
fn insert_preserves_integer_dtype() {
    assert_eq!(
        array(np::insert(&ints(&[1, 3]), 1, &ints(&[2]))).storage(),
        &NdArrayStorage::I32(vec![1, 2, 3])
    );
}

#[test]
fn nextafter_broadcasts_both_operands() {
    let out = array(np::nextafter(&np::scalar_f32(1.), &floats(&[0., 2.])));
    assert_eq!(out.shape(), &[2]);
    assert_eq!(
        out.storage(),
        &NdArrayStorage::F32(vec![1f32.next_down(), 1f32.next_up()])
    );
}

#[test]
fn nextafter_empty_target_produces_empty_result() {
    assert_eq!(
        array(np::nextafter(&np::scalar_f32(1.), &floats(&[]))).shape(),
        &[0]
    );
}

#[test]
fn all_nan_argmax_uses_negative_sentinel() {
    assert_eq!(
        i128::try_from(np::nanargmax(&floats(&[f32::NAN])).unwrap()).unwrap(),
        -1
    );
}

#[test]
fn all_nan_argmin_uses_negative_sentinel() {
    assert_eq!(
        i128::try_from(np::nanargmin(&floats(&[f32::NAN])).unwrap()).unwrap(),
        -1
    );
}

#[test]
fn conjugate_gradient_scales_relative_tolerance_with_small_rhs() {
    let a = np::array_from_f32(&[2.], &[1, 1]).unwrap();
    let (x, info) = jax::scipy::sparse::linalg::cg(&a, &floats(&[1e-7]), 1e-5, 0., None).unwrap();
    assert!(info.is_none());
    assert_eq!(
        value_as_ndarray_host(&x).unwrap().storage(),
        &NdArrayStorage::F32(vec![5e-8])
    );
}

#[test]
fn conjugate_gradient_uses_larger_of_relative_and_absolute_tolerance() {
    let a = np::array_from_f32(&[1., 0., 0., 2.], &[2, 2]).unwrap();
    let (x, _) = jax::scipy::sparse::linalg::cg(&a, &floats(&[1., 1.]), 0.5, 0.01, None).unwrap();
    // The first step has relative residual 1/3, already below 0.5.
    assert_eq!(
        value_as_ndarray_host(&x).unwrap().storage(),
        &NdArrayStorage::F32(vec![2. / 3.; 2])
    );
}

#[test]
fn truncated_initializer_excludes_endpoints() {
    let key = jax::_src::random::prng::PrngKey([0, 0]);
    let draws = jax::nn::initializers::truncated_normal(key, 128, 1., -0.5, 0.5);
    assert!(draws.iter().all(|&x| x > -0.5 && x < 0.5));
}

#[test]
fn interp_requires_matching_vector_shapes() {
    let knots = np::array_from_f32(&[0., 1.], &[1, 2]).unwrap();
    diagnostic(
        np::interp(&floats(&[0.]), &knots, &knots, None, None),
        SourceErrorClass::ValueError,
        "xp and fp must be one-dimensional arrays of equal size",
    );
}
#[test]
fn interp_infinite_knot_uses_exact_value_and_other_endpoint() {
    let y = array(np::interp(
        &floats(&[0., 0.5, 1.]),
        &floats(&[0., 1.]),
        &floats(&[f32::INFINITY, 3.]),
        None,
        None,
    ));
    assert_eq!(
        y.storage(),
        &NdArrayStorage::F32(vec![f32::INFINITY, f32::INFINITY, 3.])
    );
}
#[test]
fn interp_nan_query_with_single_knot() {
    let y = array(np::interp(
        &floats(&[f32::NAN]),
        &floats(&[0.]),
        &floats(&[2.]),
        None,
        None,
    ));
    let NdArrayStorage::F32(v) = y.storage() else {
        panic!("expected float32")
    };
    assert!(v[0].is_nan());
}
#[test]
fn interp_repeated_final_knot_is_right_continuous() {
    let y = array(np::interp(
        &floats(&[-1., 1., 2.]),
        &floats(&[0., 1., 1.]),
        &floats(&[2., 3., 4.]),
        Some(7.),
        Some(8.),
    ));
    assert_eq!(y.storage(), &NdArrayStorage::F32(vec![7., 4., 8.]));
}
#[test]
fn histogram_inexact_weights_and_inclusive_right_endpoint() {
    let (counts, _) = np::histogram(&ints(&[-1, 0, 1, 2, 3]), 2, Some((0., 2.))).unwrap();
    assert_eq!(
        value_as_ndarray_host(&counts).unwrap().storage(),
        &NdArrayStorage::F32(vec![1., 2.])
    );
}
#[test]
fn histogram_nan_outside_finite_range_is_dropped() {
    let (counts, _) = np::histogram(&floats(&[f32::NAN, 0.5]), 2, Some((0., 1.))).unwrap();
    assert_eq!(
        value_as_ndarray_host(&counts).unwrap().storage(),
        &NdArrayStorage::F32(vec![0., 1.])
    );
}
#[test]
fn histogram_expands_equal_explicit_bounds() {
    let e = array(np::histogram_bin_edges(&ints(&[2]), 2, Some((2., 2.))));
    assert_eq!(e.storage(), &NdArrayStorage::F32(vec![1.5, 2., 2.5]));
}
#[test]
fn histogram_empty_and_constant_default_ranges() {
    for (xs, expected) in [(vec![], vec![0., 0.5, 1.]), (vec![3.], vec![2.5, 3., 3.5])] {
        let e = array(np::histogram_bin_edges(&floats(&xs), 2, None));
        assert_eq!(e.storage(), &NdArrayStorage::F32(expected));
    }
}
#[test]
fn gradient_short_input_error() {
    diagnostic(
        np::gradient(&ints(&[1]), 1.),
        SourceErrorClass::ValueError,
        "Shape of array too small to calculate a numerical gradient, at least 2 elements are required.",
    );
}
#[test]
fn gradient_uses_one_sided_edges() {
    assert_eq!(
        array(np::gradient(&ints(&[0, 1, 4, 9]), 2.)).storage(),
        &NdArrayStorage::F32(vec![0.5, 1., 2., 2.5])
    );
}
#[test]
fn cross_last_axis_broadcast() {
    let a = np::array_from_i32(&[1, 0, 0, 0, 1, 0], &[2, 3]).unwrap();
    let y = array(np::cross(&a, &ints(&[0, 0, 1])));
    assert_eq!(y.shape(), &[2, 3]);
    assert_eq!(y.storage(), &NdArrayStorage::I32(vec![0, -1, 0, 1, 0, 0]));
}
#[test]
fn cross_rejects_wrong_minor_dimension() {
    let a = np::array_from_i32(&[1, 0, 0], &[3, 1]).unwrap();
    diagnostic(
        np::cross(&a, &a),
        SourceErrorClass::ValueError,
        "Dimension must be 3 for cross product",
    );
}
#[test]
fn ravel_indices_broadcast_trailing_scalar() {
    let v = array(np::ravel_multi_index(
        &[ints(&[0, 1]), np::scalar_i32_val(2)],
        &[2, 3],
    ));
    assert_eq!(v.storage(), &NdArrayStorage::I32(vec![2, 5]));
}
#[test]
fn ravel_indices_broadcast_leading_scalar() {
    let v = array(np::ravel_multi_index(
        &[np::scalar_i32_val(1), ints(&[0, 1, 2])],
        &[2, 3],
    ));
    assert_eq!(v.shape(), &[3]);
    assert_eq!(v.storage(), &NdArrayStorage::I32(vec![3, 4, 5]));
}
#[test]
fn ravel_default_mode_checks_both_bounds() {
    for i in [-1, 3] {
        diagnostic(
            np::ravel_multi_index(&[ints(&[i])], &[3]),
            SourceErrorClass::ValueError,
            "invalid entry in coordinates array",
        );
    }
}
#[test]
fn ravel_checks_flat_index_capacity() {
    diagnostic(
        np::ravel_multi_index(&[ints(&[0]), ints(&[0])], &[65536, 65536]),
        SourceErrorClass::ValueError,
        "not large enough to hold flattened index",
    );
}
#[test]
fn trim_zeros_crops_each_axis() {
    let a = np::array_from_i32(&[0, 0, 0, 0, 2, 3, 0, 0, 0], &[3, 3]).unwrap();
    let y = array(np::trim_zeros(&a, "FB"));
    assert_eq!(y.shape(), &[1, 2]);
    assert_eq!(y.storage(), &NdArrayStorage::I32(vec![2, 3]));
}
#[test]
fn trim_all_zero_matrix_preserves_rank() {
    let x = np::array_from_i32(&[0; 6], &[2, 3]).unwrap();
    assert_eq!(array(np::trim_zeros(&x, "fb")).shape(), &[0, 0]);
}
#[test]
fn cov_squeezes_one_variable() {
    let y = array(np::cov(&ints(&[1, 2, 3]), 1.));
    assert!(y.shape().is_empty());
    assert_eq!(y.storage(), &NdArrayStorage::F32(vec![1.]));
}
#[test]
fn cov_rejects_rank_three() {
    let x = np::array_from_i32(&[1], &[1, 1, 1]).unwrap();
    diagnostic(
        np::cov(&x, 1.),
        SourceErrorClass::ValueError,
        "m has more than 2 dimensions",
    );
}
#[test]
fn cov_without_observations_is_nan_even_at_nonzero_ddof() {
    let x = np::array_from_f32(&[], &[2, 0]).unwrap();
    let y = array(np::cov(&x, 1.));
    assert_eq!(y.shape(), &[2, 2]);
    let NdArrayStorage::F32(v) = y.storage() else {
        panic!("expected float32")
    };
    assert!(v.iter().all(|x| x.is_nan()));
}
#[test]
fn corrcoef_single_variable_returns_scalar() {
    let y = array(np::corrcoef(&ints(&[1, 3, 5])));
    assert!(y.shape().is_empty());
    assert_eq!(y.storage(), &NdArrayStorage::F32(vec![1.]));
}

mod shapes_and_values {
    use super::*;
    fn matrix() -> CoreIrValue {
        np::array_from_i32(&[1, 2, 3, 4, 5, 6], &[2, 3]).unwrap()
    }
    #[track_caller]
    fn check(y: Result<CoreIrValue, CoreIrError>, s: &[usize], v: &[i32]) {
        let h = array(y);
        assert_eq!(h.shape(), s);
        assert_eq!(h.storage(), &NdArrayStorage::I32(v.to_vec()));
    }
    #[test]
    fn moveaxis_negative() {
        check(np::moveaxis(&matrix(), -1, 0), &[3, 2], &[1, 4, 2, 5, 3, 6]);
    }
    #[test]
    fn rollaxis_start_after_end() {
        diagnostic(
            np::rollaxis(&matrix(), 0, 3),
            SourceErrorClass::ValueError,
            "start=3 must satisfy -2<=start<=2",
        );
    }
    #[test]
    fn rollaxis_insertion() {
        check(np::rollaxis(&matrix(), 0, 2), &[3, 2], &[1, 4, 2, 5, 3, 6]);
        check(np::rollaxis(&matrix(), 0, -1), &[2, 3], &[1, 2, 3, 4, 5, 6]);
    }
    #[test]
    fn zero_repeat_flat() {
        check(np::repeat(&matrix(), 0, None), &[0], &[]);
    }
    #[test]
    fn zero_repeat_axis() {
        check(np::repeat(&matrix(), 0, Some(-1)), &[2, 0], &[]);
    }
    #[test]
    fn tile_rank_extension() {
        check(
            np::tile(&ints(&[1, 2]), &[2, 2]),
            &[2, 4],
            &[1, 2, 1, 2, 1, 2, 1, 2],
        );
        check(np::tile(&matrix(), &[0]), &[2, 0], &[]);
    }
    #[test]
    fn rot90_signed_turns() {
        let y = [3, 6, 2, 5, 1, 4];
        for k in [-3, 1, 5] {
            check(np::rot90(&matrix(), k, (0, 1)), &[3, 2], &y);
        }
        check(
            np::rot90(&matrix(), 1, (1, 0)),
            &[3, 2],
            &[4, 1, 5, 2, 6, 3],
        );
    }
    #[test]
    fn rot90_repeated_axes() {
        diagnostic(
            np::rot90(&matrix(), 1, (1, -1)),
            SourceErrorClass::ValueError,
            "Axes must be different",
        );
    }
    #[test]
    fn rot90_rank() {
        diagnostic(
            np::rot90(&ints(&[1]), 1, (0, 1)),
            SourceErrorClass::ValueError,
            "rot90 requires its first argument to have ndim at least two, but got first argument of shape (1,), which has ndim 1",
        );
    }
    #[test]
    fn split_remainder() {
        diagnostic(
            np::split(&matrix(), 2, 1).map(|v| v[0].clone()),
            SourceErrorClass::ValueError,
            "array split does not result in an equal division: rest is 1",
        );
    }
    #[test]
    fn array_split_excess_sections() {
        let parts = np::array_split(&ints(&[1, 2]), 4, 0).unwrap();
        assert_eq!(parts.len(), 4);
        for (v, expected) in parts.into_iter().zip([&[1][..], &[2], &[], &[]]) {
            check(Ok(v), &[expected.len()], expected);
        }
    }
    #[test]
    fn vsplit_vector_uses_axis_zero() {
        let parts = np::vsplit(&ints(&[1, 2, 3, 4]), 2).unwrap();
        assert_eq!(parts.len(), 2);
        check(Ok(parts[1].clone()), &[2], &[3, 4]);
    }
    #[test]
    fn split_and_stack_inverse() {
        let a = matrix();
        let h = np::hsplit(&a, 3).unwrap();
        check(np::hstack(&h), &[2, 3], &[1, 2, 3, 4, 5, 6]);
        let v = np::vsplit(&a, 2).unwrap();
        check(np::vstack(&v), &[2, 3], &[1, 2, 3, 4, 5, 6]);
        let d = np::dstack(&[a.clone(), a]).unwrap();
        let chunks = np::dsplit(&d, 2).unwrap();
        assert_eq!(chunks.len(), 2);
        for c in chunks {
            check(Ok(c), &[2, 3, 1], &[1, 2, 3, 4, 5, 6]);
        }
    }
    #[test]
    fn unstack_then_stack() {
        let v = np::unstack(&matrix(), -1).unwrap();
        assert_eq!(v.len(), 3);
        check(np::stack(&v, -1), &[2, 3], &[1, 2, 3, 4, 5, 6]);
    }
    #[test]
    fn stack_scalar_columns() {
        check(
            np::column_stack(&[np::scalar_i32_val(1), np::scalar_i32_val(2)]),
            &[1, 2],
            &[1, 2],
        );
    }
    #[test]
    fn append_flattens_inputs() {
        check(
            np::append(&matrix(), &np::scalar_i32_val(7), None),
            &[7],
            &[1, 2, 3, 4, 5, 6, 7],
        );
    }
    #[test]
    fn triu_batch() {
        let x = np::array_from_i32(&[1, 2, 3, 4, 5, 6, 7, 8], &[2, 2, 2]).unwrap();
        check(np::triu(&x, 0), &[2, 2, 2], &[1, 2, 0, 4, 5, 6, 0, 8]);
    }
    #[test]
    fn tril_batch() {
        let x = np::array_from_i32(&[1, 2, 3, 4, 5, 6, 7, 8], &[2, 2, 2]).unwrap();
        check(np::tril(&x, 0), &[2, 2, 2], &[1, 0, 3, 4, 5, 0, 7, 8]);
    }
    #[test]
    fn diag_indices_rank() {
        diagnostic(
            np::diag_indices_from(&ints(&[0])).map(|v| v[0].clone()),
            SourceErrorClass::ValueError,
            "input array must be at least 2-d",
        );
    }
    #[test]
    fn lower_indices_rank() {
        diagnostic(
            np::tril_indices_from(&ints(&[0]), 0).map(|v| v.0),
            SourceErrorClass::ValueError,
            "Only 2-D inputs are accepted",
        );
    }
    #[test]
    fn upper_indices_rank() {
        diagnostic(
            np::triu_indices_from(&ints(&[0]), 0).map(|v| v.0),
            SourceErrorClass::ValueError,
            "Only 2-D inputs are accepted",
        );
    }
    #[test]
    fn rectangular_triangles_and_offsets() {
        for rows in 0..5 {
            for cols in 0..5 {
                for k in -5..=5 {
                    for upper in [true, false] {
                        let (r, c) = if upper {
                            np::triu_indices(rows, k, Some(cols))
                        } else {
                            np::tril_indices(rows, k, Some(cols))
                        }
                        .unwrap();
                        let mut rr = vec![];
                        let mut cc = vec![];
                        for i in 0..rows {
                            for j in 0..cols {
                                let d = j as isize - i as isize;
                                if if upper { d >= k } else { d <= k } {
                                    rr.push(i as i32);
                                    cc.push(j as i32);
                                }
                            }
                        }
                        check(Ok(r), &[rr.len()], &rr);
                        check(Ok(c), &[cc.len()], &cc);
                    }
                }
            }
        }
    }
    #[test]
    fn clip_missing_both_bounds_is_identity() {
        check(
            np::clip(&matrix(), None, None),
            &[2, 3],
            &[1, 2, 3, 4, 5, 6],
        );
    }
    #[test]
    fn clip_inverted_interval_uses_upper_bound() {
        check(
            np::clip(
                &ints(&[1, 2, 3]),
                Some(&np::scalar_i32_val(5)),
                Some(&np::scalar_i32_val(0)),
            ),
            &[3],
            &[0; 3],
        );
    }
    #[test]
    fn empty_select() {
        diagnostic(
            np::select(&[], &[], &np::scalar_i32_val(0)),
            SourceErrorClass::ValueError,
            "condlist must be non-empty",
        );
    }
    #[test]
    fn select_lengths() {
        diagnostic(
            np::select(&[], &[ints(&[1])], &np::scalar_i32_val(0)),
            SourceErrorClass::ValueError,
            "condlist must have length equal to choicelist (0 vs 1)",
        );
    }
    #[test]
    fn average_aligns_weights_to_axis() {
        let out = array(np::average(
            &matrix(),
            Some(&[0]),
            Some(&ints(&[1, 2])),
            false,
        ));
        assert_eq!(out.storage(), &NdArrayStorage::F32(vec![3., 4., 5.]));
    }
    #[test]
    fn average_requires_axis_when_shapes_differ() {
        diagnostic(
            np::average(&matrix(), None, Some(&ints(&[1, 1, 1])), false),
            SourceErrorClass::ValueError,
            "Axis must be specified when shapes of a and weights differ.",
        );
    }
    #[test]
    fn isclose_infinities() {
        let p = f32::INFINITY;
        let y = array(np::isclose(
            &floats(&[p, -p, 1., p]),
            &floats(&[p, -p, p, -p]),
            1e-5,
            1e-8,
        ));
        assert_eq!(
            y.storage(),
            &NdArrayStorage::Bool(vec![true, true, false, false])
        );
    }
    #[test]
    fn allclose_same_infinite_vector() {
        let x = floats(&[f32::INFINITY, 0.]);
        assert_eq!(
            array(np::allclose(&x, &x, 1e-5, 1e-8)).storage(),
            &NdArrayStorage::Bool(vec![true])
        );
    }
    #[test]
    fn signbit_negative_zero_and_signed_nan() {
        assert_eq!(
            array(np::signbit(&floats(&[-0., 0., -f32::NAN, f32::NAN]))).storage(),
            &NdArrayStorage::Bool(vec![true, false, true, false])
        );
    }
    #[test]
    fn copysign_promotes_and_reads_negative_zero() {
        assert_eq!(
            array(np::copysign(&ints(&[3, -2]), &floats(&[-0., 0.]))).storage(),
            &NdArrayStorage::F32(vec![-3., 2.])
        );
    }
    #[test]
    fn heaviside_nan_propagates() {
        let y = array(np::heaviside(&floats(&[f32::NAN]), &floats(&[0.5])));
        let NdArrayStorage::F32(v) = y.storage() else {
            panic!("expected float32")
        };
        assert!(v[0].is_nan());
    }
    #[test]
    fn sinc_integer_zeros() {
        assert_eq!(
            array(np::sinc(&floats(&[-2., -1., 0., 1., 2.]))).storage(),
            &NdArrayStorage::F32(vec![0., 0., 1., 0., 0.])
        );
    }
    #[test]
    fn integer_round_negative_decimals() {
        diagnostic(
            np::round(&ints(&[12]), -1),
            SourceErrorClass::NotImplementedError,
            "integer np.round not implemented for decimals < 0",
        );
    }
    #[test]
    fn integer_round_positive_decimals_noop() {
        check(np::around(&ints(&[123]), 2), &[1], &[123]);
    }
}

/// Source-derived regression tests for #991, #999, and #1006: dtype promotion,
/// Float64/Int/Complex/Float16/Bfloat16 preservation, exact histogram edges, and
/// validation parity against pinned `jax/jax/_src/numpy/{lax_numpy,ufuncs,array_creation}.py`.
mod dtype_promotion_and_validation_parity {
    use jax::_src::core::{CoreIrError, CoreIrValue, ShapedArray, SourceErrorClass};
    use jax::_src::dtypes::DType;
    use jax::_src::lax::lax;
    use jax::numpy as jnp;
    use jax::numpy::lax_numpy as np;
    use jax::{Array, JaxCallable};
    use num_bigint::BigInt;
    use std::sync::Arc;

    fn f32s(v: &[f32]) -> CoreIrValue {
        np::asarray(v).unwrap()
    }
    fn f64s(v: &[f64]) -> CoreIrValue {
        np::asarray(v).unwrap()
    }
    fn i32s(v: &[i32]) -> CoreIrValue {
        np::asarray(v).unwrap()
    }
    fn i64s(v: &[i64]) -> CoreIrValue {
        np::asarray(v).unwrap()
    }
    fn bools(v: &[bool]) -> CoreIrValue {
        np::asarray(v).unwrap()
    }
    fn c64s(v: &[(f32, f32)]) -> CoreIrValue {
        let re: Vec<f32> = v.iter().map(|&(r, _)| r).collect();
        let im: Vec<f32> = v.iter().map(|&(_, i)| i).collect();
        lax::complex(&np::asarray(re).unwrap(), &np::asarray(im).unwrap()).unwrap()
    }
    fn c128s(v: &[(f64, f64)]) -> CoreIrValue {
        let re: Vec<f64> = v.iter().map(|&(r, _)| r).collect();
        let im: Vec<f64> = v.iter().map(|&(_, i)| i).collect();
        lax::complex(&np::asarray(re).unwrap(), &np::asarray(im).unwrap()).unwrap()
    }

    #[track_caller]
    fn unwrap_pjrt_array(dev: CoreIrValue) -> Array {
        let native = (&*dev as &dyn std::any::Any)
            .downcast_ref::<jax::_src::array::Array>()
            .expect("jit returns device-backed Array");
        assert!(native.is_on_device(), "expected PJRT device buffer");
        let buf = native.as_buffer().expect("expected live PJRT buffer");
        Array::from_buffer(buf.clone()).unwrap()
    }

    #[track_caller]
    fn pjrt_array(result: Result<CoreIrValue, CoreIrError>) -> Array {
        let val = result.unwrap();
        let id = jax::jit(
            |args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
                Ok(vec![Arc::clone(&args[0])])
            },
        );
        unwrap_pjrt_array(id.call_values(&[val]).unwrap().pop().unwrap())
    }

    #[track_caller]
    fn c64_parts(arr: &Array) -> (Vec<f32>, Vec<f32>) {
        assert_eq!(arr.dtype(), DType::Complex64);
        (
            jnp::real(arr).as_f32_vec().unwrap(),
            jnp::imag(arr).as_f32_vec().unwrap(),
        )
    }

    #[track_caller]
    fn c128_parts(arr: &Array) -> (Vec<f64>, Vec<f64>) {
        assert_eq!(arr.dtype(), DType::Complex128);
        (
            jnp::real(arr).as_f64_vec().unwrap(),
            jnp::imag(arr).as_f64_vec().unwrap(),
        )
    }

    #[track_caller]
    fn diagnostic(
        result: Result<CoreIrValue, CoreIrError>,
        class: SourceErrorClass,
        message: &str,
    ) {
        let err = result.unwrap_err();
        assert_eq!(err.source_class(), Some(class));
        assert!(err.to_string().contains(message), "{err}");
    }

    #[test]
    fn interp_preserves_f64_promotes_mixed_and_supports_complex_fp() {
        // Float64 precision beyond Float32 (1.0 + 1e-12 would collapse to 1.0 in f32).
        let y = pjrt_array(np::interp(
            &f64s(&[0.5]),
            &f64s(&[0.0, 1.0]),
            &f64s(&[1.0, 1.0 + 2e-12]),
            None,
            None,
        ));
        assert_eq!(y.dtype(), DType::Float64);
        let vals = y.as_f64_vec().unwrap();
        assert!((vals[0] - (1.0 + 1e-12)).abs() < 1e-15, "got {:?}", vals);

        // Mixed x (Float32) + fp (Float64) promotes output to Float64.
        let mixed = pjrt_array(np::interp(
            &f32s(&[0.5]),
            &f32s(&[0.0, 1.0]),
            &f64s(&[1.0, 3.0]),
            None,
            None,
        ));
        assert_eq!(mixed.dtype(), DType::Float64);
        assert_eq!(mixed.as_f64_vec().unwrap(), vec![2.0]);

        // Empty x preserves promoted dtype.
        let empty = pjrt_array(np::interp(
            &f64s(&[]),
            &f64s(&[0.0, 1.0]),
            &f64s(&[1.0, 2.0]),
            None,
            None,
        ));
        assert_eq!(empty.dtype(), DType::Float64);
        assert_eq!(empty.as_f64_vec().unwrap(), Vec::<f64>::new());

        // Complex fp interpolates real & imag separately and zeros imag when x is NaN.
        let cy = pjrt_array(np::interp(
            &f32s(&[0.5, f32::NAN]),
            &f32s(&[0.0, 1.0]),
            &c64s(&[(1.0, 2.0), (3.0, 6.0)]),
            None,
            None,
        ));
        let (re, im) = c64_parts(&cy);
        assert_eq!((re[0], im[0]), (2.0, 4.0));
        assert!(re[1].is_nan() && im[1] == 0.0);

        // Complex x is rejected per `lax_numpy.py:2667`.
        diagnostic(
            np::interp(
                &c64s(&[(0.5, 0.0)]),
                &f32s(&[0.0, 1.0]),
                &f32s(&[0.0, 1.0]),
                None,
                None,
            ),
            SourceErrorClass::ValueError,
            "jnp.interp: complex x values not supported.",
        );
    }

    #[test]
    fn unwrap_preserves_f64_checks_discont_boundary_and_rejects_complex() {
        let period = 2.0 * std::f64::consts::PI;
        let y = pjrt_array(np::unwrap(&f64s(&[0.0, 3.0, -3.0]), None, period));
        assert_eq!(y.dtype(), DType::Float64);
        let vals = y.as_f64_vec().unwrap();
        assert!((vals[2] - (-3.0 + period)).abs() < 1e-14, "got {:?}", vals);

        // `lax_numpy.py:3937`: `abs(dd) < discont` keeps 0; `abs(dd) == discont` unwraps.
        let edge = pjrt_array(np::unwrap(&f64s(&[0.0, 4.0]), Some(4.0), period));
        assert_eq!(edge.dtype(), DType::Float64);
        let evals = edge.as_f64_vec().unwrap();
        assert!((evals[1] - (4.0 - period)).abs() < 1e-14, "got {:?}", evals);

        // Empty input returns promoted dtype (`Float64` stays `Float64`, `Int32` promotes).
        let ef64 = pjrt_array(np::unwrap(&f64s(&[]), None, period));
        assert_eq!(ef64.dtype(), DType::Float64);
        assert_eq!(ef64.as_f64_vec().unwrap(), Vec::<f64>::new());
        let ei32 = pjrt_array(np::unwrap(&i32s(&[]), None, period));
        assert_eq!(ei32.dtype(), DType::Float32);
        assert_eq!(ei32.as_f32_vec().unwrap(), Vec::<f32>::new());

        // Complex input rejected per `lax_numpy.py:3926`.
        diagnostic(
            np::unwrap(&c64s(&[(0.0, 1.0)]), None, period),
            SourceErrorClass::ValueError,
            "jnp.unwrap does not support complex inputs.",
        );
    }

    #[test]
    fn convolve_preserves_f64_promotes_and_validates_inputs() {
        // Float64 precision and asymmetric `same` mode (`len(a) < len(v)`).
        let y = pjrt_array(np::convolve(
            &f64s(&[4.0, 5.0]),
            &f64s(&[1.0, 2.0, 3.0]),
            "same",
        ));
        assert_eq!(y.dtype(), DType::Float64);
        assert_eq!(y.as_f64_vec().unwrap(), vec![4.0, 13.0, 22.0]);

        // Mixed Float32 + Float64 promotes to Float64; Int64 + Int64 promotes to Float64.
        let mf = pjrt_array(np::convolve(&f32s(&[1.0, 2.0]), &f64s(&[3.0, 4.0]), "full"));
        assert_eq!(mf.dtype(), DType::Float64);
        assert_eq!(mf.as_f64_vec().unwrap(), vec![3.0, 10.0, 8.0]);
        let mi = pjrt_array(np::convolve(&i64s(&[1, 2]), &i64s(&[3, 4]), "valid"));
        assert_eq!(mi.dtype(), DType::Float64);
        assert_eq!(mi.as_f64_vec().unwrap(), vec![10.0]);

        // Validation per `lax_numpy.py:555-583`.
        let m2 = np::array_from_f64(&[1.0, 2.0], &[1, 2]).unwrap();
        diagnostic(
            np::convolve(&m2, &f64s(&[1.0]), "full"),
            SourceErrorClass::ValueError,
            "convolve() only support 1-dimensional inputs.",
        );
        diagnostic(
            np::convolve(&f64s(&[]), &f64s(&[1.0]), "full"),
            SourceErrorClass::ValueError,
            "convolve: inputs cannot be empty",
        );
        diagnostic(
            np::convolve(&f64s(&[1.0]), &f64s(&[1.0]), "invalid"),
            SourceErrorClass::ValueError,
            "mode must be one of ['full', 'same', 'valid']",
        );
    }

    #[test]
    fn histogram_preserves_f64_i64_bins_zero_equal_and_nonfinite_ranges() {
        let (counts, edges) =
            np::histogram(&f64s(&[0.0, 0.5, 1.5, 2.0]), 2, Some((0.0, 2.0))).unwrap();
        let c = pjrt_array(Ok(counts));
        let e = pjrt_array(Ok(edges));
        assert_eq!(c.dtype(), DType::Float64);
        assert_eq!(e.dtype(), DType::Float64);
        assert_eq!(c.as_f64_vec().unwrap(), vec![2.0, 2.0]);
        assert_eq!(e.as_f64_vec().unwrap(), vec![0.0, 1.0, 2.0]);

        // Int64 promotes to Float64 per `dtypes.to_inexact_dtype`.
        let (icounts, iedges) =
            np::histogram(&i64s(&[-1, 0, 1, 2, 3]), 2, Some((0.0, 2.0))).unwrap();
        assert_eq!(pjrt_array(Ok(icounts)).as_f64_vec().unwrap(), vec![1.0, 2.0]);
        assert_eq!(
            pjrt_array(Ok(iedges)).as_f64_vec().unwrap(),
            vec![0.0, 1.0, 2.0]
        );

        // Empty Float64 preserves Float64 with default [0, 1] range (`lax_numpy.py:801`).
        let (ec, ee) = np::histogram(&f64s(&[]), 2, None).unwrap();
        assert_eq!(pjrt_array(Ok(ec)).as_f64_vec().unwrap(), vec![0.0, 0.0]);
        assert_eq!(pjrt_array(Ok(ee)).as_f64_vec().unwrap(), vec![0.0, 0.5, 1.0]);

        // #1006: `bins = 0` is valid (`lax_numpy.py:799-809, 914-925`, `array_creation.py:631-633`):
        // `[1.0]` expands equal range `[1.0, 1.0]` -> `[0.5, 1.5]`, `linspace(0.5, 1.5, 1)` -> `[0.5]`,
        // and `zeros(1)[1:]` -> empty counts `[]`.
        let (z_counts, z_edges) = np::histogram(&f64s(&[1.0]), 0, None).unwrap();
        let zc = pjrt_array(Ok(z_counts));
        let ze = pjrt_array(Ok(z_edges));
        assert_eq!(zc.shape(), &[0]);
        assert_eq!(zc.dtype(), DType::Float64);
        assert_eq!(ze.shape(), &[1]);
        assert_eq!(ze.dtype(), DType::Float64);
        assert_eq!(ze.as_f64_vec().unwrap(), vec![0.5]);

        let (ze_counts, ze_edges) = np::histogram(&f64s(&[]), 0, None).unwrap();
        assert_eq!(pjrt_array(Ok(ze_counts)).shape(), &[0]);
        assert_eq!(pjrt_array(Ok(ze_edges)).as_f64_vec().unwrap(), vec![0.0]);

        // Equal range expansion (`ptp(range) == 0`) on constant input and explicit range.
        let (eq_c, eq_e) = np::histogram(&f64s(&[3.0, 3.0]), 2, None).unwrap();
        assert_eq!(pjrt_array(Ok(eq_c)).as_f64_vec().unwrap(), vec![0.0, 2.0]);
        assert_eq!(pjrt_array(Ok(eq_e)).as_f64_vec().unwrap(), vec![2.5, 3.0, 3.5]);

        // Nonfinite extrema follow `arr.min()` / `arr.max()` + `linspace` (no invented finite fallback).
        let (_, inf_edges) = np::histogram(&f64s(&[1.0, f64::INFINITY]), 2, None).unwrap();
        let inf_ev = pjrt_array(Ok(inf_edges)).as_f64_vec().unwrap();
        assert!(inf_ev[0].is_nan(), "got {:?}", inf_ev);
        assert_eq!(inf_ev[1], f64::INFINITY);
        assert_eq!(inf_ev[2], f64::INFINITY);

        let (nan_counts, nan_edges) = np::histogram(&f64s(&[1.0, f64::NAN]), 2, None).unwrap();
        assert_eq!(pjrt_array(Ok(nan_counts)).as_f64_vec().unwrap(), vec![0.0, 0.0]);
        let nan_ev = pjrt_array(Ok(nan_edges)).as_f64_vec().unwrap();
        assert!(nan_ev.iter().all(|v| v.is_nan()), "got {:?}", nan_ev);
    }

    #[test]
    fn gradient_preserves_f64_precision_and_complex_dtype() {
        let g = pjrt_array(np::gradient(&f64s(&[1.0, 1.0 + 1e-10, 1.0 + 3e-10]), 1.0));
        assert_eq!(g.dtype(), DType::Float64);
        let vals = g.as_f64_vec().unwrap();
        assert!((vals[0] - 1e-10).abs() < 1e-15, "got {:?}", vals);
        assert!((vals[1] - 1.5e-10).abs() < 1e-15, "got {:?}", vals);
        assert!((vals[2] - 2e-10).abs() < 1e-15, "got {:?}", vals);

        let cg = pjrt_array(np::gradient(
            &c64s(&[(1.0, 2.0), (3.0, 6.0), (7.0, 14.0)]),
            1.0,
        ));
        let (re, im) = c64_parts(&cg);
        assert_eq!(re, vec![2.0, 3.0, 4.0]);
        assert_eq!(im, vec![4.0, 6.0, 8.0]);
    }

    #[test]
    fn cov_preserves_f64_accepts_scalar_and_uses_complex_conjugate() {
        let y = pjrt_array(np::cov(&f64s(&[1.0, 2.0, 3.0]), 1.0));
        assert!(y.shape().is_empty());
        assert_eq!(y.dtype(), DType::Float64);
        assert_eq!(y.as_f64_vec().unwrap(), vec![1.0]);

        let yi = pjrt_array(np::cov(&i64s(&[1, 2, 3]), 1.0));
        assert_eq!(yi.dtype(), DType::Float64);
        assert_eq!(yi.as_f64_vec().unwrap(), vec![1.0]);

        // Empty observations preserve Float64 NaN.
        let empty = np::array_from_f64(&[], &[2, 0]).unwrap();
        let ye = pjrt_array(np::cov(&empty, 1.0));
        assert_eq!(ye.shape(), &[2, 2]);
        assert_eq!(ye.dtype(), DType::Float64);
        assert!(ye.as_f64_vec().unwrap().iter().all(|v| v.is_nan()));

        // 0-D scalar input is allowed (`atleast_2d` -> (1, 1)), not rejected as > 2D.
        let ys = pjrt_array(np::cov(&np::scalar_f64(5.0), 0.0));
        assert!(ys.shape().is_empty());
        assert_eq!(ys.dtype(), DType::Float64);
        assert_eq!(ys.as_f64_vec().unwrap(), vec![0.0]);

        // Complex covariance uses `X_T.conj()` per `lax_numpy.py:9362`.
        let yc = pjrt_array(np::cov(&c64s(&[(1.0, 1.0), (2.0, 0.0), (3.0, -1.0)]), 1.0));
        assert_eq!(c64_parts(&yc), (vec![2.0], vec![0.0]));

        let yc128 = pjrt_array(np::cov(&c128s(&[(1.0, 1.0), (2.0, 0.0), (3.0, -1.0)]), 1.0));
        assert_eq!(c128_parts(&yc128), (vec![2.0], vec![0.0]));
    }

    #[test]
    fn vander_preserves_numeric_dtypes_and_validates_rank() {
        // Exact `lax_numpy.py:8231-8236` docstring example: Int32 stays Int32.
        let vi = pjrt_array(np::vander(&i32s(&[1, 2, 3, 4]), None, false));
        assert_eq!(vi.shape(), &[4, 4]);
        assert_eq!(vi.dtype(), DType::Int32);
        assert_eq!(
            vi.as_i32_vec().unwrap(),
            vec![1, 1, 1, 1, 8, 4, 2, 1, 27, 9, 3, 1, 64, 16, 4, 1]
        );

        // Int64 stays Int64; Bool promotes to Int32; Float64 stays Float64.
        let vi64 = pjrt_array(np::vander(&i64s(&[2, 3]), Some(3), true));
        assert_eq!(vi64.dtype(), DType::Int64);
        assert_eq!(vi64.as_i64_vec().unwrap(), vec![1, 2, 4, 1, 3, 9]);

        let vb = pjrt_array(np::vander(&bools(&[false, true]), Some(2), true));
        assert_eq!(vb.dtype(), DType::Int32);
        assert_eq!(vb.as_i32_vec().unwrap(), vec![1, 0, 1, 1]);

        let vf = pjrt_array(np::vander(&f64s(&[2.0, 3.0]), Some(3), true));
        assert_eq!(vf.dtype(), DType::Float64);
        assert_eq!(vf.as_f64_vec().unwrap(), vec![1.0, 2.0, 4.0, 1.0, 3.0, 9.0]);

        let empty = pjrt_array(np::vander(&f64s(&[]), Some(3), true));
        assert_eq!(empty.shape(), &[0, 3]);
        assert_eq!(empty.dtype(), DType::Float64);
        assert_eq!(empty.as_f64_vec().unwrap(), Vec::<f64>::new());

        // Non-1D rejected per `lax_numpy.py:8258`.
        let m2 = np::array_from_i32(&[1, 2, 3, 4], &[2, 2]).unwrap();
        diagnostic(
            np::vander(&m2, None, false),
            SourceErrorClass::ValueError,
            "x must be a one-dimensional array",
        );
    }

    #[test]
    fn modf_preserves_f64_handles_inf_signed_zero_and_rejects_complex() {
        let (frac, integ) = np::modf(&f64s(&[
            2.75,
            -1.5,
            1.0 + 1e-12,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ]))
        .unwrap();
        let fh = pjrt_array(Ok(frac));
        let ih = pjrt_array(Ok(integ));
        assert_eq!(fh.dtype(), DType::Float64);
        assert_eq!(ih.dtype(), DType::Float64);
        let fv = fh.as_f64_vec().unwrap();
        let iv = ih.as_f64_vec().unwrap();
        assert_eq!(fv[0], 0.75);
        assert_eq!(fv[1], -0.5);
        assert!((fv[2] - 1e-12).abs() < 1e-15);
        assert!(fv[3] == 0.0 && fv[3].is_sign_positive());
        assert!(fv[4] == 0.0 && fv[4].is_sign_negative());
        assert_eq!(iv, vec![2.0, -1.0, 1.0, f64::INFINITY, f64::NEG_INFINITY]);

        // Int64 promotes to Float64.
        let (ifrac, iinteg) = np::modf(&i64s(&[3, -4])).unwrap();
        assert_eq!(pjrt_array(Ok(ifrac)).as_f64_vec().unwrap(), vec![0.0, 0.0]);
        assert_eq!(pjrt_array(Ok(iinteg)).as_f64_vec().unwrap(), vec![3.0, -4.0]);

        // `ufuncs.py:3691` evaluates `lax.ge(x, lax._zero(x))` before `floor(x)`.
        diagnostic(
            np::modf(&c64s(&[(1.0, 2.0)])).map(|(frac, _)| frac),
            SourceErrorClass::TypeError,
            "ge does not accept dtype complex64 at position 0. Accepted dtypes at position 0 are subtypes of integer, floating, bool.",
        );
        diagnostic(
            np::modf(&c128s(&[(1.0, 2.0)])).map(|(frac, _)| frac),
            SourceErrorClass::TypeError,
            "ge does not accept dtype complex128 at position 0. Accepted dtypes at position 0 are subtypes of integer, floating, bool.",
        );
    }

    #[test]
    fn frexp_preserves_f64_handles_specials_and_rejects_complex() {
        let (m, e) = np::frexp(&f64s(&[
            8.0,
            -3.0,
            0.0,
            -0.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            f64::from_bits(1),
        ]))
        .unwrap();
        let mh = pjrt_array(Ok(m));
        let eh = pjrt_array(Ok(e));
        assert_eq!(mh.dtype(), DType::Float64);
        assert_eq!(eh.dtype(), DType::Int32);
        let mv = mh.as_f64_vec().unwrap();
        assert_eq!(eh.as_i32_vec().unwrap(), vec![4, 2, 0, 0, 0, 0, 0, 0]);
        assert_eq!(mv[0], 0.5);
        assert_eq!(mv[1], -0.75);
        assert!(mv[2] == 0.0 && mv[2].is_sign_positive());
        assert!(mv[3] == 0.0 && mv[3].is_sign_negative());
        assert_eq!(mv[4], f64::INFINITY);
        assert_eq!(mv[5], f64::NEG_INFINITY);
        assert!(mv[6].is_nan());
        // Subnormal flushed to +0.0 per `ufuncs.py:3206-3252`.
        assert!(mv[7] == 0.0 && mv[7].is_sign_positive());

        let (im, ie) = np::frexp(&i64s(&[8])).unwrap();
        assert_eq!(pjrt_array(Ok(im)).as_f64_vec().unwrap(), vec![0.5]);
        assert_eq!(pjrt_array(Ok(ie)).as_i32_vec().unwrap(), vec![4]);

        let err = np::frexp(&c64s(&[(1.0, 2.0)])).unwrap_err();
        assert_eq!(err.source_class(), Some(SourceErrorClass::TypeError));
        assert!(err.to_string().contains("frexp does not support complex-valued inputs"));
    }

    #[test]
    fn nextafter_preserves_f64_promotes_mixed_and_rejects_complex() {
        let y = pjrt_array(np::nextafter(&f64s(&[1.0, 1.0]), &f64s(&[0.0, 2.0])));
        assert_eq!(y.dtype(), DType::Float64);
        assert_eq!(
            y.as_f64_vec().unwrap(),
            vec![1.0_f64.next_down(), 1.0_f64.next_up()]
        );

        // Mixed Float32 + Float64 promotes to Float64; Int64 + Int64 promotes to Float64.
        assert_eq!(
            pjrt_array(np::nextafter(&f32s(&[1.0]), &f64s(&[0.0])))
                .as_f64_vec()
                .unwrap(),
            vec![1.0_f64.next_down()]
        );
        assert_eq!(
            pjrt_array(np::nextafter(&i64s(&[1]), &i64s(&[2])))
                .as_f64_vec()
                .unwrap(),
            vec![1.0_f64.next_up()]
        );

        diagnostic(
            np::nextafter(&c64s(&[(1.0, 0.0)]), &c64s(&[(2.0, 0.0)])),
            SourceErrorClass::TypeError,
            "nextafter does not accept dtype complex64 at position 0. Accepted dtypes at position 0 are subtypes of floating.",
        );
        diagnostic(
            np::nextafter(&f32s(&[1.0]), &c64s(&[(2.0, 0.0)])),
            SourceErrorClass::TypeError,
            "nextafter does not accept dtype complex64 at position 0. Accepted dtypes at position 0 are subtypes of floating.",
        );
        diagnostic(
            np::nextafter(&c128s(&[(1.0, 0.0)]), &c128s(&[(2.0, 0.0)])),
            SourceErrorClass::TypeError,
            "nextafter does not accept dtype complex128 at position 0. Accepted dtypes at position 0 are subtypes of floating.",
        );
        // `promote_args_inexact` checks broadcast compatibility before calling `lax.nextafter`.
        diagnostic(
            np::nextafter(
                &c64s(&[(1.0, 0.0), (2.0, 0.0)]),
                &c64s(&[(1.0, 0.0), (2.0, 0.0), (3.0, 0.0)]),
            ),
            SourceErrorClass::ValueError,
            "Incompatible shapes for broadcasting",
        );
    }

    #[test]
    fn spacing_preserves_f64_sign_on_negative_and_rejects_complex() {
        let y = pjrt_array(np::spacing(&f64s(&[
            1.0,
            -1.0,
            0.0,
            -0.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ])));
        assert_eq!(y.dtype(), DType::Float64);
        let vals = y.as_f64_vec().unwrap();
        assert_eq!(vals[0], f64::EPSILON);
        assert_eq!(vals[1], -f64::EPSILON);
        assert_eq!(vals[2], f64::from_bits(1));
        assert_eq!(vals[3], -f64::from_bits(1));
        assert!(vals[4].is_nan());
        assert!(vals[5].is_nan());

        let f32_out = pjrt_array(np::spacing(&f32s(&[-1.0])));
        assert_eq!(f32_out.dtype(), DType::Float32);
        assert_eq!(f32_out.as_f32_vec().unwrap(), vec![-f32::EPSILON]);

        let i64_out = pjrt_array(np::spacing(&i64s(&[1])));
        assert_eq!(i64_out.dtype(), DType::Float64);
        assert_eq!(i64_out.as_f64_vec().unwrap(), vec![f64::EPSILON]);

        diagnostic(
            np::spacing(&c64s(&[(1.0, 2.0)])),
            SourceErrorClass::ValueError,
            "jnp.spacing is not defined for complex inputs.",
        );
    }

    #[test]
    fn spacing_f16_vs_bf16_traced_lowering_matches_source_branches() {
        let spacing_jit = jax::jit(
            |args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
                Ok(vec![np::spacing(&args[0])?])
            },
        );

        // `ufuncs.py:1929-1930`: float16 lowers directly to `lax.nextafter(arr, +inf) - arr`
        // without signbit/select branching.
        let f16_mlir = spacing_jit
            .lower(&[ShapedArray::new(
                vec![BigInt::from(4)],
                DType::Float16,
                false,
            )])
            .unwrap();
        assert!(f16_mlir.contains("tensor<4xf16>"), "{f16_mlir}");
        assert!(f16_mlir.contains("\"chlo.next_after\""), "{f16_mlir}");
        assert!(f16_mlir.contains("stablehlo.subtract"), "{f16_mlir}");
        assert!(f16_mlir.contains("0x7F800000"), "{f16_mlir}");
        assert!(!f16_mlir.contains("0xFF800000"), "{f16_mlir}");
        assert!(!f16_mlir.contains("stablehlo.bitcast_convert"), "{f16_mlir}");
        assert!(!f16_mlir.contains("stablehlo.select"), "{f16_mlir}");

        // `ufuncs.py:1931-1933`: bfloat16 takes the signed branch using signbit -> +/-inf
        // and signed smallest_subnormal fallback.
        let bf16_mlir = spacing_jit
            .lower(&[ShapedArray::new(
                vec![BigInt::from(4)],
                DType::Bfloat16,
                false,
            )])
            .unwrap();
        assert!(bf16_mlir.contains("tensor<4xbf16>"), "{bf16_mlir}");
        assert!(bf16_mlir.contains("stablehlo.bitcast_convert"), "{bf16_mlir}");
        assert!(bf16_mlir.contains("tensor<4xi16>"), "{bf16_mlir}");
        assert!(bf16_mlir.contains("0x7F800000"), "{bf16_mlir}");
        assert!(bf16_mlir.contains("0xFF800000"), "{bf16_mlir}");
        assert!(bf16_mlir.contains("\"chlo.next_after\""), "{bf16_mlir}");
        assert!(bf16_mlir.contains("stablehlo.select"), "{bf16_mlir}");
    }

    #[test]
    fn spacing_f16_negative_toward_pos_inf_vs_bf16_signed_on_pjrt() {
        // Every Float16 and Bfloat16 value converts losslessly to Float32.
        let f16_spacing = jax::jit(
            |args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
                let x16 = np::astype(&args[0], DType::Float16)?;
                let out16 = np::spacing(&x16)?;
                Ok(vec![np::astype(&out16, DType::Float32)?])
            },
        );
        let f16_res = unwrap_pjrt_array(
            f16_spacing
                .call_values(&[f32s(&[1.0, -1.0, -1.5, 0.0, -0.0, f32::INFINITY])])
                .unwrap()
                .pop()
                .unwrap(),
        );
        let f16_out = f16_res.as_f32_vec().unwrap();
        // `ufuncs.py:1929-1930`: float16 steps toward +inf even for negative inputs.
        assert_eq!(f16_out[0], 2.0_f32.powi(-10));
        assert_eq!(f16_out[1], 2.0_f32.powi(-11));
        assert_eq!(f16_out[2], 2.0_f32.powi(-10));
        assert_eq!(f16_out[3], 2.0_f32.powi(-24));
        assert_eq!(f16_out[4], 2.0_f32.powi(-24));
        assert!(f16_out[5].is_nan());

        let bf16_spacing = jax::jit(
            |args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
                let xbf = np::astype(&args[0], DType::Bfloat16)?;
                let outbf = np::spacing(&xbf)?;
                Ok(vec![np::astype(&outbf, DType::Float32)?])
            },
        );
        let bf16_res = unwrap_pjrt_array(
            bf16_spacing
                .call_values(&[f32s(&[
                    1.0,
                    -1.0,
                    -1.5,
                    0.0,
                    -0.0,
                    f32::INFINITY,
                    f32::NEG_INFINITY,
                ])])
                .unwrap()
                .pop()
                .unwrap(),
        );
        let bf16_out = bf16_res.as_f32_vec().unwrap();
        // `ufuncs.py:1931-1933`: bfloat16 steps away from zero (negative spacing for negative x).
        // `dtypes.finfo(bfloat16).smallest_subnormal` is `0x0001` = 2^-133 = `f32::from_bits(1 << 16)`.
        let bf16_smallest_subnormal = f32::from_bits(1 << 16);
        assert_eq!(bf16_out[0], 2.0_f32.powi(-7));
        assert_eq!(bf16_out[1], -2.0_f32.powi(-7));
        assert_eq!(bf16_out[2], -2.0_f32.powi(-7));
        assert_eq!(bf16_out[3], bf16_smallest_subnormal);
        assert_eq!(bf16_out[4], -bf16_smallest_subnormal);
        assert!(bf16_out[5].is_nan());
        assert!(bf16_out[6].is_nan());
    }
}
