//! JAX 0.12.1 indexing, packing and array manipulation edge cases.
use jax::Array;
use jax::_src::array::PjrtElement;
use jax::_src::core::{CoreIrError, CoreIrValue, SourceErrorClass};
use jax::numpy::lax_numpy as np;
use ndarray::{ArrayD, IxDyn};

fn put<T: PjrtElement>(v: &[T], shape: &[usize]) -> CoreIrValue {
    let host = ArrayD::from_shape_vec(IxDyn(shape), v.to_vec()).unwrap();
    np::asarray(jax::device_put_default(host.view()).unwrap()).unwrap()
}
fn ints(v: &[i32]) -> CoreIrValue {
    np::asarray(v).unwrap()
}
fn bytes(v: &[u8]) -> CoreIrValue {
    put(v, &[v.len()])
}
fn floats(v: &[f32]) -> CoreIrValue {
    np::asarray(v).unwrap()
}

#[track_caller]
fn to_host<T: PjrtElement>(result: Result<CoreIrValue, CoreIrError>) -> ArrayD<T> {
    Array::from_core(result.unwrap()).unwrap().to_host::<T>().unwrap()
}

#[track_caller]
fn values<T: PjrtElement>(result: Result<CoreIrValue, CoreIrError>) -> Vec<T> {
    to_host::<T>(result).iter().copied().collect()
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
        assert_eq!(values::<i32>(np::digitize(&x, &bins, right)), expected);
    }
}

#[test]
fn digitize_requires_vector_bins() {
    let bins = put(&[1_i32, 2], &[1, 2]);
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
        Array::from_core(coords[0].clone()).unwrap().as_i32_vec().unwrap(),
        vec![0, 0, 1, 0, 1, 1, 1]
    );
    assert_eq!(
        Array::from_core(coords[1].clone()).unwrap().as_i32_vec().unwrap(),
        vec![0, 0, 2, 0, 2, 2, 2]
    );
}

#[test]
fn take_default_fills_missing_float_values() {
    let v = values::<f32>(np::take(&floats(&[1., 2.]), &[-3, -1, 0, 2], None));
    assert!(v[0].is_nan() && v[3].is_nan());
    assert_eq!(&v[1..3], &[2., 1.]);
}

#[test]
fn take_default_fills_missing_signed_integers() {
    assert_eq!(
        values::<i32>(np::take(&ints(&[1, 2]), &[-3, -1, 0, 2], None)),
        vec![i32::MIN, 2, 1, i32::MIN]
    );
}

#[test]
fn bincount_clips_negatives_to_zero() {
    assert_eq!(
        values::<i32>(np::bincount(&ints(&[-2, 0, 2]), None, 4)),
        vec![2, 0, 1, 0]
    );
}

#[test]
fn weighted_bincount_clips_negatives_to_zero() {
    assert_eq!(
        values::<f32>(np::bincount(
            &ints(&[-2, 0, 2]),
            Some(&floats(&[1., 3., 5.])),
            0
        )),
        vec![4., 0., 5.]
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
    let x = put(&[1_i32, 2], &[1, 2]);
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
    let x = to_host::<i32>(np::choose(
        &np::scalar_i32_val(1).unwrap(),
        &[ints(&[1, 2]), ints(&[3, 4])],
    ));
    assert_eq!(x.shape(), &[2]);
    assert_eq!(x.iter().copied().collect::<Vec<_>>(), vec![3, 4]);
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
    let x = put(&[1_i32, 2], &[1, 2]);
    assert!(np::meshgrid(&[x], "xy").is_err());
}

#[test]
fn compress_requires_flat_mask() {
    let mask = put(&[1_i32, 0], &[1, 2]);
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
    for (order, expected) in [("big", 160_u8), ("little", 5)] {
        assert_eq!(
            values::<u8>(np::packbits(&ints(&[1, 0, -1]), order)),
            vec![expected]
        );
    }
}

#[test]
fn unpackbits_preserves_unsigned_byte_type() {
    assert_eq!(
        values::<u8>(np::unpackbits(&bytes(&[160]), "big")),
        vec![1, 0, 1, 0, 0, 0, 0, 0]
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
        values::<i32>(np::extract(&ints(&[1, 0, 1]), &x)),
        vec![16777217, 3]
    );
}

#[test]
fn integer_resize_cycles_without_float_conversion() {
    assert_eq!(
        values::<i32>(np::resize(&ints(&[16777217, 2]), &[3])),
        vec![16777217, 2, 16777217]
    );
}

#[test]
fn ediff1d_preserves_integer_dtype() {
    assert_eq!(values::<i32>(np::ediff1d(&ints(&[3, 5, 4]))), vec![2, -1]);
}

#[test]
fn delete_preserves_integer_dtype() {
    assert_eq!(
        values::<i32>(np::delete(&ints(&[1, 2, 3]), &[-1])),
        vec![1, 2]
    );
}

#[test]
fn insert_preserves_integer_dtype() {
    assert_eq!(
        values::<i32>(np::insert(&ints(&[1, 3]), 1, &ints(&[2]))),
        vec![1, 2, 3]
    );
}

#[test]
fn nextafter_broadcasts_both_operands() {
    let out = to_host::<f32>(np::nextafter(&np::scalar_f32(1.).unwrap(), &floats(&[0., 2.])));
    assert_eq!(out.shape(), &[2]);
    assert_eq!(
        out.iter().copied().collect::<Vec<_>>(),
        vec![1f32.next_down(), 1f32.next_up()]
    );
}

#[test]
fn nextafter_empty_target_produces_empty_result() {
    assert_eq!(
        Array::from_core(np::nextafter(&np::scalar_f32(1.).unwrap(), &floats(&[])).unwrap())
            .unwrap()
            .shape(),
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
    let a = put(&[2.0_f32], &[1, 1]);
    let (x, info) = jax::scipy::sparse::linalg::cg(&a, &floats(&[1e-7]), 1e-5, 0., None).unwrap();
    assert!(info.is_none());
    assert_eq!(Array::from_core(x).unwrap().as_f32_vec().unwrap(), vec![5e-8]);
}

#[test]
fn conjugate_gradient_uses_larger_of_relative_and_absolute_tolerance() {
    let a = put(&[1.0_f32, 0., 0., 2.], &[2, 2]);
    let (x, _) = jax::scipy::sparse::linalg::cg(&a, &floats(&[1., 1.]), 0.5, 0.01, None).unwrap();
    // The first step has relative residual 1/3, already below 0.5.
    assert_eq!(
        Array::from_core(x).unwrap().as_f32_vec().unwrap(),
        vec![2. / 3.; 2]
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
    let knots = put(&[0.0_f32, 1.], &[1, 2]);
    diagnostic(
        np::interp(&floats(&[0.]), &knots, &knots, None, None),
        SourceErrorClass::ValueError,
        "xp and fp must be one-dimensional arrays of equal size",
    );
}
#[test]
fn interp_infinite_knot_uses_exact_value_and_other_endpoint() {
    let y = values::<f32>(np::interp(
        &floats(&[0., 0.5, 1.]),
        &floats(&[0., 1.]),
        &floats(&[f32::INFINITY, 3.]),
        None,
        None,
    ));
    assert_eq!(y, vec![f32::INFINITY, f32::INFINITY, 3.]);
}
#[test]
fn interp_nan_query_with_single_knot() {
    let v = values::<f32>(np::interp(
        &floats(&[f32::NAN]),
        &floats(&[0.]),
        &floats(&[2.]),
        None,
        None,
    ));
    assert!(v[0].is_nan());
}
#[test]
fn interp_repeated_final_knot_is_right_continuous() {
    let y = values::<f32>(np::interp(
        &floats(&[-1., 1., 2.]),
        &floats(&[0., 1., 1.]),
        &floats(&[2., 3., 4.]),
        Some(7.),
        Some(8.),
    ));
    assert_eq!(y, vec![7., 4., 8.]);
}
#[test]
fn histogram_inexact_weights_and_inclusive_right_endpoint() {
    let (counts, _) = np::histogram(&ints(&[-1, 0, 1, 2, 3]), 2, Some((0., 2.))).unwrap();
    assert_eq!(
        Array::from_core(counts).unwrap().as_f32_vec().unwrap(),
        vec![1., 2.]
    );
}
#[test]
fn histogram_nan_outside_finite_range_is_dropped() {
    let (counts, _) = np::histogram(&floats(&[f32::NAN, 0.5]), 2, Some((0., 1.))).unwrap();
    assert_eq!(
        Array::from_core(counts).unwrap().as_f32_vec().unwrap(),
        vec![0., 1.]
    );
}
#[test]
fn histogram_expands_equal_explicit_bounds() {
    let e = values::<f32>(np::histogram_bin_edges(&ints(&[2]), 2, Some((2., 2.))));
    assert_eq!(e, vec![1.5, 2., 2.5]);
}
#[test]
fn histogram_empty_and_constant_default_ranges() {
    for (xs, expected) in [(vec![], vec![0., 0.5, 1.]), (vec![3.], vec![2.5, 3., 3.5])] {
        let e = values::<f32>(np::histogram_bin_edges(&floats(&xs), 2, None));
        assert_eq!(e, expected);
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
        values::<f32>(np::gradient(&ints(&[0, 1, 4, 9]), 2.)),
        vec![0.5, 1., 2., 2.5]
    );
}
#[test]
fn cross_last_axis_broadcast() {
    let a = put(&[1_i32, 0, 0, 0, 1, 0], &[2, 3]);
    let y = to_host::<i32>(np::cross(&a, &ints(&[0, 0, 1])));
    assert_eq!(y.shape(), &[2, 3]);
    assert_eq!(
        y.iter().copied().collect::<Vec<_>>(),
        vec![0, -1, 0, 1, 0, 0]
    );
}
#[test]
fn cross_rejects_wrong_minor_dimension() {
    let a = put(&[1_i32, 0, 0], &[3, 1]);
    diagnostic(
        np::cross(&a, &a),
        SourceErrorClass::ValueError,
        "Dimension must be 3 for cross product",
    );
}
#[test]
fn ravel_indices_broadcast_trailing_scalar() {
    let v = values::<i32>(np::ravel_multi_index(
        &[ints(&[0, 1]), np::scalar_i32_val(2).unwrap()],
        &[2, 3],
    ));
    assert_eq!(v, vec![2, 5]);
}
#[test]
fn ravel_indices_broadcast_leading_scalar() {
    let v = to_host::<i32>(np::ravel_multi_index(
        &[np::scalar_i32_val(1).unwrap(), ints(&[0, 1, 2])],
        &[2, 3],
    ));
    assert_eq!(v.shape(), &[3]);
    assert_eq!(v.iter().copied().collect::<Vec<_>>(), vec![3, 4, 5]);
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
    let a = put(&[0_i32, 0, 0, 0, 2, 3, 0, 0, 0], &[3, 3]);
    let y = to_host::<i32>(np::trim_zeros(&a, "FB"));
    assert_eq!(y.shape(), &[1, 2]);
    assert_eq!(y.iter().copied().collect::<Vec<_>>(), vec![2, 3]);
}
#[test]
fn trim_all_zero_matrix_preserves_rank() {
    let x = put(&[0_i32; 6], &[2, 3]);
    assert_eq!(
        Array::from_core(np::trim_zeros(&x, "fb").unwrap()).unwrap().shape(),
        &[0, 0]
    );
}
#[test]
fn cov_squeezes_one_variable() {
    let y = to_host::<f32>(np::cov(&ints(&[1, 2, 3]), 1.));
    assert!(y.shape().is_empty());
    assert_eq!(y.iter().copied().collect::<Vec<_>>(), vec![1.]);
}
#[test]
fn cov_rejects_rank_three() {
    let x = put(&[1_i32], &[1, 1, 1]);
    diagnostic(
        np::cov(&x, 1.),
        SourceErrorClass::ValueError,
        "m has more than 2 dimensions",
    );
}
#[test]
fn cov_without_observations_is_nan_even_at_nonzero_ddof() {
    let x = put::<f32>(&[], &[2, 0]);
    let y = to_host::<f32>(np::cov(&x, 1.));
    assert_eq!(y.shape(), &[2, 2]);
    assert!(y.iter().all(|x| x.is_nan()));
}
#[test]
fn corrcoef_single_variable_returns_scalar() {
    let y = to_host::<f32>(np::corrcoef(&ints(&[1, 3, 5])));
    assert!(y.shape().is_empty());
    assert_eq!(y.iter().copied().collect::<Vec<_>>(), vec![1.]);
}

mod shapes_and_values {
    use super::*;
    fn matrix() -> CoreIrValue {
        put(&[1_i32, 2, 3, 4, 5, 6], &[2, 3])
    }
    #[track_caller]
    fn check(y: Result<CoreIrValue, CoreIrError>, s: &[usize], v: &[i32]) {
        let h = to_host::<i32>(y);
        assert_eq!(h.shape(), s);
        assert_eq!(h.iter().copied().collect::<Vec<_>>(), v);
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
            np::column_stack(&[np::scalar_i32_val(1).unwrap(), np::scalar_i32_val(2).unwrap()]),
            &[1, 2],
            &[1, 2],
        );
    }
    #[test]
    fn append_flattens_inputs() {
        check(
            np::append(&matrix(), &np::scalar_i32_val(7).unwrap(), None),
            &[7],
            &[1, 2, 3, 4, 5, 6, 7],
        );
    }
    #[test]
    fn triu_batch() {
        let x = put(&[1_i32, 2, 3, 4, 5, 6, 7, 8], &[2, 2, 2]);
        check(np::triu(&x, 0), &[2, 2, 2], &[1, 2, 0, 4, 5, 6, 0, 8]);
    }
    #[test]
    fn tril_batch() {
        let x = put(&[1_i32, 2, 3, 4, 5, 6, 7, 8], &[2, 2, 2]);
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
                Some(&np::scalar_i32_val(5).unwrap()),
                Some(&np::scalar_i32_val(0).unwrap()),
            ),
            &[3],
            &[0; 3],
        );
    }
    #[test]
    fn empty_select() {
        diagnostic(
            np::select(&[], &[], &np::scalar_i32_val(0).unwrap()),
            SourceErrorClass::ValueError,
            "condlist must be non-empty",
        );
    }
    #[test]
    fn select_lengths() {
        diagnostic(
            np::select(&[], &[ints(&[1])], &np::scalar_i32_val(0).unwrap()),
            SourceErrorClass::ValueError,
            "condlist must have length equal to choicelist (0 vs 1)",
        );
    }
    #[test]
    fn average_aligns_weights_to_axis() {
        let out = values::<f32>(np::average(
            &matrix(),
            Some(&[0]),
            Some(&ints(&[1, 2])),
            false,
        ));
        assert_eq!(out, vec![3., 4., 5.]);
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
        let y = values::<bool>(np::isclose(
            &floats(&[p, -p, 1., p]),
            &floats(&[p, -p, p, -p]),
            1e-5,
            1e-8,
        ));
        assert_eq!(y, vec![true, true, false, false]);
    }
    #[test]
    fn allclose_same_infinite_vector() {
        let x = floats(&[f32::INFINITY, 0.]);
        assert_eq!(values::<bool>(np::allclose(&x, &x, 1e-5, 1e-8)), vec![true]);
    }
    #[test]
    fn signbit_negative_zero_and_signed_nan() {
        assert_eq!(
            values::<bool>(np::signbit(&floats(&[-0., 0., -f32::NAN, f32::NAN]))),
            vec![true, false, true, false]
        );
    }
    #[test]
    fn copysign_promotes_and_reads_negative_zero() {
        assert_eq!(
            values::<f32>(np::copysign(&ints(&[3, -2]), &floats(&[-0., 0.]))),
            vec![-3., 2.]
        );
    }
    #[test]
    fn heaviside_nan_propagates() {
        let v = values::<f32>(np::heaviside(&floats(&[f32::NAN]), &floats(&[0.5])));
        assert!(v[0].is_nan());
    }
    #[test]
    fn sinc_integer_zeros() {
        assert_eq!(
            values::<f32>(np::sinc(&floats(&[-2., -1., 0., 1., 2.]))),
            vec![0., 0., 1., 0., 0.]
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
