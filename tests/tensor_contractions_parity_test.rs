//! JAX 0.12.1 dot products and Einstein summation.
use jax::_src::{
    core::{CoreIrError, CoreIrValue, SourceErrorClass},
    ndarray_host::{NdArrayValue, NdArrayStorage as S},
    numpy::{einsum::einsum, lax_numpy::array_from_f32, linalg, tensor_contractions as t},
};
use jax::Array;
use num_complex::Complex32;
use std::sync::Arc;
fn a(shape: &[usize], xs: &[f32]) -> CoreIrValue {
    array_from_f32(xs, shape).unwrap()
}
fn matrix() -> CoreIrValue {
    a(&[2, 2], &[1., 2., 3., 4.])
}
fn vector() -> CoreIrValue {
    a(&[2], &[1., 2.])
}
fn scalar() -> CoreIrValue {
    a(&[], &[2.])
}
type Output = Result<CoreIrValue, CoreIrError>;
#[track_caller]
fn check(y: Output, shape: &[usize], xs: &[f32]) {
    let h = Array::from_core(y.unwrap()).unwrap().to_host().unwrap();
    assert_eq!(h.shape(), shape);
    assert_eq!(h.storage(), &S::F32(xs.to_vec()));
}
#[track_caller]
fn error(y: Output, msg: &str) {
    let CoreIrError::Source(e) = y.unwrap_err() else {
        panic!("expected a source error")
    };
    assert_eq!(e.class, SourceErrorClass::ValueError);
    assert_eq!(e.message, msg);
}
#[test]
fn dot_scalars_multiply() {
    check(t::dot(&scalar(), &matrix()), &[2, 2], &[2., 4., 6., 8.]);
    check(t::dot(&vector(), &scalar()), &[2], &[2., 4.]);
}
#[test]
fn dot_stacks_batch_dimensions() {
    let x = a(&[2, 1, 2], &[1., 2., 3., 4.]);
    let y = a(&[2, 2, 1], &[1., 0., 0., 1.]);
    check(t::dot(&x, &y), &[2, 1, 2, 1], &[1., 2., 3., 4.]);
}
#[test]
fn matmul_matches_batch_dimensions() {
    let x = a(&[2, 1, 2], &[1., 2., 3., 4.]);
    let y = a(&[2, 2, 1], &[1., 0., 0., 1.]);
    check(t::matmul(&x, &y), &[2, 1, 1], &[1., 4.]);
}
#[test]
fn matmul_broadcasts_singleton_batch() {
    let y = a(&[2, 2, 1], &[1., 0., 0., 1.]);
    check(t::matmul(&matrix(), &y), &[2, 2, 1], &[1., 3., 2., 4.]);
}
#[test]
fn matmul_vector_pair() {
    check(t::matmul(&vector(), &vector()), &[], &[5.]);
}
#[test]
fn matmul_vector_matrix() {
    check(t::matmul(&vector(), &matrix()), &[2], &[7., 10.]);
}
#[test]
fn matmul_matrix_vector() {
    check(t::matmul(&matrix(), &vector()), &[2], &[5., 11.]);
}
#[test]
fn matmul_empty_contracted_axis() {
    check(
        t::matmul(&a(&[2, 0], &[]), &a(&[0, 3], &[])),
        &[2, 3],
        &[0.; 6],
    );
}
#[test]
fn matmul_scalar_left() {
    error(
        t::matmul(&scalar(), &vector()),
        "matmul input operand 0 must have ndim at least 1, but it has ndim 0",
    );
}
#[test]
fn matmul_scalar_right() {
    error(
        t::matmul(&vector(), &scalar()),
        "matmul input operand 1 must have ndim at least 1, but it has ndim 0",
    );
}
#[test]
fn outer_flattens_both_operands() {
    check(t::outer(&matrix(), &scalar()), &[4, 1], &[2., 4., 6., 8.]);
}
#[test]
fn inner_contracts_last_axes() {
    check(
        t::inner(&matrix(), &matrix()),
        &[2, 2],
        &[5., 11., 11., 25.],
    );
}
#[test]
fn vdot_flattens_unequal_ranks() {
    check(t::vdot(&matrix(), &a(&[4], &[1., 1., 1., 1.])), &[], &[10.]);
}
#[test]
fn vecdot_broadcasts_leading_dimensions() {
    check(t::vecdot(&matrix(), &vector()), &[2], &[5., 11.]);
}
#[test]
fn vecdot_requires_matching_axes() {
    error(
        t::vecdot(&vector(), &a(&[1], &[1.])),
        "axes must match; got shapes (2,) and (1,) with axis=-1",
    );
}
#[test]
fn linalg_vecdot_pairs_rows() {
    check(linalg::vecdot(&matrix(), &matrix()), &[2], &[5., 25.]);
}
#[test]
fn linalg_vecdot_conjugates_first_argument() {
    let x: CoreIrValue = Arc::new(NdArrayValue::from_vec_c64(vec![Complex32::new(1., 2.)]));
    let h = Array::from_core(linalg::vecdot(&x, &x).unwrap()).unwrap().to_host().unwrap();
    assert_eq!(h.storage(), &S::C64(vec![Complex32::new(5., 0.)]));
}
#[test]
fn kron_prepends_missing_dimensions() {
    check(
        t::kron(&vector(), &matrix()),
        &[2, 4],
        &[1., 2., 2., 4., 3., 4., 6., 8.],
    );
}
#[test]
fn kron_scalar_scales() {
    check(t::kron(&scalar(), &vector()), &[2], &[2., 4.]);
}
#[test]
fn tensordot_axis_pair_order() {
    check(
        t::tensordot(&matrix(), &matrix(), &[0, 1], &[1, 0]),
        &[],
        &[29.],
    );
}
#[test]
fn tensordot_no_contraction() {
    check(
        t::tensordot(&vector(), &vector(), &[], &[]),
        &[2, 2],
        &[1., 2., 2., 4.],
    );
}
#[test]
fn tensordot_mismatched_axis_lists() {
    let err = t::tensordot(&matrix(), &matrix(), &[0, 1], &[0]).unwrap_err();
    assert_eq!(err.source_class(), Some(SourceErrorClass::TypeError));
    assert!(
        err.to_string()
            .contains("tensordot requires axes lists to have equal length")
    );
}
#[test]
fn einsum_transpose_layout() {
    let out = einsum("ij->ji", &[(&[2, 3], &[1., 2., 3., 4., 5., 6.])]).unwrap();
    assert_eq!(out, (vec![3, 2], vec![1., 4., 2., 5., 3., 6.]));
}
#[test]
fn einsum_ellipsis_batch() {
    let out = einsum(
        "...i,i->...",
        &[(&[2, 2], &[1., 2., 3., 4.]), (&[2], &[1., 2.])],
    )
    .unwrap();
    assert_eq!(out, (vec![2], vec![5., 11.]));
}
#[test]
fn einsum_diagonal() {
    assert_eq!(
        einsum("ii->i", &[(&[2, 2], &[1., 2., 3., 4.])]).unwrap(),
        (vec![2], vec![1., 4.])
    );
}
#[test]
fn einsum_implicit_trace() {
    assert_eq!(
        einsum("ii", &[(&[2, 2], &[1., 2., 3., 4.])]).unwrap(),
        (vec![], vec![5.])
    );
}
#[test]
fn einsum_scalar_identity() {
    assert_eq!(einsum("", &[(&[], &[3.])]).unwrap(), (vec![], vec![3.]));
}
#[test]
fn einsum_broadcast_named_dimension() {
    let out = einsum("ij,ij->ij", &[(&[2, 1], &[1., 2.]), (&[1, 2], &[3., 4.])]).unwrap();
    assert_eq!(out, (vec![2, 2], vec![3., 4., 6., 8.]));
}

mod numpy_linalg {
    use super::*;
    use linalg as la;

    fn rect() -> CoreIrValue {
        a(&[3, 2], &[1., 0., 0., 2., 0., 0.])
    }
    fn batch() -> CoreIrValue {
        a(&[2, 2, 2], &[1., 2., 3., 4., 5., 6., 7., 8.])
    }
    fn imaginary() -> CoreIrValue {
        Arc::new(
            NdArrayValue::from_vec_c64(vec![Complex32::new(0., 1.)])
                .reshape(&[1, 1])
                .unwrap(),
        )
    }

    #[test]
    fn trace_last_two_dimensions() {
        check(la::trace(&batch()), &[2], &[5., 13.]);
    }
    #[test]
    fn diagonal_last_two_dimensions() {
        check(la::diagonal(&batch(), 1), &[2, 1], &[2., 6.]);
        check(la::diagonal(&batch(), -1), &[2, 1], &[3., 7.]);
    }
    #[test]
    fn diagonal_rejects_vector_instead_of_constructing_matrix() {
        assert_eq!(
            la::diagonal(&vector(), 0).unwrap_err().source_class(),
            Some(SourceErrorClass::ValueError)
        );
    }
    #[test]
    fn transpose_each_matrix() {
        check(
            la::matrix_transpose(&batch()),
            &[2, 2, 2],
            &[1., 3., 2., 4., 5., 7., 6., 8.],
        );
    }
    #[test]
    fn transpose_rank() {
        error(
            la::matrix_transpose(&vector()),
            "matrix_transpose requires at least 2 dimensions; got ndim=1",
        );
    }
    #[test]
    fn outer_rank() {
        error(
            la::outer(&matrix(), &vector()),
            "Input arrays must be one-dimensional, but they are x1.ndim=2 x2.ndim=1",
        );
    }
    #[test]
    fn matrix_power_zero_identity_per_batch() {
        check(
            la::matrix_power(&batch(), 0),
            &[2, 2, 2],
            &[1., 0., 0., 1., 1., 0., 0., 1.],
        );
    }
    #[test]
    fn matrix_power_signed_exponents() {
        let x = a(&[2, 2], &[1., 2., 0., 1.]);
        for n in [-5, -2, -1, 1, 2, 5] {
            check(
                la::matrix_power(&x, n),
                &[2, 2],
                &[1., 2. * n as f32, 0., 1.],
            );
        }
    }
    #[test]
    fn matrix_power_complex() {
        let x = la::matrix_power(&imaginary(), 2).unwrap();
        assert_eq!(
            Array::from_core(x).unwrap().to_host().unwrap().storage(),
            &S::C64(vec![Complex32::new(-1., 0.)])
        );
    }
    #[test]
    fn matrix_power_rank_error() {
        let CoreIrError::Source(e) = la::matrix_power(&vector(), 0).unwrap_err() else {
            panic!("expected a source error")
        };
        assert_eq!(e.class, SourceErrorClass::TypeError);
        assert_eq!(
            e.message,
            "1-dimensional array given. Array must be at least two-dimensional"
        );
    }
    #[test]
    fn matrix_power_square_error() {
        let CoreIrError::Source(e) = la::matrix_power(&rect(), 1).unwrap_err() else {
            panic!("expected a source error")
        };
        assert_eq!(e.class, SourceErrorClass::TypeError);
        assert_eq!(e.message, "Last 2 dimensions of the array must be square");
    }
    #[test]
    fn complex_norm_is_real() {
        check(la::norm(&imaginary(), None, None, false), &[], &[1.]);
    }
    #[test]
    fn norm_promotes_integer_input() {
        let x: CoreIrValue = Arc::new(NdArrayValue::from_vec_i32(vec![3, 4]));
        check(la::norm(&x, None, None, false), &[], &[5.]);
    }
    #[test]
    fn matrix_one_and_infinity_norms() {
        for (ord, val) in [("1", 6.), ("inf", 7.)] {
            check(la::norm(&matrix(), Some(ord), None, true), &[1, 1], &[val]);
        }
    }
    macro_rules! matrix_order {
        ($name:ident,$ord:literal,$expected:literal) => {
            #[test]
            fn $name() {
                check(
                    la::norm(&rect(), Some($ord), Some(&[0, 1]), false),
                    &[],
                    &[$expected],
                );
            }
        };
    }
    matrix_order!(spectral, "2", 2.);
    matrix_order!(least_singular, "-2", 1.);
    matrix_order!(nuclear, "nuc", 3.);
    matrix_order!(min_column_sum, "-1", 1.);
    matrix_order!(min_row_sum, "-inf", 0.);

    #[test]
    fn invalid_matrix_order() {
        error(
            la::norm(&matrix(), Some("bad"), None, false),
            "Invalid order 'bad' for matrix norm.",
        );
    }
    #[test]
    fn cholesky_default_symmetrizes() {
        // The average of both triangles gives [[4,2],[2,5]].
        check(
            la::cholesky(&a(&[2, 2], &[4., 4., 0., 5.])),
            &[2, 2],
            &[2., 0., 1., 2.],
        );
    }
    #[test]
    fn eigvalsh_default_symmetrizes() {
        let x = la::eigvalsh(&a(&[2, 2], &[2., 2., 0., 2.])).unwrap();
        let y = Array::from_core(x).unwrap().to_host().unwrap();
        let S::F32(v) = y.storage() else {
            panic!("expected float32")
        };
        assert_eq!(y.shape(), &[2]);
        assert!((v[0] - 1.).abs() < 1e-5 && (v[1] - 3.).abs() < 1e-5);
    }
    #[test]
    fn inv_shape_error() {
        error(
            la::inv(&rect()),
            "Argument to inv must have shape [..., n, n], got (3, 2).",
        );
    }
    #[test]
    fn cholesky_shape_error() {
        error(
            la::cholesky(&rect()),
            "Argument to linalg.cholesky must have shape [..., n, n], got (3, 2).",
        );
    }
    #[test]
    fn eigh_shape_error() {
        error(
            la::eigh(&rect()).map(|p| p.0),
            "Argument to linalg.eigh must have shape [..., n, n], got (3, 2).",
        );
    }
    #[test]
    fn slogdet_complex_phase() {
        let (sign, log) = la::slogdet(&imaginary()).unwrap();
        assert_eq!(
            Array::from_core(sign).unwrap().to_host().unwrap().storage(),
            &S::C64(vec![Complex32::new(0., 1.)])
        );
        check(Ok(log), &[], &[0.]);
    }
    #[test]
    fn slogdet_large_product_stays_finite() {
        let (sign, log) =
            la::slogdet(&a(&[3, 3], &[1e20, 0., 0., 0., 1e20, 0., 0., 0., 1e20])).unwrap();
        check(Ok(sign), &[], &[1.]);
        let y = Array::from_core(log).unwrap().to_host().unwrap();
        let S::F32(v) = y.storage() else {
            panic!("expected float32")
        };
        assert!((v[0] - 60. * std::f32::consts::LN_10).abs() < 1e-4);
    }
    #[test]
    fn solve_rejects_vector_lhs() {
        error(
            la::solve(&vector(), &vector()),
            "left hand array must be at least two dimensional; got a.shape=(2,)",
        );
    }
    #[test]
    fn solve_rejects_legacy_batched_vectors() {
        error(
            la::solve(&a(&[3, 2, 2], &[1.; 12]), &a(&[3, 2], &[1.; 6])),
            "Invalid shapes for solve: (3, 2, 2), (3, 2). Prior to JAX v0.5.0, this would have been treated as a batched 1-dimensional solve. To recover this behavior, use solve(a, b[..., None]).squeeze(-1).",
        );
    }
    #[test]
    fn solve_broadcasts_shared_vector() {
        let lhs = a(&[2, 2, 2], &[1., 0., 0., 1., 2., 0., 0., 2.]);
        check(la::solve(&lhs, &vector()), &[2, 2], &[1., 2., 0.5, 1.]);
    }
    #[test]
    fn qr_full_alias_means_reduced() {
        let (q, r) = la::qr(&rect(), "full").unwrap();
        assert_eq!(Array::from_core(q.unwrap()).unwrap().to_host().unwrap().shape(), &[3, 2]);
        assert_eq!(Array::from_core(r).unwrap().to_host().unwrap().shape(), &[2, 2]);
    }
    #[test]
    fn qr_raw_returns_transposed_factors_and_tau() {
        let (h, tau) = la::qr(&rect(), "raw").unwrap();
        assert_eq!(Array::from_core(h.unwrap()).unwrap().to_host().unwrap().shape(), &[2, 3]);
        assert_eq!(Array::from_core(tau).unwrap().to_host().unwrap().shape(), &[2]);
    }
    #[test]
    fn qr_invalid_mode() {
        error(
            la::qr(&matrix(), "economic").map(|p| p.1),
            "Unsupported QR decomposition mode 'economic'",
        );
    }
    #[test]
    fn svd_values_only_sorted() {
        let (u, s, v) = la::svd(&rect(), false, false).unwrap();
        assert!(u.is_none() && v.is_none());
        check(Ok(s), &[2], &[2., 1.]);
    }
}
