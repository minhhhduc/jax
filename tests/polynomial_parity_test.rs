//! Recorded from JAX f89b64d60e with jaxlib 0.12.1 on CPU, x64 enabled.
//! JAX 0.12.1 numpy.polynomial default shape and numerical contracts.
use jax::_src::{
    core::{CoreIrError, SourceErrorClass},
    numpy::polynomial::*,
};

#[test]
fn addition_retains_cancelled_leading_term() {
    assert_eq!(polyadd(&[1., 2.], &[-1., 3.]), [0., 5.]);
}
#[test]
fn subtraction_retains_zero_polynomial_length() {
    assert_eq!(polysub(&[1., 2., 3.], &[1., 2., 3.]), [0.; 3]);
}
#[test]
fn multiplication_preserves_leading_zeros() {
    assert_eq!(polymul(&[0., 1.], &[1., 2.]), [0., 1., 2.]);
}
#[test]
fn multiplication_treats_empty_as_single_zero() {
    for n in 0..=8 {
        let p = vec![1.; n];
        assert_eq!(polymul(&[], &p), vec![0.; n.max(1)]);
        assert_eq!(polymul(&p, &[]), vec![0.; n.max(1)]);
    }
}
#[test]
fn division_preserves_full_remainder() {
    let (q, r) = polydiv(&[1., 2., 3.], &[1., 1.]).unwrap();
    assert_eq!(q, [1., 1.]);
    assert_eq!(r, [0., 0., 2.]);
}
#[test]
fn division_retains_quotient_length() {
    let (q, r) = polydiv(&[0., 1., -1.], &[1., -1.]).unwrap();
    assert_eq!(q, [0., 1.]);
    assert_eq!(r, [0.; 3]);
}
#[test]
fn division_short_dividend() {
    assert_eq!(polydiv(&[1.], &[1., 2.]).unwrap(), (vec![0.], vec![1.]));
}
#[test]
fn derivative_zero_order_is_identity() {
    assert_eq!(polyder(&[0., 1., 2.], 0), [0., 1., 2.]);
}
#[test]
fn derivative_past_degree_is_empty() {
    for n in 1..=8 {
        for order in n..=n + 2 {
            assert!(polyder(&vec![1.; n], order).is_empty());
        }
    }
}
#[test]
fn derivative_preserves_leading_zeros() {
    assert_eq!(polyder(&[0., 2., 4.], 1), [0., 2.]);
}
#[test]
fn repeated_integral_broadcasts_constant() {
    assert_eq!(polyint(&[6.], 3, 2.).unwrap(), [1., 1., 2., 2.]);
}
#[test]
fn unstripped_roots_preserve_finite_roots_before_nan_padding() {
    let roots = roots(&[0., 1., -2.], false);
    assert_eq!(roots.len(), 2);
    assert_eq!(roots[0], (2., 0.));
    assert!(roots[1].0.is_nan() && roots[1].1.is_nan());
}
#[test]
fn unstripped_zero_polynomial_has_complex_nan_roots() {
    let roots = roots(&[0., 0., 0.], false);
    assert_eq!(roots.len(), 2);
    assert!(roots.iter().all(|(r, i)| r.is_nan() && i.is_nan()));
}
#[test]
fn stripped_roots_skip_only_leading_zeros() {
    assert!(roots(&[0., 0., 0.], true).is_empty());
    assert_eq!(roots(&[0., 1., 0.], true), [(0., 0.)]);
}
#[test]
fn polynomial_from_roots_evaluates_at_each_root() {
    let coefficients: &[&[f64]] = &[
        &[1., 3.],
        &[1., 5., 6.],
        &[1., 6., 11., 6.],
        &[1., 6., 11., 6., 0.],
        &[1., 5., 5., -5., -6., 0.],
        &[1., 3., -5., -15., 4., 12., 0.],
        &[1., 0., -14., 0., 49., 0., -36., 0.],
    ];
    for (n, expected) in (1..=7).zip(coefficients) {
        let xs: Vec<_> = (0..n).map(|i| f64::from(i) - 3.).collect();
        let p = poly(&xs);
        assert_eq!(p, *expected);
        assert_eq!(polyval_slice(expected, &xs), vec![0.; xs.len()]);
    }
}
#[test]
fn least_squares_permits_underdetermined_fit() {
    let c = polyfit(&[1.], &[2.], 1).unwrap();
    assert_eq!(c.len(), 2);
    for (got, want) in c.iter().zip([0.9999999999999996, 0.9999999999999998]) {
        assert!((got - want).abs() < 1e-12);
    }
}
#[test]
fn least_squares_rank_deficient_fit() {
    let c = polyfit(&[1., 1.], &[2., 2.], 1).unwrap();
    assert_eq!(c.len(), 2);
    for (got, want) in c.iter().zip([1., 0.9999999999999999]) {
        assert!((got - want).abs() < 1e-12);
    }
}
#[track_caller]
fn fit_error(x: &[f64], y: &[f64], msg: &str) {
    let CoreIrError::Source(e) = polyfit(x, y, 1).unwrap_err() else {
        panic!("expected a source error")
    };
    assert_eq!(e.class, SourceErrorClass::TypeError);
    assert_eq!(e.message, msg);
}
#[test]
fn empty_x_before_length_check() {
    fit_error(&[], &[1.], "expected non-empty vector for x");
}
#[test]
fn different_sample_counts() {
    fit_error(&[0., 1.], &[1.], "expected x and y to have same length");
}
