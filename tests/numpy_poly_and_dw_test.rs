use jax::_src::lax::double_word::DoubleWord;
use jax::_src::numpy::polynomial::{poly, polyadd, polyder, polyint, polymul, polysub, polyval};

#[test]
fn polynomial_operations_match_numpy_conventions() {
    assert_eq!(poly(&[1.0, 2.0, 3.0]), vec![1.0, -6.0, 11.0, -6.0]);
    assert_eq!(poly(&[]), vec![1.0]);
    assert_eq!(polyval(&[1.0, -2.0, 1.0], 3.0), 4.0);
    assert_eq!(polyadd(&[1.0, 2.0], &[3.0, 4.0, 5.0]), vec![3.0, 5.0, 7.0]);
    assert_eq!(polysub(&[1.0, 2.0, 3.0], &[1.0, 2.0, 1.0]), vec![0.0, 0.0, 2.0]);
    assert_eq!(polymul(&[1.0, 1.0], &[1.0, -1.0]), vec![1.0, 0.0, -1.0]);
    assert_eq!(polyder(&[3.0, 2.0, 1.0], 1), vec![6.0, 2.0]);
    assert_eq!(polyder(&[3.0, 2.0, 1.0], 3), Vec::<f64>::new());
    assert_eq!(polyint(&[6.0, 2.0], 1, 1.0).unwrap(), vec![3.0, 2.0, 1.0]);
}

#[test]
fn double_word_preserves_small_increments() {
    let one = DoubleWord::from_f64(1.0);
    let eps = DoubleWord::from_f64(1e-18);
    let sum = one.add(eps);
    // Standard f64 loses 1e-18 when added to 1.0; DoubleWord preserves it.
    assert_eq!(sum.hi, 1.0);
    assert!((sum.lo - 1e-18).abs() < 1e-30);
    assert!((sum.sub(one).to_f64() - 1e-18).abs() < 1e-30);

    let prod = DoubleWord::two_prod(1.0 + 1e-10, 1.0 - 1e-10);
    let exact = prod.sub(DoubleWord::from_f64(1.0)).to_f64();
    assert!((exact + 1e-20).abs() < 1e-25, "{exact}");
}
