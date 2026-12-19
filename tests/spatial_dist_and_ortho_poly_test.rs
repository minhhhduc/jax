use jax::_src::numpy::polynomial::{hermval, legval};
use jax::scipy::spatial::distance::{cdist_euclidean, chebyshev, cityblock, cosine, euclidean};

#[test]
fn spatial_distance_and_ortho_poly_work() {
    assert!((euclidean(&[0.0, 0.0], &[3.0, 4.0]).unwrap() - 5.0).abs() < 1e-12);
    assert_eq!(cityblock(&[1.0, 2.0], &[4.0, 6.0]).unwrap(), 7.0);
    assert_eq!(chebyshev(&[1.0, 2.0], &[4.0, 6.0]).unwrap(), 4.0);
    assert!((cosine(&[1.0, 0.0], &[0.0, 1.0]).unwrap() - 1.0).abs() < 1e-12);
    assert!(cosine(&[0.0, 0.0], &[1.0, 0.0]).is_err());

    let d = cdist_euclidean(&[0.0, 0.0, 3.0, 4.0], 2, &[0.0, 0.0], 1, 2).unwrap();
    assert_eq!(d, vec![0.0, 5.0]);

    // P_2(x) = (3x^2 - 1)/2 -> P_2(0.5) = -0.125
    assert!((legval(0.5, &[0.0, 0.0, 1.0]) + 0.125).abs() < 1e-12);
    // H_2(x) = 4x^2 - 2 -> H_2(1.0) = 2.0
    assert!((hermval(1.0, &[0.0, 0.0, 1.0]) - 2.0).abs() < 1e-12);
}

#[test]
fn extra_distances_and_laguerre_work() {
    use jax::_src::numpy::polynomial::lagval;
    use jax::scipy::spatial::distance::{braycurtis, canberra, hamming, sqeuclidean};
    assert_eq!(sqeuclidean(&[0.0, 0.0], &[3.0, 4.0]).unwrap(), 25.0);
    assert!((canberra(&[1.0, 0.0], &[3.0, 0.0]).unwrap() - 0.5).abs() < 1e-12);
    assert!((braycurtis(&[1.0, 2.0], &[1.0, 2.0]).unwrap()).abs() < 1e-12);
    assert!((hamming(&[1.0, 2.0, 3.0, 4.0], &[1.0, 0.0, 3.0, 9.0]).unwrap() - 0.5).abs() < 1e-12);
    // L_2(x) = (x^2 - 4x + 2)/2 -> L_2(2.0) = -1.0
    assert!((lagval(2.0, &[0.0, 0.0, 1.0]) + 1.0).abs() < 1e-12);
}
