use jax::scipy::stats::kde::{BwMethod, GaussianKde};

#[test]
fn gaussian_kde_evaluates_symmetric_density() {
    let kde = GaussianKde::new(vec![-1.0, 0.0, 1.0], Some(BwMethod::Scott), None).unwrap();
    assert!((kde.neff - 3.0).abs() < 1e-12);
    let vals = kde.evaluate(&[-1.0, 0.0, 1.0]);
    assert!((vals[0] - vals[2]).abs() < 1e-12);
    assert!(vals[1] > vals[0]);

    let lp = kde.logpdf(&[0.0]);
    assert!((lp[0].exp() - vals[1]).abs() < 1e-12);

    assert!(GaussianKde::new(vec![1.0], None, None).is_err());
    assert!(GaussianKde::new(vec![1.0, 2.0], None, Some(vec![1.0])).is_err());
}
