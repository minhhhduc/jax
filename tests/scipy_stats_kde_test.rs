use jax::scipy::stats::kde::{BwMethod, GaussianKde};

#[test]
fn gaussian_kde_evaluates_symmetric_density() {
    let mut kde = GaussianKde::new(vec![-1.0, 0.0, 1.0], Some(BwMethod::Scott), None).unwrap();
    assert!((kde.neff - 3.0).abs() < 1e-12);
    let vals = kde.evaluate(&[-1.0, 0.0, 1.0]);
    assert!((vals[0] - vals[2]).abs() < 1e-12);
    assert!(vals[1] > vals[0]);

    let lp = kde.logpdf(&[0.0]);
    assert!((lp[0].exp() - vals[1]).abs() < 1e-12);

    let integral = kde.integrate_box_1d(-1.0, 1.0).unwrap();
    assert!(integral > 0.0 && integral < 1.0);
    assert!(kde.integrate_kde(&kde).unwrap() > 0.0);
    assert!(kde.integrate_gaussian(&[0.0], &[1.0]).unwrap() > 0.0);
    assert!(kde.set_bandwidth(Some(BwMethod::Scott)).is_err());

    let multivariate = GaussianKde::new_with_dimensions(
        vec![-1.0, 0.0, 1.0, 1.0, 0.0, 1.0],
        2,
        Some(BwMethod::Silverman),
        None,
    )
    .unwrap();
    assert_eq!(multivariate.dimensions, 2);
    assert_eq!(multivariate.samples, 3);
    assert_eq!(multivariate.try_logpdf(&[0.0, 0.0]).unwrap().len(), 1);
    assert!(multivariate.try_logpdf(&[0.0]).is_err());
    assert!(multivariate.integrate_box_1d(-1.0, 1.0).is_err());

    assert!(GaussianKde::new(vec![1.0], None, None).is_err());
    assert!(GaussianKde::new(vec![1.0, 2.0], None, Some(vec![1.0])).is_err());
}
