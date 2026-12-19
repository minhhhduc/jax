use jax::scipy::stats::core::{entropy, kurtosis_excess, pearsonr, skew, zscore};

#[test]
fn scipy_stats_helpers_work() {
    let z = zscore(&[1.0, 2.0, 3.0], 0);
    assert!(z.iter().sum::<f64>().abs() < 1e-12);
    assert_eq!(zscore(&[5.0, 5.0], 0), vec![0.0, 0.0]);

    assert!(skew(&[1.0, 2.0, 3.0]).abs() < 1e-12);
    assert!((kurtosis_excess(&[-1.0, 1.0]) + 2.0).abs() < 1e-12);

    assert!((pearsonr(&[1.0, 2.0, 3.0], &[2.0, 4.0, 6.0]).unwrap() - 1.0).abs() < 1e-12);
    assert!((pearsonr(&[1.0, 2.0, 3.0], &[6.0, 4.0, 2.0]).unwrap() + 1.0).abs() < 1e-12);
    assert!(pearsonr(&[1.0], &[1.0, 2.0]).is_err());

    assert!((entropy(&[0.5, 0.5]) - 2.0_f64.ln()).abs() < 1e-12);
    assert!((entropy(&[1.0, 0.0])).abs() < 1e-12);
}
