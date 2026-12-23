use jax::scipy::linalg::{frobenius_norm, kron, outer, trace_square};
use jax::scipy::stats::core::{iqr, median, percentile, spearmanr};

#[test]
fn linalg_and_stats_ext_work() {
    assert_eq!(trace_square(&[1.0, 2.0, 3.0, 4.0], 2).unwrap(), 5.0);
    assert!((frobenius_norm(&[3.0, 4.0]) - 5.0).abs() < 1e-12);
    assert_eq!(outer(&[1.0, 2.0], &[3.0, 4.0]), vec![3.0, 4.0, 6.0, 8.0]);
    assert_eq!(
        kron(&[1.0, 2.0], (1, 2), &[3.0, 4.0], (1, 2)).unwrap(),
        vec![3.0, 4.0, 6.0, 8.0]
    );

    assert_eq!(median(&[3.0, 1.0, 2.0]).unwrap(), 2.0);
    assert_eq!(median(&[1.0, 2.0, 3.0, 4.0]).unwrap(), 2.5);
    assert_eq!(percentile(&[0.0, 100.0], 25.0).unwrap(), 25.0);
    assert_eq!(iqr(&[0.0, 25.0, 50.0, 75.0, 100.0]).unwrap(), 50.0);
    assert!((spearmanr(&[1.0, 2.0, 3.0], &[10.0, 100.0, 1000.0]).unwrap() - 1.0).abs() < 1e-12);
}
