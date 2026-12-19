use jax::example_libraries::optimizers::{cosine_decay, exponential_decay, piecewise_constant};
use jax::scipy::special::{huber_f64, kl_div_f64, pseudo_huber_f64, xlog1py_f64, xlogy_f64};

#[test]
fn special_and_schedules_work() {
    assert_eq!(xlogy_f64(0.0, 0.0), 0.0);
    assert!((xlogy_f64(2.0, std::f64::consts::E) - 2.0).abs() < 1e-12);
    assert_eq!(xlog1py_f64(0.0, -1.0), 0.0);
    assert!((kl_div_f64(2.0, 2.0)).abs() < 1e-12);
    assert_eq!(kl_div_f64(0.0, 3.0), 3.0);
    assert_eq!(huber_f64(1.0, 0.5), 0.125);
    assert_eq!(huber_f64(1.0, 3.0), 2.5);
    assert!(pseudo_huber_f64(1.0, 0.0).abs() < 1e-12);

    assert!((exponential_decay(1.0, 10.0, 0.5, 10.0) - 0.5).abs() < 1e-12);
    assert!((cosine_decay(1.0, 100.0, 0.0, 0.0) - 1.0).abs() < 1e-12);
    assert!((cosine_decay(1.0, 100.0, 0.0, 100.0)).abs() < 1e-12);
    assert_eq!(piecewise_constant(&[10, 20], &[1.0, 0.5, 0.1], 5), 1.0);
    assert_eq!(piecewise_constant(&[10, 20], &[1.0, 0.5, 0.1], 15), 0.5);
    assert_eq!(piecewise_constant(&[10, 20], &[1.0, 0.5, 0.1], 25), 0.1);
}
