//! Python-free Rust port of `examples/datasets.py` (synthetic batch iterator helpers).

/// Generates `n` deterministic synthetic `(features, label)` samples.
pub fn synthetic_classification(n: usize, dim: usize, num_classes: usize) -> (Vec<f64>, Vec<usize>) {
    let mut x = Vec::with_capacity(n * dim);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let cls = i % num_classes.max(1);
        y.push(cls);
        for d in 0..dim {
            x.push((i as f64 * 0.1 + d as f64 * 0.01 + cls as f64).sin());
        }
    }
    (x, y)
}

fn main() {
    let (x, y) = synthetic_classification(8, 4, 2);
    println!("datasets: x_len={}, y_len={}", x.len(), y.len());
}
