//! Real handwritten digit recognition (MNIST 60,000 train / 10,000 test) using
//! the public `jax::*` and `jax::numpy as jnp` facade — zero Python, zero `_src`,
//! zero `lax_numpy`.
//!
//! Run on CPU, GPU, or TPU:
//!   PJRT_CPU_PLUGIN_PATH=/path/to/pjrt_plugin.so cargo run --release --example mnist_mlp_jit
//!
//! Reads the 4 standard MNIST IDX files from `MNIST_DIR` (default `/tmp/jax_example_data`).
//! If missing, downloads and extracts them once from `https://storage.googleapis.com/cvdf-datasets/mnist/`
//! using `curl` and `gzip`.

use std::path::Path;
use std::process::Command;
use std::time::Instant;

use jax::numpy as jnp;
use jax::{Array, GradOptions};

const MNIST_BASE_URL: &str = "https://storage.googleapis.com/cvdf-datasets/mnist/";
const MNIST_FILES: [&str; 4] = [
    "train-images-idx3-ubyte",
    "train-labels-idx1-ubyte",
    "t10k-images-idx3-ubyte",
    "t10k-labels-idx1-ubyte",
];

const IN_DIM: usize = 28 * 28;
const HIDDEN: usize = 256;
const CLASSES: usize = 10;

fn ensure_mnist_files(dir: &Path) {
    std::fs::create_dir_all(dir).unwrap_or_else(|e| panic!("mkdir {}: {e}", dir.display()));
    for name in MNIST_FILES {
        if dir.join(name).is_file() {
            continue;
        }
        let gz_name = format!("{name}.gz");
        let gz_path = dir.join(&gz_name);
        let url = format!("{MNIST_BASE_URL}{gz_name}");
        println!("Downloading {url} ...");
        assert!(
            Command::new("curl")
                .args(["-fsSL", &url, "-o"])
                .arg(&gz_path)
                .status()
                .expect("curl failed")
                .success(),
            "curl failed for {url}"
        );
        assert!(
            Command::new("gzip")
                .args(["-df"])
                .arg(&gz_path)
                .status()
                .expect("gzip failed")
                .success(),
            "gzip failed for {}",
            gz_path.display()
        );
    }
}

fn read_idx_images(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert!(
        bytes.len() >= 16 && u32::from_be_bytes(bytes[0..4].try_into().unwrap()) == 2051,
        "invalid MNIST image header: {}",
        path.display()
    );
    let count = u32::from_be_bytes(bytes[4..8].try_into().unwrap()) as usize;
    let rows = u32::from_be_bytes(bytes[8..12].try_into().unwrap()) as usize;
    let cols = u32::from_be_bytes(bytes[12..16].try_into().unwrap()) as usize;
    assert_eq!(rows * cols, IN_DIM, "expected 28x28 MNIST images");
    assert_eq!(bytes.len(), 16 + count * IN_DIM, "truncated MNIST image file");
    bytes[16..].iter().map(|&b| b as f32 / 255.0).collect()
}

fn read_idx_labels(path: &Path) -> Vec<u8> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert!(
        bytes.len() >= 8 && u32::from_be_bytes(bytes[0..4].try_into().unwrap()) == 2049,
        "invalid MNIST label header: {}",
        path.display()
    );
    let count = u32::from_be_bytes(bytes[4..8].try_into().unwrap()) as usize;
    assert_eq!(bytes.len(), 8 + count, "truncated MNIST label file");
    bytes[8..].to_vec()
}

fn one_hot(labels: &[u8]) -> Vec<f32> {
    let mut out = vec![0.0_f32; labels.len() * CLASSES];
    for (i, &lbl) in labels.iter().enumerate() {
        out[i * CLASSES + lbl as usize] = 1.0;
    }
    out
}

fn init_weight(rows: usize, cols: usize, seed: u64) -> Array {
    let scale = (2.0_f32 / rows as f32).sqrt();
    let mut s = seed;
    let vals: Vec<f32> = (0..rows * cols)
        .map(|_| {
            let mut sum = 0.0_f32;
            for _ in 0..6 {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                sum += ((s >> 40) as f32 / (1u32 << 24) as f32) - 0.5;
            }
            sum * std::f32::consts::SQRT_2 * scale
        })
        .collect();
    jnp::reshape(jnp::array(vals), &[rows as isize, cols as isize])
}

fn loss_fn(w1: &Array, b1: &Array, w2: &Array, b2: &Array, x: &Array, y: &Array) -> Array {
    let h1 = jnp::maximum(jnp::matmul(x, w1) + b1, jnp::array(0.0_f32));
    let logits = jnp::matmul(h1, w2) + b2;
    let diff = logits - y;
    jnp::mean(&diff * &diff) * (CLASSES as f32)
}

fn accuracy(logits: &[f32], labels: &[u8]) -> f64 {
    let ok = logits
        .chunks_exact(CLASSES)
        .zip(labels.iter().copied())
        .filter(|(row, lbl)| {
            let pred = row
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map_or(0, |(i, _)| i);
            pred == *lbl as usize
        })
        .count();
    ok as f64 / labels.len() as f64
}

fn main() {
    let dir_str = std::env::var("MNIST_DIR").unwrap_or_else(|_| "/tmp/jax_example_data".to_owned());
    let dir = Path::new(&dir_str);
    ensure_mnist_files(dir);

    let train_x = read_idx_images(&dir.join(MNIST_FILES[0]));
    let train_y = read_idx_labels(&dir.join(MNIST_FILES[1]));
    let test_x = read_idx_images(&dir.join(MNIST_FILES[2]));
    let test_y = read_idx_labels(&dir.join(MNIST_FILES[3]));
    let n_train = train_y.len();
    let n_test = test_y.len();

    let batch_size = 128usize;
    let epochs = 5usize;
    let lr = 0.25_f32;

    let mut w1 = init_weight(IN_DIM, HIDDEN, 1);
    let mut b1 = jnp::array(vec![0.0_f32; HIDDEN]);
    let mut w2 = init_weight(HIDDEN, CLASSES, 2);
    let mut b2 = jnp::array(vec![0.0_f32; CLASSES]);

    println!("MNIST train={n_train} test={n_test} | MLP [{IN_DIM}, {HIDDEN}, {CLASSES}]");
    let predict = jax::jit(|w1: &Array, b1: &Array, w2: &Array, b2: &Array, x: &Array| {
        let h1 = jnp::maximum(jnp::matmul(x, w1) + b1, jnp::array(0.0_f32));
        jnp::matmul(h1, w2) + b2
    });

    let grad_opt = |i: usize| GradOptions {
        argnums: vec![i],
        ..GradOptions::default()
    };
    let train_step = jax::jit(move |w1: &Array, b1: &Array, w2: &Array, b2: &Array, x: &Array, y: &Array| {
        let (loss, gw1) = jax::value_and_grad_with_options(loss_fn, grad_opt(0))(w1, b1, w2, b2, x, y);
        let gb1 = jax::grad_with_options(loss_fn, grad_opt(1))(w1, b1, w2, b2, x, y);
        let gw2 = jax::grad_with_options(loss_fn, grad_opt(2))(w1, b1, w2, b2, x, y);
        let gb2 = jax::grad_with_options(loss_fn, grad_opt(3))(w1, b1, w2, b2, x, y);
        (
            w1 - gw1 * lr,
            b1 - gb1 * lr,
            w2 - gw2 * lr,
            b2 - gb2 * lr,
            loss,
        )
    });

    let test_x_dev = jnp::reshape(jnp::array(test_x), &[n_test as isize, IN_DIM as isize]);
    let t_start = Instant::now();
    let batches = n_train / batch_size;
    for epoch in 1..=epochs {
        let mut epoch_loss = 0.0_f64;
        for bi in 0..batches {
            let s = bi * batch_size;
            let bx = jnp::reshape(
                jnp::array(train_x[s * IN_DIM..(s + batch_size) * IN_DIM].to_vec()),
                &[batch_size as isize, IN_DIM as isize],
            );
            let by = jnp::reshape(
                jnp::array(one_hot(&train_y[s..s + batch_size])),
                &[batch_size as isize, CLASSES as isize],
            );
            let (nw1, nb1, nw2, nb2, loss) = train_step(&w1, &b1, &w2, &b2, &bx, &by);
            epoch_loss += loss.as_f32_vec().unwrap()[0] as f64;
            w1 = nw1;
            b1 = nb1;
            w2 = nw2;
            b2 = nb2;
        }
        let logits = predict(&w1, &b1, &w2, &b2, &test_x_dev).as_f32_vec().unwrap();
        let acc = accuracy(&logits, &test_y);
        println!(
            "epoch {epoch}/{epochs} | loss={:.4} | test_acc={:.2}% | elapsed={:.2}s",
            epoch_loss / batches as f64,
            acc * 100.0,
            t_start.elapsed().as_secs_f64()
        );
    }
}
