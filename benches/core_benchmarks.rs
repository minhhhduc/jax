//! Lightweight zero-dependency Rust benchmark suite covering `faer`, `rustfft`,
//! `sprs`, and `Threefry-2x32` PRNG (matching `jax/benchmarks/`).

use std::time::Instant;

use jax::_src::linalg_adapter::{cholesky_lower, det, inverse_lu, matmul};
use jax::_src::random::prng::PrngKey;
use jax::_src::random::threefry2x32::threefry_2x32;
use jax::experimental::sparse::CSR;

fn bench<F: FnMut()>(name: &str, iters: usize, mut f: F) {
    let start = Instant::now();
    for _ in 0..iters {
        f();
    }
    let elapsed = start.elapsed();
    println!("{name}: {iters} iters in {elapsed:?}");
}

fn main() {
    let n = 32_usize;
    let mut a = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            a[i * n + j] = if i == j { n as f64 + 1.0 } else { 0.1 };
        }
    }
    let b = a.clone();

    bench("faer_matmul_32x32", 50, || {
        let _ = std::hint::black_box(matmul(&a, n, n, &b, n));
    });
    bench("faer_cholesky_32x32", 50, || {
        let _ = std::hint::black_box(cholesky_lower(&a, n));
    });
    bench("faer_inv_det_32x32", 50, || {
        let _ = std::hint::black_box((inverse_lu(&a, n), det(&a, n)));
    });

    let csr = CSR::fromdense(&a, [n, n]).expect("valid csr");
    let x = vec![1.0; n];
    bench("sprs_csr_matvec_32x32", 200, || {
        let _ = std::hint::black_box(csr.matvec(&x));
    });

    let key = PrngKey::from_seed(0);
    bench("threefry2x32_1000", 50, || {
        for i in 0..1000_u32 {
            let _ = std::hint::black_box(threefry_2x32(key.0, [0, i]));
        }
    });
}
