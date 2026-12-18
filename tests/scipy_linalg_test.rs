use std::any::Any;
use std::sync::Arc;

use jax::_src::core::CoreIrValue;
use jax::_src::host_array::{HostArray, HostStorage};
use jax::scipy::linalg;

fn f64_arr(shape: &[usize], data: Vec<f64>) -> CoreIrValue {
    let dims: Vec<isize> = shape.iter().map(|dim| *dim as isize).collect();
    Arc::new(HostArray::from_vec_f64(data).reshape(&dims).unwrap()) as CoreIrValue
}

fn data(value: &CoreIrValue) -> Vec<f64> {
    let host = (&**value as &dyn Any)
        .downcast_ref::<HostArray>()
        .expect("expected HostArray");
    match host.storage() {
        HostStorage::F64(values) => values.clone(),
        HostStorage::F32(values) => values.iter().map(|&value| value as f64).collect(),
        other => panic!("expected float storage, got {other:?}"),
    }
}

fn close(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (a, b) in actual.iter().zip(expected.iter()) {
        assert!((a - b).abs() <= 1e-9, "{actual:?} != {expected:?}");
    }
}

fn matmul(a: &[f64], b: &[f64], n: usize, k: usize, m: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * m];
    for row in 0..n {
        for column in 0..m {
            let mut sum = 0.0;
            for inner in 0..k {
                sum += a[row * k + inner] * b[inner * m + column];
            }
            out[row * m + column] = sum;
        }
    }
    out
}

#[test]
fn cholesky_solve_inv_and_det() {
    let a = f64_arr(&[2, 2], vec![4.0, 1.0, 1.0, 3.0]);
    let lower = linalg::cholesky(&a, true).unwrap();
    close(&data(&lower), &[2.0, 0.0, 0.5, 2.75f64.sqrt()]);
    let upper = linalg::cholesky(&a, false).unwrap();
    close(&data(&upper), &[2.0, 0.5, 0.0, 2.75f64.sqrt()]);

    // Not positive definite -> NaN like XLA's Cholesky.
    let bad = f64_arr(&[2, 2], vec![1.0, 2.0, 2.0, 1.0]);
    assert!(
        data(&linalg::cholesky(&bad, true).unwrap())
            .iter()
            .all(|value| value.is_nan())
    );

    // Solve A x = b for A = [[4, 1], [1, 3]]: x = (1/11) * [19, 23].
    let b = f64_arr(&[2, 1], vec![9.0, 8.0]);
    let solved = linalg::solve(&a, &b, false).unwrap();
    close(&data(&solved), &[19.0 / 11.0, 23.0 / 11.0]);

    // Transposed solve on a non-symmetric system.
    let non_symmetric = f64_arr(&[2, 2], vec![3.0, 1.0, 1.0, 2.0]);
    let transposed = linalg::solve(&non_symmetric, &b, true).unwrap();
    let solved = data(&transposed);
    let at = [3.0, 1.0, 1.0, 2.0];
    close(&matmul(&at, &solved, 2, 2, 1), &[9.0, 8.0]);

    // Inverse of A = [[4, 1], [1, 3]] is (1/11) * [[3, -1], [-1, 4]].
    let inverse = data(&linalg::inv(&a).unwrap());
    close(
        &inverse,
        &[3.0 / 11.0, -1.0 / 11.0, -1.0 / 11.0, 4.0 / 11.0],
    );
    let product = matmul(&data(&a), &inverse, 2, 2, 2);
    close(&product, &[1.0, 0.0, 0.0, 1.0]);

    let determinant = data(&linalg::det(&a).unwrap());
    close(&determinant, &[11.0]);
}

#[test]
fn solve_triangular_and_lu_factorizations() {
    let lower = f64_arr(&[2, 2], vec![2.0, 0.0, 0.5, 2.75f64.sqrt()]);
    let b = f64_arr(&[2, 1], vec![4.0, 7.0]);
    let x = data(&linalg::solve_triangular(&lower, &b, true, false, false).unwrap());
    close(&matmul(&data(&lower), &x, 2, 2, 1), &[4.0, 7.0]);

    let upper = f64_arr(&[2, 2], vec![2.0, 0.5, 0.0, 2.75f64.sqrt()]);
    let x = data(&linalg::solve_triangular(&upper, &b, false, false, false).unwrap());
    close(&matmul(&data(&upper), &x, 2, 2, 1), &[4.0, 7.0]);

    // LU docstring example: A = P @ L @ U with the documented P.
    let a = f64_arr(&[3, 3], vec![1.0, 2.0, 3.0, 5.0, 4.0, 2.0, 3.0, 2.0, 1.0]);
    let (p, l, u) = linalg::lu(&a).unwrap();
    close(&data(&p), &[0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
    let lu_product = matmul(&matmul(&data(&p), &data(&l), 3, 3, 3), &data(&u), 3, 3, 3);
    close(&lu_product, &data(&a));

    let (pl, u) = linalg::lu_permute_l(&a).unwrap();
    close(&matmul(&data(&pl), &data(&u), 3, 3, 3), &data(&a));

    // Batched determinants.
    let batched = f64_arr(&[2, 2, 2], vec![1.0, 0.0, 0.0, 2.0, 3.0, 1.0, 1.0, 2.0]);
    let dets = data(&linalg::det(&batched).unwrap());
    close(&dets, &[2.0, 5.0]);
}

#[test]
fn eigh_and_qr_factorizations() {
    let a = f64_arr(&[2, 2], vec![2.0, 1.0, 1.0, 2.0]);
    let (w, v) = linalg::eigh(&a, None, true, false).unwrap();
    close(&data(&w), &[1.0, 3.0]);
    let vectors = data(v.as_ref().unwrap());
    close(
        &matmul(&data(&a), &vectors, 2, 2, 2),
        &[
            vectors[0] * 1.0,
            vectors[1] * 3.0,
            vectors[2] * 1.0,
            vectors[3] * 3.0,
        ],
    );
    // Orthonormal eigenvector columns.
    let gram = matmul(&transpose(&vectors, 2, 2), &vectors, 2, 2, 2);
    close(&gram, &[1.0, 0.0, 0.0, 1.0]);

    // eigvals_only omits the eigenvectors.
    let (w, v) = linalg::eigh(&a, None, false, true).unwrap();
    close(&data(&w), &[1.0, 3.0]);
    assert!(v.is_none());

    // Generalized problem A v = w B v with B = 2 I.
    let b = f64_arr(&[2, 2], vec![2.0, 0.0, 0.0, 2.0]);
    let (w, _v) = linalg::eigh(&a, Some(&b), true, true).unwrap();
    close(&data(&w), &[0.5, 1.5]);

    // QR: A = Q R with orthonormal columns.
    let (q, r) = linalg::qr(&a, "economic", false).unwrap();
    let q = q.unwrap();
    let product = matmul(&data(&q), &data(&r), 2, 2, 2);
    close(&product, &data(&a));
    let gram = matmul(&transpose(&data(&q), 2, 2), &data(&q), 2, 2, 2);
    close(&gram, &[1.0, 0.0, 0.0, 1.0]);

    // Rectangular input (m > n) keeps the source shapes.
    let tall = f64_arr(&[3, 2], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let (q, r) = linalg::qr(&tall, "economic", false).unwrap();
    let q = q.unwrap();
    let host_q = (&*q as &dyn Any).downcast_ref::<HostArray>().unwrap();
    let host_r = (&*r as &dyn Any).downcast_ref::<HostArray>().unwrap();
    assert_eq!(host_q.shape(), &[3, 2]);
    assert_eq!(host_r.shape(), &[2, 2]);
    let product = matmul(&data(&q), &data(&r), 3, 2, 2);
    close(&product, &data(&tall));

    // mode="r" returns only R; pivoting is not translated.
    let (q, _r) = linalg::qr(&a, "r", false).unwrap();
    assert!(q.is_none());
    assert!(linalg::qr(&a, "economic", true).is_err());
}

fn transpose(values: &[f64], rows: usize, columns: usize) -> Vec<f64> {
    let mut out = vec![0.0; rows * columns];
    for row in 0..rows {
        for column in 0..columns {
            out[column * rows + row] = values[row * columns + column];
        }
    }
    out
}
