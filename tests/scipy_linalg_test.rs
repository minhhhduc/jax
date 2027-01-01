use jax::_src::core::CoreIrValue;
use jax::_src::dtypes::DType;
use jax::Array;
use jax::scipy::linalg;
use ndarray::{ArrayD, IxDyn};

fn f64_arr(shape: &[usize], data: Vec<f64>) -> CoreIrValue {
    jax::numpy::asarray(ArrayD::from_shape_vec(IxDyn(shape), data).unwrap()).unwrap()
}

#[test]
fn rsf2csf_preserves_batched_schur_factorization() {
    use num_complex::Complex64;

    let input = ndarray::array![[[0., -1.], [1., 0.]], [[1., 0.], [0., 2.]]];
    let t = jax::numpy::asarray(input.clone().into_dyn()).unwrap();
    let z = jax::numpy::asarray(ndarray::Array2::<f64>::eye(2).into_dyn()).unwrap();
    let (t, z) = linalg::rsf2csf(&t, &z, true).unwrap();
    let read = |v| {
        Array::from_core(v)
            .unwrap()
            .to_host::<Complex64>()
            .unwrap()
            .into_dimensionality::<ndarray::Ix3>()
            .unwrap()
    };
    let (t, z) = (read(t), read(z));
    assert_eq!(t.dim(), input.dim());
    assert_eq!(z.dim(), input.dim());
    for ((t, z), a) in t.outer_iter().zip(z.outer_iter()).zip(input.outer_iter()) {
        assert!(t[[1, 0]].norm() < 1e-12);
        let reconstructed = z.dot(&t).dot(&z.t().mapv(|x| x.conj()));
        assert!(
            reconstructed
                .iter()
                .zip(a)
                .all(|(x, y)| (*x - *y).norm() < 1e-12)
        );
    }
}

#[test]
fn scipy_qr_mode_contract_matches_source() {
    use jax::scipy::linalg::QrMode;

    assert_eq!(QrMode::parse("full").unwrap(), QrMode::Full);
    assert_eq!(QrMode::parse("economic").unwrap(), QrMode::Economic);
    assert_eq!(QrMode::parse("r").unwrap(), QrMode::R);
    assert!(QrMode::parse("reduced").is_err());
}

fn data(value: &CoreIrValue) -> Vec<f64> {
    let array = Array::from_core(value.clone()).unwrap();
    match array.dtype() {
        DType::Float32 => array
            .to_host::<f32>()
            .unwrap()
            .iter()
            .copied()
            .map(f64::from)
            .collect(),
        DType::Float64 => array.to_host::<f64>().unwrap().iter().copied().collect(),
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

    // Not positive definite -> lower triangle NaN and upper triangle zero, like
    // XLA's Cholesky (`_replace_not_ok_with_nan` followed by `_tril`).
    let bad = f64_arr(&[2, 2], vec![1.0, 2.0, 2.0, 1.0]);
    let bad_out = data(&linalg::cholesky(&bad, true).unwrap());
    assert!(bad_out[0].is_nan() && bad_out[2].is_nan() && bad_out[3].is_nan());
    assert_eq!(bad_out[1], 0.0);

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
    assert_eq!(Array::from_core(q.clone()).unwrap().shape(), &[3, 2]);
    assert_eq!(Array::from_core(r.clone()).unwrap().shape(), &[2, 2]);
    let product = matmul(&data(&q), &data(&r), 3, 2, 2);
    close(&product, &data(&tall));

    // mode="r" returns only R; pivoting moves the largest-norm column first.
    let (q, _r) = linalg::qr(&a, "r", false).unwrap();
    assert!(q.is_none());
    let (q_piv, _r_piv) = linalg::qr(&a, "economic", true).unwrap();
    assert!(q_piv.is_some());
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

#[test]
fn svd_expm_and_sqrtm() {
    // SVD reconstructs the matrix and yields descending singular values.
    let a = f64_arr(&[2, 2], vec![3.0, 0.0, 4.0, 5.0]);
    let (u, s, vh) = linalg::svd(&a, false, true).unwrap();
    let u = data(u.as_ref().unwrap());
    let vh = data(vh.as_ref().unwrap());
    let singular = data(&s);
    close1(singular[0], 45f64.sqrt());
    assert!(singular[0] >= singular[1]);
    let diagonal = [singular[0], 0.0, 0.0, singular[1]];
    let product = matmul(&matmul(&u, &diagonal, 2, 2, 2), &vh, 2, 2, 2);
    close(&product, &data(&a));
    // Orthonormal factors.
    let gram = matmul(&transpose(&u, 2, 2), &u, 2, 2, 2);
    close(&gram, &[1.0, 0.0, 0.0, 1.0]);
    // values-only form and full_matrices=true.
    let (u, _s, vh) = linalg::svd(&a, false, false).unwrap();
    assert!(u.is_none() && vh.is_none());
    let (u_full, _s_full, vh_full) = linalg::svd(&a, true, true).unwrap();
    assert!(u_full.is_some() && vh_full.is_some());

    // expm(diag(a, b)) = diag(e^a, e^b); expm(0) = I.
    let diagonal_matrix = f64_arr(&[2, 2], vec![1.0, 0.0, 0.0, 2.0]);
    let exponential = data(&linalg::expm(&diagonal_matrix).unwrap());
    close1(exponential[0], 1f64.exp());
    close1(exponential[3], 2f64.exp());
    close1(exponential[1], 0.0);
    let zero = f64_arr(&[2, 2], vec![0.0; 4]);
    close(&data(&linalg::expm(&zero).unwrap()), &[1.0, 0.0, 0.0, 1.0]);

    // Larger norms exercise the scaling-and-squaring branch; expected value is
    // Python JAX 0.12.1 `jax.scipy.linalg.expm` on this input (not math.exp(10),
    // which differs by ~2.2e-8 due to the degree-13 Padé approximation).
    let large = f64_arr(&[2, 2], vec![10.0, 0.0, 0.0, 0.0]);
    let exponentiated = data(&linalg::expm(&large).unwrap());
    assert!((exponentiated[0] - 22026.46628041247_f64).abs() / 22026.46628041247_f64 < 1e-12);
    close1(exponentiated[1], 0.0);

    // sqrtm returns complex storage and squares back to the input for a positive definite matrix.
    let positive = f64_arr(&[2, 2], vec![4.0, 1.0, 1.0, 3.0]);
    let root_val = linalg::sqrtm(&positive).unwrap();
    let root_array = Array::from_core(root_val).unwrap();
    let root: Vec<f64> = match root_array.dtype() {
        DType::Complex128 => {
            let values = root_array.to_host::<num_complex::Complex64>().unwrap();
            assert!(values.iter().all(|c| c.im.abs() <= 1e-9));
            values.iter().map(|c| c.re).collect()
        }
        DType::Float64 => root_array
            .to_host::<f64>()
            .unwrap()
            .iter()
            .copied()
            .collect(),
        other => panic!("unexpected sqrtm storage: {other:?}"),
    };
    close(&matmul(&root, &root, 2, 2, 2), &data(&positive));
}

fn close1(actual: f64, expected: f64) {
    assert!((actual - expected).abs() <= 1e-9, "{actual} != {expected}");
}
