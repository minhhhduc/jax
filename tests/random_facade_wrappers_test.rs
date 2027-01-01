use jax::_src::core::{CoreIrError, CoreIrValue};
use jax::_src::dtypes::DType;
use jax::_src::numpy::lax_numpy::asarray;
use jax::random::*;

#[test]
fn prng_key_and_all_wrapped_samplers_accept_array_and_core_value() {
    let k = PRNGKey(42);
    assert_eq!(k.shape(), &[2]);
    assert_eq!(key_data(&k).shape(), &[2]);
    assert_eq!(wrap_key_data(&k).shape(), &[2]);

    let seed_arr = jax::numpy::array([0_i32, 1]);
    assert_eq!(random_seed(&seed_arr).shape(), &[2, 2]);
    assert_eq!(random_bits(&k, 32, &[4]).shape(), &[4]);

    let alpha = jax::numpy::array([2.0_f32, 3.0]);
    assert_eq!(beta(&k, 2.0, 5.0, &[4], DType::Float32).shape(), &[4]);
    assert_eq!(gamma(&k, &alpha, &[2, 2], DType::Float32).shape(), &[2, 2]);
    assert_eq!(
        loggamma(&k, &alpha, &[2, 2], DType::Float32).shape(),
        &[2, 2]
    );
    assert_eq!(poisson(&k, 3.0, &[4], DType::Int32).shape(), &[4]);
    assert_eq!(chisquare(&k, 4.0, &[4], DType::Float32).shape(), &[4]);
    assert_eq!(t(&k, 5.0, &[4], DType::Float32).shape(), &[4]);
    assert_eq!(maxwell(&k, &[4], DType::Float32).shape(), &[4]);
    assert_eq!(dirichlet(&k, &alpha, &[3], DType::Float32).shape(), &[3, 2]);

    let mean = jax::numpy::array([0.0_f32, 1.0]);
    let cov = jax::numpy::array([[1.0_f32, 0.0], [0.0, 1.0]]);
    assert_eq!(
        multivariate_normal(&k, &mean, &cov, Some(&[4]), DType::Float32, "cholesky").shape(),
        &[4, 2]
    );

    let pop = jax::numpy::array([10.0_f32, 20.0, 30.0]);
    assert_eq!(choice(&k, None, 5, &[4], true, None, "low").shape(), &[4]);
    assert_eq!(
        choice(&k, Some(&pop), 3, &[4], true, None, "low").shape(),
        &[4]
    );

    let b1 = bits(&k, &[4], DType::Uint32, None);
    assert_eq!(b1.len(), 1);
    assert_eq!(b1[0].shape(), &[4]);
    let b2 = bits(&k, &[4], DType::Uint32, Some(2));
    assert_eq!(b2.len(), 2);
    assert_eq!(b2[1].shape(), &[4]);

    // Backwards-compatibility with &CoreIrValue
    let kc: CoreIrValue =
        asarray(ndarray::Array1::<u32>::from_vec(vec![0, 42]).into_dyn()).unwrap();
    let alpha = asarray(ndarray::array![2.0_f32, 3.0].into_dyn()).unwrap();
    for result in [
        gamma(&kc, &alpha, &[4], DType::Float32),
        loggamma(&kc, &alpha, &[4], DType::Float32),
    ] {
        let CoreIrError::Source(error) = result.unwrap_err() else {
            panic!("expected a source error")
        };
        assert_eq!(error.class(), jax::_src::core::SourceErrorClass::ValueError);
        assert_eq!(
            error.message,
            "Incompatible shapes for broadcasting: shapes=[(4,), (2,)]"
        );
    }
    let bc: Result<Vec<CoreIrValue>, CoreIrError> = bits(&kc, &[3], DType::Uint32, Some(2));
    assert_eq!(bc.unwrap().len(), 2);
    let cc: Result<CoreIrValue, CoreIrError> = choice(&kc, None, 5, &[3], true, None, "low");
    assert!(cc.is_ok());
}

#[test]
fn audit_wrappers_and_all_new_distributions_work_for_array_and_core() {
    let k = key(123);

    // Audit A+B: clone & keys_shape
    let k_cloned = clone(&k);
    assert_eq!(k_cloned.shape(), &[2]);
    assert_eq!(keys_shape(&k), Vec::<usize>::new());
    let k_split = split(&k, &[3, 4]);
    assert_eq!(keys_shape(&k_split), vec![3, 4]);

    // categorical
    let logits = jax::numpy::array([-1e9_f32, 0.0, -1e9]);
    let cats = categorical(&k, &logits, -1, Some(&[8]));
    assert_eq!(cats.shape(), &[8]);
    assert!(cats.to_host::<i32>().unwrap().iter().all(|&c| c == 1));

    // weibull_min
    let wb = weibull_min(&k, 2.0, 1.5, &[16], DType::Float32);
    assert_eq!(wb.shape(), &[16]);
    assert!(
        wb.to_host::<f32>()
            .unwrap()
            .iter()
            .all(|&v| v >= 0.0 && v.is_finite())
    );

    // rayleigh
    let ray = rayleigh(&k, 2.5, &[16], DType::Float32);
    assert_eq!(ray.shape(), &[16]);
    assert!(
        ray.to_host::<f32>()
            .unwrap()
            .iter()
            .all(|&v| v >= 0.0 && v.is_finite())
    );

    // lognormal
    let ln = lognormal(&k, 0.5, &[16], DType::Float32);
    assert_eq!(ln.shape(), &[16]);
    assert!(
        ln.to_host::<f32>()
            .unwrap()
            .iter()
            .all(|&v| v > 0.0 && v.is_finite())
    );

    // geometric
    let geo = geometric(&k, 0.3, &[16], DType::Int32);
    assert_eq!(geo.shape(), &[16]);
    assert!(geo.to_host::<i32>().unwrap().iter().all(|&v| v >= 1));
    let geo1 = geometric(&k, 1.0, &[4], DType::Int32);
    assert_eq!(
        geo1.to_host::<i32>()
            .unwrap()
            .into_iter()
            .collect::<Vec<_>>(),
        vec![1, 1, 1, 1]
    );

    // binomial (both BINV small np and BTRS large np)
    let bin_small = binomial(&k, 10.0, 0.3, &[16], DType::Float32);
    assert_eq!(bin_small.shape(), &[16]);
    assert!(
        bin_small
            .to_host::<f32>()
            .unwrap()
            .iter()
            .all(|&v| (0.0..=10.0).contains(&v))
    );
    let bin_large = binomial(&k, 100.0, 0.4, &[16], DType::Float32);
    assert_eq!(bin_large.shape(), &[16]);
    assert!(
        bin_large
            .to_host::<f32>()
            .unwrap()
            .iter()
            .all(|&v| (0.0..=100.0).contains(&v))
    );

    // multinomial (row sums == n)
    let probs = jax::numpy::array([0.2_f32, 0.5, 0.3]);
    let mult = multinomial(&k, 25, &probs, Some(&[6]), DType::Int32);
    assert_eq!(mult.shape(), &[6, 3]);
    let mult_vals = mult
        .to_host::<i32>()
        .unwrap()
        .into_iter()
        .collect::<Vec<_>>();
    for row in mult_vals.chunks(3) {
        assert_eq!(row.iter().sum::<i32>(), 25);
        assert!(row.iter().all(|&c| c >= 0));
    }

    // orthogonal (Q^T @ Q == I)
    let q = orthogonal(&k, 4, &[2], DType::Float32);
    assert_eq!(q.shape(), &[2, 4, 4]);
    let q2 = orthogonal(&k, 3, &[], DType::Float32);
    let qtq = jax::numpy::linalg::matmul(&jax::numpy::linalg::matrix_transpose(&q2), &q2)
        .to_host::<f32>()
        .unwrap()
        .into_iter()
        .collect::<Vec<_>>();
    for r in 0..3 {
        for c in 0..3 {
            let expected = if r == c { 1.0 } else { 0.0 };
            assert!((qtq[r * 3 + c] - expected).abs() < 1e-4);
        }
    }

    // ball (L2 and L1 norms <= 1.0)
    let b2 = ball(&k, 3, 2.0, &[16], DType::Float32);
    assert_eq!(b2.shape(), &[16, 3]);
    for pt in b2
        .to_host::<f32>()
        .unwrap()
        .into_iter()
        .collect::<Vec<_>>()
        .chunks(3)
    {
        let norm = (pt[0] * pt[0] + pt[1] * pt[1] + pt[2] * pt[2]).sqrt();
        assert!(norm <= 1.0 + 1e-5);
    }
    let b1 = ball(&k, 3, 1.0, &[16], DType::Float32);
    assert_eq!(b1.shape(), &[16, 3]);
    for pt in b1
        .to_host::<f32>()
        .unwrap()
        .into_iter()
        .collect::<Vec<_>>()
        .chunks(3)
    {
        let norm = pt[0].abs() + pt[1].abs() + pt[2].abs();
        assert!(norm <= 1.0 + 1e-5);
    }

    // Higher-ranked fn-pointer &CoreIrValue backwards compatibility
    let kc: CoreIrValue =
        asarray(ndarray::Array1::<u32>::from_vec(vec![0, 123]).into_dyn()).unwrap();
    let clone_fn: fn(&CoreIrValue) -> Result<CoreIrValue, CoreIrError> = clone;
    assert!(clone_fn(&kc).is_ok());
    let ks_fn: fn(&CoreIrValue) -> Result<Vec<usize>, CoreIrError> = keys_shape;
    assert_eq!(ks_fn(&kc).unwrap(), Vec::<usize>::new());
    let wb_fn: fn(&CoreIrValue, f64, f64, &[usize], DType) -> Result<CoreIrValue, CoreIrError> =
        weibull_min;
    assert!(wb_fn(&kc, 1.0, 2.0, &[4], DType::Float32).is_ok());
    let ray_fn: fn(&CoreIrValue, f64, &[usize], DType) -> Result<CoreIrValue, CoreIrError> =
        rayleigh;
    assert!(ray_fn(&kc, 1.0, &[4], DType::Float32).is_ok());
    let ln_fn: fn(&CoreIrValue, f64, &[usize], DType) -> Result<CoreIrValue, CoreIrError> =
        lognormal;
    assert!(ln_fn(&kc, 1.0, &[4], DType::Float32).is_ok());
    let geo_fn: fn(&CoreIrValue, f64, &[usize], DType) -> Result<CoreIrValue, CoreIrError> =
        geometric;
    assert!(geo_fn(&kc, 0.5, &[4], DType::Int32).is_ok());
    let bin_fn: fn(&CoreIrValue, f64, f64, &[usize], DType) -> Result<CoreIrValue, CoreIrError> =
        binomial;
    assert!(bin_fn(&kc, 5.0, 0.5, &[4], DType::Float32).is_ok());
    let error = bin_fn(&kc, 5.0, 0.5, &[4], DType::Int32).unwrap_err();
    let CoreIrError::Source(error) = error else {
        panic!("{error:?}")
    };
    assert_eq!(error.class(), jax::_src::core::SourceErrorClass::ValueError);
    assert_eq!(
        error.message,
        "dtype argument to `binomial` must be a float dtype, got int32"
    );
    let orth_fn: fn(&CoreIrValue, usize, &[usize], DType) -> Result<CoreIrValue, CoreIrError> =
        orthogonal;
    assert!(orth_fn(&kc, 3, &[], DType::Float32).is_ok());
    let ball_fn: fn(&CoreIrValue, usize, f64, &[usize], DType) -> Result<CoreIrValue, CoreIrError> =
        ball;
    assert!(ball_fn(&kc, 3, 2.0, &[4], DType::Float32).is_ok());
    let cat_fn: fn(
        &CoreIrValue,
        &CoreIrValue,
        isize,
        Option<&[usize]>,
    ) -> Result<CoreIrValue, CoreIrError> = categorical;
    let logits_core: CoreIrValue =
        asarray(ndarray::Array1::<f32>::from_vec(vec![0.0, 1.0, 2.0]).into_dyn()).unwrap();
    assert!(cat_fn(&kc, &logits_core, -1, Some(&[4])).is_ok());
    let mult_fn: fn(
        &CoreIrValue,
        i64,
        &CoreIrValue,
        Option<&[usize]>,
        DType,
    ) -> Result<CoreIrValue, CoreIrError> = multinomial;
    let p_core: CoreIrValue =
        asarray(ndarray::Array1::<f32>::from_vec(vec![0.2, 0.3, 0.5]).into_dyn()).unwrap();
    assert!(mult_fn(&kc, 10, &p_core, Some(&[3]), DType::Int32).is_ok());
}
