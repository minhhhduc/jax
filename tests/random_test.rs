use std::any::Any;
use std::sync::Arc;

use jax::_src::core::{CoreIrError, CoreIrValue, SourceErrorClass};
use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
use jax::random::threefry2x32 as fry;

fn u32_data(value: &CoreIrValue) -> Vec<u32> {
    let host = (&**value as &dyn Any)
        .downcast_ref::<NdArrayValue>()
        .expect("expected NdArrayValue");
    match host.storage() {
        NdArrayStorage::U32(values) => values.clone(),
        other => panic!("expected u32 storage, got {other:?}"),
    }
}

fn shape_of(value: &CoreIrValue) -> Vec<usize> {
    let host = (&**value as &dyn Any)
        .downcast_ref::<NdArrayValue>()
        .expect("expected NdArrayValue");
    host.shape().to_vec()
}

fn key(seed: i32) -> CoreIrValue {
    jax::random::random_seed(
        &(Arc::new(NdArrayValue::from_vec_i32(vec![seed]).reshape(&[]).unwrap()) as CoreIrValue),
    )
    .unwrap()
}

#[test]
fn threefry_kernel_matches_random123_known_answers() {
    // KATs from jax/tests/random_test.py::testThreefry2x32.
    assert_eq!(
        fry::hash_pair(0, 0, &[0], &[0]),
        (vec![0x6b20_0159], vec![0x99ba_4efe])
    );
    let max = u32::MAX;
    assert_eq!(
        fry::hash_pair(max, max, &[max], &[max]),
        (vec![0x1cb9_96fc], vec![0xbb00_2be7])
    );
    assert_eq!(
        fry::hash_pair(0x1319_8a2e, 0x0370_7344, &[0x243f_6a88], &[0x85a3_08d3]),
        (vec![0xc492_3a9c], vec![0x483d_f7a0])
    );
}

#[test]
fn random_seed_lays_out_keys_as_seed_plus_trailing_pair() {
    let seeded =
        jax::random::random_seed(&(Arc::new(NdArrayValue::from_vec_i32(vec![0, 5])) as CoreIrValue))
            .unwrap();
    assert_eq!(shape_of(&seeded), vec![2, 2]);
    assert_eq!(u32_data(&seeded), vec![0, 0, 0, 5]);
    assert_eq!(jax::random::keys_shape(&seeded).unwrap(), vec![2]);
    assert_eq!(jax::random::key_shape(), &[2]);

    // Large seeds are split into high/low halves.
    let large = jax::random::random_seed(
        &(Arc::new(NdArrayValue::from_vec_i64(vec![0x1_0000_0002])) as CoreIrValue),
    )
    .unwrap();
    assert_eq!(u32_data(&large), vec![1, 2]);

    // Non-integer seeds are rejected.
    let error =
        jax::random::random_seed(&(Arc::new(NdArrayValue::from_vec_f32(vec![1.5])) as CoreIrValue))
            .unwrap_err();
    match error {
        CoreIrError::Source(error) => {
            assert_eq!(error.class(), SourceErrorClass::TypeError);
            assert!(error.message().contains("PRNG key seed must be an integer"));
        }
        other => panic!("unexpected error {other:?}"),
    }
}

#[test]
fn threefry_split_matches_recorded_reference_values() {
    // jax/tests/random_test.py (JAX 0.12.1 default threefry_partitionable=True).
    let derived = jax::random::split(&key(0), &[4]).unwrap();
    assert_eq!(shape_of(&derived), vec![4, 2]);
    assert_eq!(
        u32_data(&derived),
        vec![
            1797259609, 2579123966, 928981903, 3453687069, 4146024105, 2718843009, 2467461003,
            3840466878
        ]
    );

    let folded = jax::random::fold_in(&key(0), 4).unwrap();
    assert_eq!(u32_data(&folded), vec![2285895361, 433833334]);

    // Splits are deterministic and distinct.
    let again = jax::random::split(&key(0), &[4]).unwrap();
    assert_eq!(u32_data(&derived), u32_data(&again));
    let other_seed = jax::random::split(&key(1), &[4]).unwrap();
    assert_ne!(u32_data(&derived), u32_data(&other_seed));

    // shape=() produces a single key.
    let single = jax::random::split(&key(0), &[]).unwrap();
    assert_eq!(shape_of(&single), vec![2]);
}

#[test]
fn random_bits_shapes_and_widths() {
    let k = key(0);
    let bits32 = jax::random::random_bits(&k, 32, &[3]).unwrap();
    assert_eq!(shape_of(&bits32), vec![3]);
    assert_eq!(u32_data(&bits32).len(), 3);

    let bits64 = jax::random::random_bits(&k, 64, &[2, 2]).unwrap();
    assert_eq!(shape_of(&bits64), vec![2, 2]);
    let host = (&*bits64 as &dyn Any).downcast_ref::<NdArrayValue>().unwrap();
    match host.storage() {
        NdArrayStorage::U64(values) => assert_eq!(values.len(), 4),
        other => panic!("expected u64 storage, got {other:?}"),
    }

    let bits8 = jax::random::random_bits(&k, 8, &[5]).unwrap();
    assert_eq!(shape_of(&bits8), vec![5]);

    // Partitionable threefry produces identical prefixes regardless of trailing length.
    let again = jax::random::random_bits(&k, 32, &[3]).unwrap();
    assert_eq!(u32_data(&bits32), u32_data(&again));
    assert_eq!(
        u32_data(&bits32),
        u32_data(&jax::random::random_bits(&k, 32, &[4]).unwrap())[..3]
    );

    let error = jax::random::random_bits(&k, 12, &[1]).unwrap_err();
    match error {
        CoreIrError::Source(error) => assert_eq!(error.class(), SourceErrorClass::TypeError),
        other => panic!("unexpected error {other:?}"),
    }
}

#[test]
fn invalid_keys_are_rejected() {
    let bad_shape = Arc::new(NdArrayValue::from_vec_u32(vec![1, 2, 3, 4])) as CoreIrValue;
    assert!(jax::random::split(&bad_shape, &[2]).is_err());

    let bad_dtype = Arc::new(NdArrayValue::from_vec_i32(vec![1, 2])) as CoreIrValue;
    let error = jax::random::split(&bad_dtype, &[2]).unwrap_err();
    match error {
        CoreIrError::Source(error) => assert_eq!(error.class(), SourceErrorClass::TypeError),
        other => panic!("unexpected error {other:?}"),
    }

    assert_eq!(
        jax::random::base_arr_shape_to_keys_shape(&[5, 2]),
        Some(vec![5])
    );
    assert_eq!(jax::random::base_arr_shape_to_keys_shape(&[5]), None);
}

#[test]
fn randint_matches_recorded_reference_values() {
    // JAX 0.12.1 default threefry_partitionable=True:
    // random.randint(key(0), (3, 3), 0, 8, dtype='int32').
    let values =
        jax::random::randint(&key(0), 0, 8, &[3, 3], jax::_src::dtypes::DType::Int32).unwrap();
    let host = (&*values as &dyn Any).downcast_ref::<NdArrayValue>().unwrap();
    match host.storage() {
        NdArrayStorage::I32(values) => assert_eq!(values.as_slice(), &[5_i32, 0, 0, 5, 3, 3, 0, 7, 5]),
        other => panic!("expected i32 storage, got {other:?}"),
    }

    // Degenerate span returns minval; non-power-of-two spans stay in range.
    let constant =
        jax::random::randint(&key(0), 3, 3, &[4], jax::_src::dtypes::DType::Int32).unwrap();
    let host = (&*constant as &dyn Any)
        .downcast_ref::<NdArrayValue>()
        .unwrap();
    match host.storage() {
        NdArrayStorage::I32(values) => assert_eq!(values.as_slice(), &[3_i32, 3, 3, 3]),
        other => panic!("expected i32 storage, got {other:?}"),
    }
    let bounded =
        jax::random::randint(&key(0), 0, 10, &[16], jax::_src::dtypes::DType::Int32).unwrap();
    let host = (&*bounded as &dyn Any).downcast_ref::<NdArrayValue>().unwrap();
    match host.storage() {
        NdArrayStorage::I32(values) => assert!(values.iter().all(|&v| (0..10).contains(&v))),
        other => panic!("expected i32 storage, got {other:?}"),
    }

    // Non-integer dtype is rejected.
    let error =
        jax::random::randint(&key(0), 0, 2, &[1], jax::_src::dtypes::DType::Float32).unwrap_err();
    match error {
        CoreIrError::Source(error) => assert_eq!(error.class(), SourceErrorClass::TypeError),
        other => panic!("unexpected error {other:?}"),
    }
}

#[test]
fn uniform_uses_legacy_mantissa_scaling() {
    let shape = [5usize];
    let samples =
        jax::random::uniform(&key(0), 0.0, 1.0, &shape, jax::_src::dtypes::DType::Float32).unwrap();
    let host = (&*samples as &dyn Any).downcast_ref::<NdArrayValue>().unwrap();
    let f32_values = match host.storage() {
        NdArrayStorage::F32(values) => values.clone(),
        other => panic!("expected f32 storage, got {other:?}"),
    };

    // Recompute the documented legacy transform from the raw bit stream:
    // bitcast((bits >> (32 - 23)) | 0x3f800000) - 1, clamped to [minval, max).
    let raw = jax::random::random_bits(&key(0), 32, &shape).unwrap();
    for (&raw_bits, &value) in u32_data(&raw).iter().zip(f32_values.iter()) {
        let expected = f32::from_bits((raw_bits >> 9) | 0x3f80_0000) - 1.0;
        assert!((value - f64::max(0.0, expected as f64) as f32).abs() <= 1e-7);
        assert!((0.0..1.0).contains(&value));
    }

    // Bounds are applied after scaling.
    let bounded =
        jax::random::uniform(&key(3), 5.0, 6.0, &[4], jax::_src::dtypes::DType::Float32).unwrap();
    let host = (&*bounded as &dyn Any).downcast_ref::<NdArrayValue>().unwrap();
    match host.storage() {
        NdArrayStorage::F32(values) => assert!(values.iter().all(|&v| (5.0..6.0).contains(&v))),
        other => panic!("expected f32 storage, got {other:?}"),
    }

    let error =
        jax::random::uniform(&key(0), 0.0, 1.0, &[1], jax::_src::dtypes::DType::Int32).unwrap_err();
    match error {
        CoreIrError::Source(error) => assert_eq!(error.class(), SourceErrorClass::ValueError),
        other => panic!("unexpected error {other:?}"),
    }
}

#[test]
fn uniform_scalar_preserves_empty_shape_contract() {
    let value = jax::random::uniform(
        &key(0),
        0.0,
        1.0,
        &[],
        jax::_src::dtypes::DType::Float32,
    )
    .unwrap();
    let host = (&*value as &dyn Any).downcast_ref::<NdArrayValue>().unwrap();
    assert_eq!(host.shape(), &[] as &[usize]);
    assert_eq!(host.size(), 1);
}

fn f32_values(value: &CoreIrValue) -> Vec<f32> {
    let host = (&**value as &dyn Any).downcast_ref::<NdArrayValue>().unwrap();
    match host.storage() {
        NdArrayStorage::F32(values) => values.clone(),
        other => panic!("expected f32 storage, got {other:?}"),
    }
}

fn f64_values(value: &CoreIrValue) -> Vec<f64> {
    let host = (&**value as &dyn Any).downcast_ref::<NdArrayValue>().unwrap();
    match host.storage() {
        NdArrayStorage::F64(values) => values.clone(),
        other => panic!("expected f64 storage, got {other:?}"),
    }
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

#[test]
fn transform_samplers_follow_their_uniform_inputs() {
    let dtype = jax::_src::dtypes::DType::Float64;
    let shape = [7usize];

    let exponential = jax::random::exponential(&key(1), &shape, dtype).unwrap();
    let uniforms = f64_values(&jax::random::uniform(&key(1), 0.0, 1.0, &shape, dtype).unwrap());
    for (value, uniform) in f64_values(&exponential).iter().zip(uniforms.iter()) {
        assert!((value - (-f64::ln_1p(-uniform))).abs() <= 1e-12);
        assert!(*value >= 0.0);
    }

    let logistic = jax::random::logistic(&key(1), &shape, dtype).unwrap();
    let uniforms =
        f64_values(&jax::random::uniform(&key(1), f64::MIN_POSITIVE, 1.0, &shape, dtype).unwrap());
    for (value, uniform) in f64_values(&logistic).iter().zip(uniforms.iter()) {
        assert!((value - (uniform.ln() - f64::ln_1p(-uniform))).abs() <= 1e-12);
    }

    let cauchy = jax::random::cauchy(&key(1), &shape, dtype).unwrap();
    let uniforms =
        f64_values(&jax::random::uniform(&key(1), f64::EPSILON, 1.0, &shape, dtype).unwrap());
    for (value, uniform) in f64_values(&cauchy).iter().zip(uniforms.iter()) {
        let expected = (std::f64::consts::PI * (uniform - 0.5)).tan();
        assert!((value - expected).abs() <= 1e-12);
    }

    let laplace = jax::random::laplace(&key(1), &shape, dtype).unwrap();
    let uniforms = f64_values(
        &jax::random::uniform(&key(1), -1.0 + f64::EPSILON, 1.0, &shape, dtype).unwrap(),
    );
    for (value, uniform) in f64_values(&laplace).iter().zip(uniforms.iter()) {
        let expected = uniform.signum() * f64::ln_1p(-uniform.abs());
        assert!((value - expected).abs() <= 1e-12);
    }

    let gumbel = jax::random::gumbel(&key(1), &shape, dtype, "low").unwrap();
    let uniforms =
        f64_values(&jax::random::uniform(&key(1), f64::MIN_POSITIVE, 1.0, &shape, dtype).unwrap());
    for (value, uniform) in f64_values(&gumbel).iter().zip(uniforms.iter()) {
        assert!((value - (-(-uniform.ln()).ln())).abs() <= 1e-12);
    }
    assert!(jax::random::gumbel(&key(1), &shape, dtype, "bogus").is_err());

    let pareto = jax::random::pareto(&key(1), 2.0, &shape, dtype).unwrap();
    for (value, exponential) in f64_values(&pareto)
        .iter()
        .zip(f64_values(&jax::random::exponential(&key(1), &shape, dtype).unwrap()).iter())
    {
        assert!((value - (exponential / 2.0).exp()).abs() <= 1e-9);
        assert!(*value >= 1.0);
    }
}

#[test]
fn distributional_samplers_match_their_moments() {
    let dtype = jax::_src::dtypes::DType::Float64;
    let n = 20_000usize;
    let shape = [n];

    let normals = f64_values(&jax::random::normal(&key(2), &shape, dtype).unwrap());
    assert!(
        mean(&normals).abs() < 0.05,
        "normal mean {}",
        mean(&normals)
    );
    let variance = mean(
        &normals
            .iter()
            .map(|value| value * value)
            .collect::<Vec<_>>(),
    );
    assert!((variance - 1.0).abs() < 0.08, "normal variance {variance}");

    let exponential = f64_values(&jax::random::exponential(&key(2), &shape, dtype).unwrap());
    assert!((mean(&exponential) - 1.0).abs() < 0.05);

    let laplace = f64_values(&jax::random::laplace(&key(2), &shape, dtype).unwrap());
    assert!(mean(&laplace).abs() < 0.05);
    let laplace_second = mean(
        &laplace
            .iter()
            .map(|value| value * value)
            .collect::<Vec<_>>(),
    );
    assert!((laplace_second - 2.0).abs() < 0.15);

    let gumbel = f64_values(&jax::random::gumbel(&key(2), &shape, dtype, "high").unwrap());
    assert!((mean(&gumbel) - std::f64::consts::EULER_GAMMA).abs() < 0.05);

    let maxwell = f64_values(&jax::random::maxwell(&key(2), &shape, dtype).unwrap());
    let expected = 2.0 * (2.0 / std::f64::consts::PI).sqrt();
    assert!((mean(&maxwell) - expected).abs() < 0.05);
    assert!(maxwell.iter().all(|&value| value >= 0.0));

    // Rademacher takes only +/-1, with roughly balanced signs.
    let rademacher =
        jax::random::rademacher(&key(2), &shape, jax::_src::dtypes::DType::Int32).unwrap();
    let values = {
        let host = (&*rademacher as &dyn Any)
            .downcast_ref::<NdArrayValue>()
            .unwrap();
        match host.storage() {
            NdArrayStorage::I32(values) => values.clone(),
            other => panic!("expected i32 storage, got {other:?}"),
        }
    };
    assert!(values.iter().all(|&value| value == 1 || value == -1));
    let ones = values.iter().filter(|&&value| value == 1).count() as f64;
    assert!((ones / values.len() as f64 - 0.5).abs() < 0.03);

    // Bernoulli probability is honoured.
    let bernoulli =
        jax::random::bernoulli(&key(2), 0.3, &[n], jax::_src::dtypes::DType::Float32).unwrap();
    let host = (&*bernoulli as &dyn Any)
        .downcast_ref::<NdArrayValue>()
        .unwrap();
    match host.storage() {
        NdArrayStorage::Bool(values) => {
            let hits = values.iter().filter(|&&value| value).count() as f64;
            assert!((hits / values.len() as f64 - 0.3).abs() < 0.03);
        }
        other => panic!("expected bool storage, got {other:?}"),
    }

    let _ =
        f32_values(&jax::random::normal(&key(0), &[4], jax::_src::dtypes::DType::Float32).unwrap());
}

#[test]
fn truncated_normal_stays_inside_its_bounds() {
    let dtype = jax::_src::dtypes::DType::Float64;
    let shape = [5_000usize];
    let samples = jax::random::truncated_normal(&key(0), 0.0, 2.0, &shape, dtype, "low").unwrap();
    let values = f64_values(&samples);
    assert!(values.iter().all(|&value| value > 0.0 && value < 2.0));

    // Identity with the source construction: sqrt(2) * erfinv(uniform(erf(a/sqrt2), erf(b/sqrt2))).
    let sqrt2 = std::f64::consts::SQRT_2;
    let ((a, b), uniforms) = {
        let lower = std::sync::Arc::new(jax::_src::ndarray_host::NdArrayValue::from_vec_f64(vec![
            0.0 / sqrt2,
        ])) as CoreIrValue;
        let upper = std::sync::Arc::new(jax::_src::ndarray_host::NdArrayValue::from_vec_f64(vec![
            2.0 / sqrt2,
        ])) as CoreIrValue;
        let erf_a = f64_values(&jax::scipy::special::erf(&lower).unwrap())[0];
        let erf_b = f64_values(&jax::scipy::special::erf(&upper).unwrap())[0];
        let uniforms =
            f64_values(&jax::random::uniform(&key(0), erf_a, erf_b, &shape, dtype).unwrap());
        ((erf_a, erf_b), uniforms)
    };
    let _ = (a, b);
    let inverse_input: CoreIrValue = std::sync::Arc::new(
        jax::_src::ndarray_host::NdArrayValue::from_vec_f64(uniforms.clone()),
    );
    let expected = f64_values(&jax::scipy::special::erfinv(&inverse_input).unwrap());
    for (value, inverse) in values.iter().zip(expected.iter()) {
        let clamped = (sqrt2 * inverse).clamp(0.0_f64.next_up(), 2.0_f64.next_down());
        assert!((value - clamped).abs() <= 1e-12);
    }

    // Mean of a standard normal truncated to [0, 2]:
    // (phi(0) - phi(2)) / (Phi(2) - Phi(0)) ~= 0.7228.
    assert!(
        (mean(&values) - 0.7228).abs() < 0.02,
        "mean {}",
        mean(&values)
    );

    // mode="high" is implemented in JAX 0.12.1; unsupported mode strings are rejected.
    let high = jax::random::truncated_normal(&key(0), 0.0, 1.0, &[1], dtype, "high").unwrap();
    assert!(f64_values(&high).iter().all(|&v| (0.0..=1.0).contains(&v)));
    let error = jax::random::truncated_normal(&key(0), 0.0, 1.0, &[1], dtype, "bogus").unwrap_err();
    match error {
        CoreIrError::Source(error) => {
            assert_eq!(error.class(), SourceErrorClass::ValueError)
        }
        other => panic!("unexpected error {other:?}"),
    }
}

#[test]
fn bits_streams_and_key_data_round_trip() {
    let dtype = jax::_src::dtypes::DType::Uint32;
    let shape = [3usize];
    let single = jax::random::bits(&key(0), &shape, dtype, None).unwrap();
    assert_eq!(
        u32_data(&single[0]),
        u32_data(&jax::random::random_bits(&key(0), 32, &shape).unwrap())
    );

    // For num_streams=2 (== threefry num_streams), upstream prng.py returns the two raw streams.
    let streams = jax::random::bits(&key(0), &shape, dtype, Some(2)).unwrap();
    assert_eq!(streams.len(), 2);
    assert_ne!(u32_data(&streams[0]), u32_data(&streams[1]));
    let (raw0, raw1) = jax::random::threefry2x32::raw_bits(&key(0), &shape).unwrap();
    assert_eq!(u32_data(&streams[0]), u32_data(&raw0));
    assert_eq!(u32_data(&streams[1]), u32_data(&raw1));
    let four = jax::random::bits(&key(0), &shape, dtype, Some(4)).unwrap();
    assert_eq!(four.len(), 4);
    assert!(
        four.windows(2)
            .all(|pair| u32_data(&pair[0]) != u32_data(&pair[1]))
    );

    // uint64 combines the two raw words.
    let wide = jax::random::bits(&key(0), &shape, jax::_src::dtypes::DType::Uint64, None).unwrap();
    let host = (&*wide[0] as &dyn Any).downcast_ref::<NdArrayValue>().unwrap();
    match host.storage() {
        NdArrayStorage::U64(values) => assert_eq!(values.len(), 3),
        other => panic!("expected u64 storage, got {other:?}"),
    }

    assert!(jax::random::bits(&key(0), &shape, jax::_src::dtypes::DType::Int32, None).is_err());
    assert!(jax::random::bits(&key(0), &shape, dtype, Some(3)).is_err());

    // key_data / wrap_key_data round trip and reject malformed buffers.
    let data = jax::random::key_data(&key(7)).unwrap();
    assert_eq!(u32_data(&data), vec![0, 7]);
    assert_eq!(
        u32_data(&jax::random::wrap_key_data(&data).unwrap()),
        vec![0, 7]
    );
    let malformed = Arc::new(NdArrayValue::from_vec_u32(vec![1, 2, 3])) as CoreIrValue;
    assert!(jax::random::wrap_key_data(&malformed).is_err());
}

#[test]
fn gamma_family_samplers_match_their_moments() {
    let dtype = jax::_src::dtypes::DType::Float64;
    let n = 20_000usize;
    let shape = [n];
    let alpha = |value: f64| -> CoreIrValue { Arc::new(NdArrayValue::from_vec_f64(vec![value])) };

    // Gamma(3): mean = variance = 3.
    let gammas = f64_values(&jax::random::gamma(&key(0), &alpha(3.0), &shape, dtype).unwrap());
    assert!(
        (mean(&gammas) - 3.0).abs() < 0.1,
        "gamma mean {}",
        mean(&gammas)
    );
    let variance =
        mean(&gammas.iter().map(|value| value * value).collect::<Vec<_>>()) - mean(&gammas).powi(2);
    assert!((variance - 3.0).abs() < 0.2, "gamma variance {variance}");

    // Boosted branch: Gamma(0.5) has mean 0.5 and all-positive support.
    let small = f64_values(&jax::random::gamma(&key(1), &alpha(0.5), &shape, dtype).unwrap());
    assert!(small.iter().all(|&value| value > 0.0));
    assert!(
        (mean(&small) - 0.5).abs() < 0.05,
        "gamma(0.5) mean {}",
        mean(&small)
    );

    // exp(loggamma) has the same law as gamma.
    let log_gammas =
        f64_values(&jax::random::loggamma(&key(2), &alpha(3.0), &shape, dtype).unwrap());
    let exponentiated = mean(
        &log_gammas
            .iter()
            .map(|value| value.exp())
            .collect::<Vec<_>>(),
    );
    assert!(
        (exponentiated - 3.0).abs() < 0.15,
        "exp(loggamma) mean {exponentiated}"
    );

    // Chi-square is 2 * Gamma(df / 2).
    let chi = f64_values(&jax::random::chisquare(&key(3), 4.0, &shape, dtype).unwrap());
    assert!((mean(&chi) - 4.0).abs() < 0.15, "chi2 mean {}", mean(&chi));

    // Beta(2, 5) has mean 2 / 7.
    let betas = f64_values(&jax::random::beta(&key(4), 2.0, 5.0, &shape, dtype).unwrap());
    assert!(betas.iter().all(|&value| (0.0..=1.0).contains(&value)));
    assert!(
        (mean(&betas) - 2.0 / 7.0).abs() < 0.02,
        "beta mean {}",
        mean(&betas)
    );

    // Student t with 5 degrees of freedom has variance df / (df - 2).
    let ts = f64_values(&jax::random::t(&key(5), 5.0, &shape, dtype).unwrap());
    assert!(mean(&ts).abs() < 0.05);
    let t_variance = mean(&ts.iter().map(|value| value * value).collect::<Vec<_>>());
    assert!(
        (t_variance - 5.0 / 3.0).abs() < 0.2,
        "t variance {t_variance}"
    );

    // Dirichlet rows live on the simplex and average to alpha / sum(alpha).
    let dirichlet_alpha = Arc::new(NdArrayValue::from_vec_f64(vec![2.0, 2.0, 2.0])) as CoreIrValue;
    let draws = jax::random::dirichlet(&key(6), &dirichlet_alpha, &[3_000], dtype).unwrap();
    let host = (&*draws as &dyn Any).downcast_ref::<NdArrayValue>().unwrap();
    let values = match host.storage() {
        NdArrayStorage::F64(values) => values.clone(),
        other => panic!("expected f64 storage, got {other:?}"),
    };
    assert_eq!(values.len(), 9_000);
    for row in values.chunks(3) {
        let total: f64 = row.iter().sum();
        assert!((total - 1.0).abs() < 1e-12);
        assert!(row.iter().all(|&value| value > 0.0 && value < 1.0));
    }
    for column in 0..3 {
        let column_mean = mean(
            &values
                .iter()
                .skip(column)
                .step_by(3)
                .copied()
                .collect::<Vec<_>>(),
        );
        assert!(
            (column_mean - 1.0 / 3.0).abs() < 0.02,
            "column {column} mean {column_mean}"
        );
    }

    // alpha.ndim == 0 is rejected.
    assert!(jax::random::dirichlet(&key(6), &scalar_f64(0.5), &[2], dtype).is_err());
}

fn scalar_f64(value: f64) -> CoreIrValue {
    Arc::new(NdArrayValue::scalar(jax::_src::ndarray_host::NdArrayScalar::F64(value)).unwrap())
}

#[test]
fn poisson_sampler_matches_its_moments() {
    let dtype = jax::_src::dtypes::DType::Int32;
    let n = 20_000usize;
    let values = |lam: f64, seed: i32| -> Vec<f64> {
        let drawn = jax::random::poisson(&key(seed), lam, &[n], dtype).unwrap();
        let host = (&*drawn as &dyn Any).downcast_ref::<NdArrayValue>().unwrap();
        match host.storage() {
            NdArrayStorage::I32(values) => values.iter().map(|&value| value as f64).collect(),
            other => panic!("expected i32 storage, got {other:?}"),
        }
    };

    // Knuth branch for lam < 10.
    let small = values(3.0, 0);
    assert!(small.iter().all(|&value| value >= 0.0));
    assert!(
        (mean(&small) - 3.0).abs() < 0.06,
        "poisson(3) mean {}",
        mean(&small)
    );
    let variance =
        mean(&small.iter().map(|value| value * value).collect::<Vec<_>>()) - mean(&small).powi(2);
    assert!(
        (variance - 3.0).abs() < 0.15,
        "poisson(3) variance {variance}"
    );

    // Hormann rejection branch for lam >= 10.
    let large = values(100.0, 1);
    assert!(
        (mean(&large) - 100.0).abs() < 0.5,
        "poisson(100) mean {}",
        mean(&large)
    );
    let large_variance =
        mean(&large.iter().map(|value| value * value).collect::<Vec<_>>()) - mean(&large).powi(2);
    assert!(
        (large_variance - 100.0).abs() < 1.5,
        "poisson(100) variance {large_variance}"
    );

    // lam == 0 is always zero, and non-integer dtypes are rejected.
    assert!(values(0.0, 2).iter().all(|&value| value == 0.0));
    assert!(jax::random::poisson(&key(0), 1.0, &[1], jax::_src::dtypes::DType::Float32).is_err());
}

#[test]
fn permutation_and_shuffle_preserve_multisets() {
    let values: CoreIrValue = Arc::new(NdArrayValue::from_vec_i32((0..10).collect()));
    let mut seen = std::collections::BTreeSet::new();
    for seed in 0..8 {
        let permuted = jax::random::permutation(&key(seed), &values, 0, false).unwrap();
        let host = (&*permuted as &dyn Any)
            .downcast_ref::<NdArrayValue>()
            .unwrap();
        let order = match host.storage() {
            NdArrayStorage::I32(values) => values.clone(),
            other => panic!("expected i32 storage, got {other:?}"),
        };
        let mut sorted = order.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..10).collect::<Vec<i32>>());
        seen.insert(order);
    }
    // Independent keys give different permutations (not a constant map).
    assert!(seen.len() > 1, "permutations were all identical: {seen:?}");

    // Non-independent 2-D permutation moves whole rows, keeping columns paired.
    let grid: CoreIrValue = Arc::new(
        NdArrayValue::from_vec_i32(vec![0, 1, 2, 3, 4, 5])
            .reshape(&[3, 2])
            .unwrap(),
    );
    let permuted = jax::random::permutation(&key(0), &grid, 0, false).unwrap();
    let host = (&*permuted as &dyn Any)
        .downcast_ref::<NdArrayValue>()
        .unwrap();
    assert_eq!(host.shape(), &[3, 2]);
    let flat = match host.storage() {
        NdArrayStorage::I32(values) => values.clone(),
        other => panic!("expected i32 storage, got {other:?}"),
    };
    let rows: Vec<(i32, i32)> = flat.chunks(2).map(|row| (row[0], row[1])).collect();
    let mut expected: Vec<(i32, i32)> = vec![(0, 1), (2, 3), (4, 5)];
    let mut actual = rows.clone();
    expected.sort_unstable();
    actual.sort_unstable();
    assert_eq!(actual, expected);

    // independent=true shuffles columns separately, breaking row pairing.
    let shuffled = jax::random::permutation(&key(3), &grid, 0, true).unwrap();
    let host = (&*shuffled as &dyn Any)
        .downcast_ref::<NdArrayValue>()
        .unwrap();
    let flat = match host.storage() {
        NdArrayStorage::I32(values) => values.clone(),
        other => panic!("expected i32 storage, got {other:?}"),
    };
    let mut per_column: Vec<Vec<i32>> = vec![Vec::new(), Vec::new()];
    for row in flat.chunks(2) {
        per_column[0].push(row[0]);
        per_column[1].push(row[1]);
    }
    let mut sorted_columns = per_column.clone();
    for column in &mut sorted_columns {
        column.sort_unstable();
    }
    assert_eq!(sorted_columns[0], vec![0, 2, 4]);
    assert_eq!(sorted_columns[1], vec![1, 3, 5]);
    // shuffle over a multidimensional array preserves the element multiset.
    let shuffled_flat = jax::random::shuffle(&key(4), &values, 0).unwrap();
    let host = (&*shuffled_flat as &dyn Any)
        .downcast_ref::<NdArrayValue>()
        .unwrap();
    let order = match host.storage() {
        NdArrayStorage::I32(values) => values.clone(),
        other => panic!("expected i32 storage, got {other:?}"),
    };
    let mut sorted = order;
    sorted.sort_unstable();
    assert_eq!(sorted, (0..10).collect::<Vec<i32>>());

    // Out-of-range axis is rejected.
    assert!(jax::random::permutation(&key(0), &grid, 5, false).is_err());
}

#[test]
fn choice_samples_populations_and_probabilities() {
    let draws = |result: CoreIrValue| -> Vec<i32> {
        let host = (&*result as &dyn Any).downcast_ref::<NdArrayValue>().unwrap();
        match host.storage() {
            NdArrayStorage::I32(values) => values.clone(),
            other => panic!("expected i32 storage, got {other:?}"),
        }
    };

    // a = 5 (integer population): indices in [0, 5).
    let indices = jax::random::choice(&key(0), None, 5, &[64], true, None, "low").unwrap();
    let values = draws(indices);
    assert_eq!(values.len(), 64);
    assert!(values.iter().all(|&value| (0..5).contains(&value)));

    // Every index appears for a large uniform draw.
    let many = jax::random::choice(&key(1), None, 5, &[5_000], true, None, "low").unwrap();
    let counts = draws(many);
    for candidate in 0..5 {
        assert!(counts.contains(&candidate));
    }

    // Without replacement the draws are a permutation prefix (no repeats).
    let without = jax::random::choice(&key(2), None, 6, &[6], false, None, "low").unwrap();
    let mut sorted = draws(without);
    sorted.sort_unstable();
    assert_eq!(sorted, (0..6).collect::<Vec<i32>>());

    // Population array: values come from the population and keep its dtype.
    let population: CoreIrValue = Arc::new(NdArrayValue::from_vec_f64(vec![10.0, 20.0, 30.0]));
    let picked =
        jax::random::choice(&key(3), Some(&population), 3, &[8], true, None, "low").unwrap();
    let host = (&*picked as &dyn Any).downcast_ref::<NdArrayValue>().unwrap();
    match host.storage() {
        NdArrayStorage::F64(values) => {
            assert!(
                values
                    .iter()
                    .all(|&value| [10.0, 20.0, 30.0].contains(&value))
            )
        }
        other => panic!("expected f64 storage, got {other:?}"),
    }

    // Weighted sampling with replacement follows p.
    let n = 20_000usize;
    let weighted =
        jax::random::choice(&key(4), None, 2, &[n], true, Some(&[0.1, 0.9]), "low").unwrap();
    let weighted = draws(weighted);
    let fraction = weighted.iter().filter(|&&value| value == 1).count() as f64 / n as f64;
    assert!((fraction - 0.9).abs() < 0.02, "p=0.9 frequency {fraction}");

    // Weighted sampling without replacement (Gumbel top-k): the dominant
    // probability is almost always among the draws, and draws are distinct.
    let mut dominated = 0;
    for seed in 0..200 {
        let top = jax::random::choice(
            &key(seed),
            None,
            3,
            &[2],
            false,
            Some(&[0.05, 0.9, 0.05]),
            "low",
        )
        .unwrap();
        let chosen = draws(top);
        assert_eq!(chosen.len(), 2);
        assert_ne!(chosen[0], chosen[1]);
        if chosen.contains(&1) {
            dominated += 1;
        }
    }
    assert!(dominated >= 190, "dominant index chosen {dominated}/200");

    // Validation paths.
    assert!(jax::random::choice(&key(0), None, 3, &[4], false, None, "low").is_err());
    assert!(jax::random::choice(&key(0), None, 0, &[4], true, None, "low").is_err());
    assert!(jax::random::choice(&key(0), None, 3, &[4], true, Some(&[0.5, 0.5]), "low").is_err());
}

#[test]
fn multivariate_normal_matches_covariance() {
    let dtype = jax::_src::dtypes::DType::Float64;
    let n = 20_000usize;
    let mean_vector: CoreIrValue = Arc::new(NdArrayValue::from_vec_f64(vec![0.5, -1.0]));
    let cov: CoreIrValue = Arc::new(
        NdArrayValue::from_vec_f64(vec![2.0, 0.5, 0.5, 1.0])
            .reshape(&[2, 2])
            .unwrap(),
    );
    let samples = jax::random::multivariate_normal(
        &key(0),
        &mean_vector,
        &cov,
        Some(&[n]),
        dtype,
        "cholesky",
    )
    .unwrap();
    let host = (&*samples as &dyn Any).downcast_ref::<NdArrayValue>().unwrap();
    assert_eq!(host.shape(), &[n, 2]);
    let values = match host.storage() {
        NdArrayStorage::F64(values) => values.clone(),
        other => panic!("expected f64 storage, got {other:?}"),
    };
    let first: Vec<f64> = values.iter().step_by(2).copied().collect();
    let second: Vec<f64> = values.iter().skip(1).step_by(2).copied().collect();
    assert!((mean(&first) - 0.5).abs() < 0.05);
    assert!((mean(&second) + 1.0).abs() < 0.05);
    let var_first = mean(
        &first
            .iter()
            .map(|value| (value - 0.5).powi(2))
            .collect::<Vec<_>>(),
    );
    let var_second = mean(
        &second
            .iter()
            .map(|value| (value + 1.0).powi(2))
            .collect::<Vec<_>>(),
    );
    let covariance = mean(
        &first
            .iter()
            .zip(second.iter())
            .map(|(a, b)| (a - 0.5) * (b + 1.0))
            .collect::<Vec<_>>(),
    );
    assert!((var_first - 2.0).abs() < 0.12, "var0 {var_first}");
    assert!((var_second - 1.0).abs() < 0.08, "var1 {var_second}");
    assert!((covariance - 0.5).abs() < 0.08, "cov {covariance}");

    // Default shape is the broadcast batch shape (here scalar), and a batched
    // covariance broadcasts a scalar-shaped mean over its batch axis.
    let batched_cov: CoreIrValue = Arc::new(
        NdArrayValue::from_vec_f64(vec![
            1.0, 0.0, 0.0, 1.0, //
            4.0, 0.0, 0.0, 4.0,
        ])
        .reshape(&[2, 2, 2])
        .unwrap(),
    );
    let batched = jax::random::multivariate_normal(
        &key(1),
        &mean_vector,
        &batched_cov,
        None,
        dtype,
        "cholesky",
    )
    .unwrap();
    let host = (&*batched as &dyn Any).downcast_ref::<NdArrayValue>().unwrap();
    assert_eq!(host.shape(), &[2, 2]);

    // Validation and unsupported methods.
    assert!(
        jax::random::multivariate_normal(&key(0), &scalar_f64(1.0), &cov, None, dtype, "cholesky")
            .is_err()
    );
    let bad_cov: CoreIrValue = Arc::new(
        NdArrayValue::from_vec_f64(vec![1.0, 0.0, 0.0])
            .reshape(&[3])
            .unwrap(),
    );
    assert!(
        jax::random::multivariate_normal(&key(0), &mean_vector, &bad_cov, None, dtype, "cholesky")
            .is_err()
    );
    let svd_sample =
        jax::random::multivariate_normal(&key(0), &mean_vector, &cov, Some(&[1]), dtype, "svd")
            .unwrap();
    assert_eq!(shape_of(&svd_sample), vec![1, 2]);
}

#[test]
fn philox_kernels_match_random123_known_answers() {
    use jax::random::philox::{philox2x32, philox4x32};
    // jax/tests/random_impl_test.py philox KAT vectors (10 rounds).
    assert_eq!(
        philox2x32::hash(0, &[0], &[0]),
        (vec![0xFF1D_AE59], vec![0x6CD1_0DF2])
    );
    assert_eq!(
        philox2x32::hash(0xFFFF_FFFF, &[0xFFFF_FFFF], &[0xFFFF_FFFF]),
        (vec![0x2C3F_628B], vec![0xAB4F_D7AD])
    );
    assert_eq!(
        philox2x32::hash(0x1319_8A2E, &[0x243F_6A88], &[0x85A3_08D3]),
        (vec![0xDD7C_E038], vec![0xF62A_4C12])
    );
    assert_eq!(
        philox4x32::hash(0, 0, &[0], &[0], &[0], &[0]),
        (
            vec![0x6627_E8D5],
            vec![0xE169_C58D],
            vec![0xBC57_AC4C],
            vec![0x9B00_DBD8]
        )
    );
    assert_eq!(
        philox4x32::hash(
            0xFFFF_FFFF,
            0xFFFF_FFFF,
            &[0xFFFF_FFFF],
            &[0xFFFF_FFFF],
            &[0xFFFF_FFFF],
            &[0xFFFF_FFFF]
        ),
        (
            vec![0x408F_276D],
            vec![0x41C8_3B0E],
            vec![0xA20B_C7C6],
            vec![0x6D54_51FD]
        )
    );
    assert_eq!(
        philox4x32::hash(
            0xA409_3822,
            0x299F_31D0,
            &[0x243F_6A88],
            &[0x85A3_08D3],
            &[0x1319_8A2E],
            &[0x0370_7344]
        ),
        (
            vec![0xD16C_FE09],
            vec![0x94FD_CCEB],
            vec![0x5001_E420],
            vec![0x2412_6EA1]
        )
    );
}

#[test]
fn philox_keys_split_and_bits() {
    use jax::random::philox::{philox2x32, philox4x32};

    // Seed mixes both halves through the hash.
    let seeded = philox2x32::key_value_of(philox2x32::seed(0));
    assert_eq!(u32_data(&seeded), vec![0xFF1D_AE59]);
    let seeded4 = philox4x32::key_value_of(philox4x32::seed(0));
    assert_eq!(u32_data(&seeded4), vec![0x6627_E8D5, 0xE169_C58D]);

    // Split appends the key word axis; fold_in stays a single key.
    let split2 = philox2x32::split(&seeded, &[3]).unwrap();
    assert_eq!(shape_of(&split2), vec![3, 1]);
    let split4 = philox4x32::split(&seeded4, &[3]).unwrap();
    assert_eq!(shape_of(&split4), vec![3, 2]);
    let folded = philox2x32::fold_in(&seeded, 7).unwrap();
    assert_eq!(shape_of(&folded), vec![1]);
    let folded4 = philox4x32::fold_in(&seeded4, 7).unwrap();
    assert_eq!(shape_of(&folded4), vec![2]);
    assert_ne!(
        u32_data(&folded4),
        u32_data(&philox4x32::fold_in(&seeded4, 8).unwrap())
    );

    // Random bits: 32-bit draws average around 2**31, 64-bit draws widen.
    let bits = philox2x32::random_bits(&seeded, 32, &[4_000]).unwrap();
    let values = u32_data(&bits);
    let average = values.iter().map(|&value| value as f64).sum::<f64>() / values.len() as f64;
    assert!(
        (average - 2f64.powi(31)).abs() < 3.0e7,
        "philox2x32 mean {average}"
    );
    let wide = philox4x32::random_bits(&seeded4, 64, &[8]).unwrap();
    let host = (&*wide as &dyn Any).downcast_ref::<NdArrayValue>().unwrap();
    match host.storage() {
        NdArrayStorage::U64(values) => assert_eq!(values.len(), 8),
        other => panic!("expected u64 storage, got {other:?}"),
    }

    // Invalid keys are rejected by shape.
    let bad = Arc::new(NdArrayValue::from_vec_u32(vec![1, 2])) as CoreIrValue;
    assert!(philox2x32::split(&bad, &[2]).is_err());
    let ok_for_4 = Arc::new(NdArrayValue::from_vec_u32(vec![1, 2])) as CoreIrValue;
    assert!(philox4x32::split(&ok_for_4, &[2]).is_ok());
}
