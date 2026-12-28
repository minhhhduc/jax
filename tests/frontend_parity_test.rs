//! Behavioral checks against the JAX 0.12.1 frontend, without a Python runtime.

use std::sync::Arc;

use jax::_src::api::{self, GradOptions, JitOptions};
use jax::_src::core::{CoreIrError, CoreIrValue, ShapedArray, SourceErrorClass};
use jax::_src::dtypes::DType;
use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
use jax::_src::lax::eval::value_as_ndarray_host;
use jax::experimental::array_serialization::tensorstore_impl::LimitInFlightBytes;
use jax::numpy::lax_numpy as jnp;
use jax::scipy::linalg;
use jax::{nn, random};
use num_complex::Complex32;

fn floats(shape: &[isize], values: &[f32]) -> CoreIrValue {
    Arc::new(
        NdArrayValue::from_vec_f32(values.to_vec())
            .reshape(shape)
            .unwrap(),
    )
}

fn ints(values: &[i32]) -> CoreIrValue {
    Arc::new(NdArrayValue::from_vec_i32(values.to_vec()))
}

fn host(x: &CoreIrValue) -> NdArrayValue {
    value_as_ndarray_host(x).unwrap()
}

fn complex(re: f32, im: f32) -> CoreIrValue {
    Arc::new(NdArrayValue::from_vec_c64(vec![Complex32::new(re, im)]))
}

// jax/_src/numpy/ufuncs.py promotes integer inputs before inexact operations.
macro_rules! inexact_unary {
    ($($op:ident($input:literal) => $expected:expr),+ $(,)?) => {$(
        #[test]
        fn $op() {
            let result = host(&jnp::$op(&ints(&[$input])).unwrap());
            let NdArrayStorage::F32(values) = result.storage() else {
                panic!("expected float32, got {:?}", result.storage())
            };
            assert_eq!(result.shape(), &[1]);
            assert!((values[0] - $expected).abs() <= 2e-6, "{values:?}");
        }
    )+};
}

inexact_unary!(
    sin(1) => 0.84147096, cos(1) => 0.5403023, tan(1) => 1.5574077,
    arcsin(1) => std::f32::consts::FRAC_PI_2, arccos(0) => std::f32::consts::FRAC_PI_2,
    arctan(1) => std::f32::consts::FRAC_PI_4,
    sinh(1) => 1.1752012, cosh(1) => 1.5430807, tanh(1) => 0.7615942,
    arcsinh(1) => 0.8813736, arccosh(2) => 1.316958, arctanh(0) => 0.0,
    exp(1) => std::f32::consts::E, exp2(3) => 8.0, expm1(1) => 1.7182819,
    log(2) => std::f32::consts::LN_2, log1p(1) => std::f32::consts::LN_2, log2(8) => 3.0,
    sqrt(4) => 2.0, cbrt(8) => 2.0, reciprocal(2) => 0.5,
);

#[test]
fn arctan2_promotes_integers() {
    let out = host(&jnp::arctan2(&ints(&[1]), &ints(&[1])).unwrap());
    assert!(
        matches!(out.storage(),NdArrayStorage::F32(v) if (v[0]-std::f32::consts::FRAC_PI_4).abs()<2e-6)
    );
}

#[test]
fn float_power_promotes_integers() {
    let out = host(&jnp::float_power(&ints(&[2]), &ints(&[3])).unwrap());
    assert_eq!(out.storage(), &NdArrayStorage::F32(vec![8.]));
}

#[test]
fn logical_not_converts_nonzero_to_true() {
    let out = host(&jnp::logical_not(&ints(&[-1, 0, 2])).unwrap());
    assert_eq!(out.storage(), &NdArrayStorage::Bool(vec![false, true, false]));
}

#[test]
fn logical_and_is_not_bitwise_and() {
    let out = host(&jnp::logical_and(&ints(&[2, 0]), &ints(&[1, 1])).unwrap());
    assert_eq!(out.storage(), &NdArrayStorage::Bool(vec![true, false]));
}

#[test]
fn logical_or_returns_booleans() {
    let out = host(&jnp::logical_or(&ints(&[2, 0]), &ints(&[1, 0])).unwrap());
    assert_eq!(out.storage(), &NdArrayStorage::Bool(vec![true, false]));
}

#[test]
fn signed_divmod_obeys_divisor_sign() {
    let a = ints(&[-7, 7, -7, 6]);
    let b = ints(&[3, -3, -3, -3]);
    let (q, r) = jnp::divmod(&a, &b).unwrap();
    assert_eq!(host(&q).storage(), &NdArrayStorage::I32(vec![-3, -3, 2, -2]));
    let expected = NdArrayStorage::I32(vec![2, -2, -1, 0]);
    for v in [
        r,
        jnp::remainder(&a, &b).unwrap(),
        jnp::mod_(&a, &b).unwrap(),
    ] {
        assert_eq!(host(&v).storage(), &expected);
    }
}

#[test]
fn integer_fmod_keeps_dividend_sign_and_dtype() {
    let r = jnp::fmod(&ints(&[-7, 7]), &ints(&[3, -3])).unwrap();
    assert_eq!(host(&r).storage(), &NdArrayStorage::I32(vec![-1, 1]));
}

#[test]
fn complex_nan_to_num_replaces_components_separately() {
    let r = jnp::nan_to_num(&complex(f32::NAN, 7.), 2., 3., -3.).unwrap();
    assert_eq!(
        host(&r).storage(),
        &NdArrayStorage::C64(vec![Complex32::new(2., 7.)])
    );
}

#[test]
fn complex_division_keeps_finite_component() {
    let r = jnp::true_divide(&complex(f32::INFINITY, 3.), &jnp::scalar_f32(2.)).unwrap();
    assert_eq!(
        host(&r).storage(),
        &NdArrayStorage::C64(vec![Complex32::new(f32::INFINITY, 1.5)])
    );
}

#[test]
fn real_fft_rejects_complex_input() {
    let err = jax::numpy::fft::rfft(&complex(1., 2.), None, "backward").unwrap_err();
    assert_eq!(err.source_class(), Some(SourceErrorClass::ValueError));
    assert!(
        err.to_string()
            .contains("only real valued inputs supported for rfft")
    );
}

#[test]
fn partition_checks_kth_bounds() {
    let x = ints(&[3, 1, 2]);
    for kth in [-4, 3] {
        assert!(jnp::partition(&x, kth, 0).is_err(), "{kth}");
    }
}

#[test]
fn argpartition_checks_kth_bounds() {
    let x = ints(&[3, 1, 2]);
    for kth in [-4, 3] {
        assert!(jnp::argpartition(&x, kth, 0).is_err(), "{kth}");
    }
}

#[test]
fn nan_is_not_a_member_of_itself() {
    let x = floats(&[2], &[f32::NAN, 1.]);
    for invert in [false, true] {
        assert_eq!(
            host(&jnp::isin(&x, &x, invert).unwrap()).storage(),
            &NdArrayStorage::Bool(vec![invert, !invert])
        );
    }
}

#[test]
fn intersect_excludes_nan_even_for_identical_payloads() {
    let x = floats(&[2], &[f32::NAN, 1.]);
    assert_eq!(
        host(&jnp::intersect1d(&x, &x).unwrap()).storage(),
        &NdArrayStorage::F32(vec![1.])
    );
}

#[test]
fn setdiff_keeps_nan() {
    let x = floats(&[1], &[f32::NAN]);
    let out = host(&jnp::setdiff1d(&x, &x).unwrap());
    assert!(matches!(out.storage(),NdArrayStorage::F32(v) if v.len()==1 && v[0].is_nan()));
}

#[test]
fn union_preserves_distinct_imaginary_parts() {
    let out = host(&jnp::union1d(&complex(1., 2.), &complex(1., 3.)).unwrap());
    assert_eq!(
        out.storage(),
        &NdArrayStorage::C64(vec![Complex32::new(1., 2.), Complex32::new(1., 3.)])
    );
}

#[test]
fn one_hot_compares_labels_without_truncation() {
    let out = host(&nn::one_hot(&floats(&[2], &[1.5, -0.5]), 3).unwrap());
    assert_eq!(out.shape(), &[2, 3]);
    assert_eq!(out.storage(), &NdArrayStorage::F32(vec![0.; 6]));
}

#[test]
fn log_reductions_accept_scalars() {
    for f in [nn::logsumexp, nn::logmeanexp] {
        let out = host(&f(&jnp::scalar_f32(2.)).unwrap());
        assert!(out.shape().is_empty());
        assert_eq!(out.storage(), &NdArrayStorage::F32(vec![2.]));
    }
}

#[test]
fn put_empty_indices_return_before_mode_validation() {
    let x = ints(&[1, 2]);
    let out = jnp::put(&x, &[], &ints(&[9]), "raise").unwrap();
    assert_eq!(host(&out).storage(), host(&x).storage());
}

#[test]
fn complex_quantile_family_rejects_undefined_ordering() {
    let x = complex(1., 2.);
    for result in [
        jnp::quantile(&x, 0.5, true),
        jnp::percentile(&x, 50., false),
        jnp::median(&x),
        jnp::nanmedian(&x),
    ] {
        let err = result.unwrap_err();
        assert_eq!(err.source_class(), Some(SourceErrorClass::ValueError));
        assert!(err.to_string().contains(
            "quantile does not support complex input, as the operation is poorly defined."
        ));
    }
}

// jax/_src/api.py and custom_derivatives.py
fn square(args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
    Ok(vec![jnp::multiply(&args[0], &args[0])?])
}

#[test]
fn custom_jvp_overrides_ordinary_derivative() {
    let f = api::custom_jvp(square).defjvp(
        |p: &[CoreIrValue], t: &[CoreIrValue]| -> Result<_, CoreIrError> {
            Ok((
                square(p)?,
                vec![jnp::multiply(&t[0], &jnp::scalar_f32(5.))?],
            ))
        },
    );
    let (_, tangent) = api::jvp(f, &[jnp::scalar_f32(3.)], &[jnp::scalar_f32(2.)]).unwrap();
    assert_eq!(host(&tangent[0]).storage(), &NdArrayStorage::F32(vec![10.]));
}

#[test]
fn custom_vjp_overrides_ordinary_gradient() {
    let f = api::custom_vjp(square).defvjp(
        |a: &[CoreIrValue]| (square(a).unwrap(), ()),
        |(), ct: &[CoreIrValue]| vec![jnp::multiply(&ct[0], &jnp::scalar_f32(5.)).unwrap()],
    );
    let g = api::grad(f).call1(&jnp::scalar_f32(3.)).unwrap();
    assert_eq!(host(&g).storage(), &NdArrayStorage::F32(vec![5.]));
}

#[test]
fn grad_returns_auxiliary_value() {
    let f = api::grad_with_options(
        |a: &[CoreIrValue]| {
            let mut out = square(a)?;
            out.push(a[0].clone());
            Ok(out)
        },
        GradOptions::new().with_has_aux(true),
    );
    let out = f.call(&[jnp::scalar_f32(3.)]).unwrap();
    assert_eq!(out.len(), 2);
    assert_eq!(host(&out[0]).storage(), &NdArrayStorage::F32(vec![6.]));
    assert_eq!(host(&out[1]).storage(), &NdArrayStorage::F32(vec![3.]));
}

#[test]
fn grad_rejects_missing_auxiliary_value() {
    let f = api::grad_with_options(square, GradOptions::new().with_has_aux(true));
    let err = f.call(&[jnp::scalar_f32(3.)]).unwrap_err();
    assert_eq!(err.source_class(), Some(SourceErrorClass::TypeError));
}

#[test]
fn vmap_default_broadcasts_unmapped_output() {
    let f = api::vmap(|_: &[CoreIrValue]| Ok(vec![jnp::scalar_f32(7.)]));
    let out = host(&f.call1(&ints(&[1, 2, 3])).unwrap());
    assert_eq!(out.shape(), &[3]);
    assert_eq!(out.storage(), &NdArrayStorage::F32(vec![7.; 3]));
}

#[test]
fn jit_validates_static_positions() {
    let f = api::jit_with_options(square, JitOptions::new().with_static_argnums([9]));
    let err = f
        .lower(&[ShapedArray::new(vec![], DType::Float32, false)])
        .unwrap_err();
    assert_eq!(err.source_class(), Some(SourceErrorClass::ValueError));
}

#[test]
fn jit_rejects_overlapping_static_and_donated_positions() {
    let options = JitOptions::new()
        .with_static_argnums([0])
        .with_donate_argnums([0]);
    let err = api::jit_with_options(square, options)
        .lower(&[ShapedArray::new(vec![], DType::Float32, false)])
        .unwrap_err();
    assert_eq!(err.source_class(), Some(SourceErrorClass::ValueError));
}

#[test]
fn sort_lowering_distinguishes_secondary_key_from_payload() {
    let a = ShapedArray::new(vec![3.into()], DType::Float32, false);
    let lower = |keys| {
        let f = api::jit(|args: &[CoreIrValue]| jax::_src::lax::lax::sort(args, 0, true, keys));
        f.lower(&[a.clone(), a.clone()]).unwrap()
    };
    assert_ne!(lower(1), lower(2));
}

#[test]
fn switch_empty_branch_diagnostic() {
    let branches: [fn(i32) -> i32; 0] = [];
    assert_eq!(
        jax::lax::conditionals::switch(0, &branches, 1),
        Err("Empty branch sequence")
    );
}

// jax/_src/scipy/linalg.py and integrate.py
#[test]
fn lu_empty_batch() {
    let (p, l, u) = linalg::lu(&floats(&[0, 2, 2], &[])).unwrap();
    for out in [p, l, u] {
        assert_eq!(host(&out).shape(), &[0, 2, 2]);
    }
}

#[test]
fn eigh_empty_batch() {
    let (values, vectors) = linalg::eigh(&floats(&[0, 2, 2], &[]), None, true, false).unwrap();
    assert_eq!(host(&values).shape(), &[0, 2]);
    assert_eq!(host(&vectors.unwrap()).shape(), &[0, 2, 2]);
}

#[test]
fn expm_empty_batch() {
    let out = linalg::expm(&floats(&[0, 2, 2], &[])).unwrap();
    assert_eq!(host(&out).shape(), &[0, 2, 2]);
}

#[test]
fn sqrtm_rejects_batched_input_before_indexing() {
    assert!(linalg::sqrtm(&floats(&[0, 2, 2], &[])).is_err());
}

#[test]
fn sqrtm_zero_matrix() {
    let root = host(&linalg::sqrtm(&floats(&[1, 1], &[0.])).unwrap());
    assert_eq!(
        root.storage(),
        &NdArrayStorage::C64(vec![Complex32::new(0., 0.)])
    );
}

#[test]
fn sqrtm_negative_eigenvalue_has_imaginary_root() {
    let root = host(&linalg::sqrtm(&floats(&[1, 1], &[-4.])).unwrap());
    assert_eq!(
        root.storage(),
        &NdArrayStorage::C64(vec![Complex32::new(0., 2.)])
    );
}

#[test]
fn determinant_keeps_complex_part() {
    let x: CoreIrValue = Arc::new(
        NdArrayValue::from_storage(vec![1, 1], NdArrayStorage::C64(vec![Complex32::new(2., 3.)]))
            .unwrap(),
    );
    let out = host(&linalg::det(&x).unwrap());
    assert_eq!(
        out.storage(),
        &NdArrayStorage::C64(vec![Complex32::new(2., 3.)])
    );
}

#[test]
fn trapezoid_preserves_empty_outer_dimension() {
    let out = jax::scipy::integrate::trapezoid(&floats(&[0, 2], &[]), None, 1., -1).unwrap();
    assert_eq!(host(&out).shape(), &[0]);
}

// jax/_src/random/threefry2x32.py defaults to partitionable counters (0, i).
fn key_zero() -> CoreIrValue {
    Arc::new(NdArrayValue::from_vec_u32(vec![0, 0]))
}

#[test]
fn partitionable_split_uses_consecutive_counter_pairs() {
    let out = host(&random::split(&key_zero(), &[2]).unwrap());
    assert_eq!(out.shape(), &[2, 2]);
    assert_eq!(
        out.storage(),
        &NdArrayStorage::U32(vec![1797259609, 2579123966, 928981903, 3453687069])
    );
}

#[test]
fn partitionable_random_bits_combines_streams() {
    let out = host(&random::random_bits(&key_zero(), 32, &[2]).unwrap());
    assert_eq!(
        out.storage(),
        &NdArrayStorage::U32(vec![1797259609 ^ 2579123966, 928981903 ^ 3453687069])
    );
}

#[test]
fn normal_accepts_complex_dtype() {
    let out = host(&random::normal(&key_zero(), &[2], DType::Complex64).unwrap());
    assert_eq!(out.shape(), &[2]);
    assert_eq!(out.dtype(), DType::Complex64);
}

fn check_covariance_method(method: &str) {
    let mean = floats(&[1], &[2.]);
    let cov = floats(&[1, 1], &[0.]);
    let out = random::multivariate_normal(&key_zero(), &mean, &cov, None, DType::Float32, method)
        .unwrap();
    assert_eq!(host(&out).storage(), &NdArrayStorage::F32(vec![2.]));
}

#[test]
fn multivariate_normal_svd() {
    check_covariance_method("svd");
}

#[test]
fn multivariate_normal_eigh() {
    check_covariance_method("eigh");
}

#[test]
fn multivariate_normal_rejects_unknown_method() {
    let err = random::multivariate_normal(
        &key_zero(),
        &floats(&[1], &[0.]),
        &floats(&[1, 1], &[1.]),
        None,
        DType::Float32,
        "invalid",
    )
    .unwrap_err();
    assert_eq!(err.source_class(), Some(SourceErrorClass::ValueError));
}

#[test]
fn distributed_requires_resolved_coordinator_address() {
    use jax::_src::distributed;
    let result = distributed::initialize(None, 1, 0);
    distributed::shutdown();
    assert_eq!(result, Err("coordinator_address should be defined."));
}

#[test]
fn tensorstore_limit_growth_keeps_outstanding_reservations() {
    let mut limit = LimitInFlightBytes::new(10);
    limit.acquire(8).unwrap();
    // A synchronous caller must retry where Python waits for the other reader.
    assert!(limit.acquire(12).is_err());
    assert_eq!(limit.available_bytes(), 4);
    limit.release(8).unwrap();
    limit.acquire(12).unwrap();
    limit.release(12).unwrap();
    assert_eq!(limit.available_bytes(), 12);
}

#[test]
fn tensorstore_over_release_preserves_counter() {
    let mut limit = LimitInFlightBytes::new(10);
    limit.acquire(8).unwrap();
    assert!(limit.release(9).is_err());
    assert_eq!(limit.available_bytes(), 2);
}

#[test]
fn deserialize_jax_export_with_specified_sharding() {
    // jax/_src/internal_test_util/export_back_compat_test_data/export_with_specified_sharding.py, v12.
    let bytes = include_bytes!("fixtures/jax_export_sharding_v12.bin");
    let out = jax::export::ExportedEnvelope::deserialize(bytes).unwrap();
    assert_eq!(out.function_name, "f");
    assert!(out.mlir_module.starts_with(b"ML"));
}

#[test]
fn true_divide_promotes_int32() {
    let result = jnp::true_divide(&ints(&[3, -3]), &ints(&[2])).unwrap();
    assert_eq!(host(&result).storage(), &NdArrayStorage::F32(vec![1.5, -1.5]));
}

#[test]
fn integer_linspace_rounds_towards_negative_infinity() {
    let out = jnp::linspace(-1., 1., 5, true, DType::Int32).unwrap();
    assert_eq!(
        host(&out).storage(),
        &NdArrayStorage::I32(vec![-1, -1, 0, 0, 1])
    );
}

#[test]
fn log_reductions_default_to_all_dimensions() {
    let x = floats(&[2, 2], &[0.; 4]);
    for (out, expected) in [(nn::logsumexp(&x), 4.0_f32.ln()), (nn::logmeanexp(&x), 0.)] {
        let value = host(&out.unwrap());
        assert!(value.shape().is_empty());
        assert!(
            matches!(value.storage(),NdArrayStorage::F32(v) if (v[0]-expected).abs()<2e-6),
            "{value:?}"
        );
    }
}

#[test]
fn logsumexp_preserves_positive_infinity() {
    let out = nn::logsumexp(&floats(&[2], &[1., f32::INFINITY])).unwrap();
    assert_eq!(host(&out).storage(), &NdArrayStorage::F32(vec![f32::INFINITY]));
}

#[test]
fn put_distinguishes_invalid_and_unimplemented_modes() {
    let x = ints(&[1]);
    for (mode, class) in [
        ("raise", SourceErrorClass::NotImplementedError),
        ("drop", SourceErrorClass::ValueError),
    ] {
        let err = jnp::put(&x, &[0], &x, mode).unwrap_err();
        assert_eq!(err.source_class(), Some(class));
    }
}

#[test]
fn segment_max_propagates_nan() {
    let out = jax::ops::segment_max(&[1., f64::NAN], &[0, 0], 1).unwrap();
    assert!(out[0].is_nan(), "{out:?}");
}

#[test]
fn segment_min_propagates_nan() {
    let out = jax::ops::segment_min(&[f64::NAN, 1.], &[0, 0], 1).unwrap();
    assert!(out[0].is_nan(), "{out:?}");
}

#[test]
fn full_svd_preserves_full_left_basis() {
    let (u, s, vt) = linalg::svd(&floats(&[2, 1], &[3., 4.]), true, true).unwrap();
    assert_eq!(host(&u.unwrap()).shape(), &[2, 2]);
    assert_eq!(host(&s).shape(), &[1]);
    assert_eq!(host(&vt.unwrap()).shape(), &[1, 1]);
}

#[test]
fn pivoted_qr_moves_largest_column_first() {
    let (_, r) = linalg::qr(&floats(&[2, 2], &[1., 0., 0., 4.]), "economic", true).unwrap();
    let r = host(&r);
    assert!(matches!(r.storage(),NdArrayStorage::F32(v) if (v[0].abs()-4.).abs()<1e-6));
}

#[test]
fn cache_key_includes_module_name_and_full_digest() {
    let key = jax::_src::cache_key::compute_cache_key("module @square {}", "cpu", "");
    let digest = key.strip_prefix("square-").expect("missing module name");
    assert_eq!(digest.len(), 64);
    assert!(digest.bytes().all(|b| b.is_ascii_hexdigit()));
}

#[test]
fn stax_batch_norm_preserves_parameter_selection() {
    use jax::example_libraries::stax::BatchNorm;
    let plain = BatchNorm(&[0], 1e-5, false, false).unwrap();
    assert_ne!(plain, BatchNorm(&[0], 1e-5, true, false).unwrap());
    assert_ne!(plain, BatchNorm(&[0], 1e-5, false, true).unwrap());
}

#[test]
fn sparse_duplicate_coordinates_add() {
    let x = jax::experimental::sparse::BCOO::new(
        vec![1., 2., 4.],
        vec![[0, 1], [0, 1], [1, 0]],
        [2, 2],
    )
    .unwrap();
    assert_eq!(x.todense().unwrap(), vec![0., 3., 4., 0.]);
    assert_eq!(x.matvec(&[2., 3.]).unwrap(), vec![9., 8.]);
}

#[test]
fn nearest_resize_uses_half_pixel_centers() {
    use jax::image::{ResizeMethod, resize_1d};
    let out = resize_1d(&[1., 2., 3., 4.], 2, ResizeMethod::Nearest).unwrap();
    assert_eq!(out, vec![2., 4.]);
}

#[test]
fn call_tf_ordering_takes_precedence_over_side_effects() {
    use jax::experimental::jax2tf::{CallTfEffect, CallTfOptions, call_tf};
    for (ordered, has_side_effects, effect) in [
        (false, false, None),
        (false, true, Some(CallTfEffect::Unordered)),
        (true, false, Some(CallTfEffect::Ordered)),
        (true, true, Some(CallTfEffect::Ordered)),
    ] {
        let descriptor = call_tf(CallTfOptions {
            ordered,
            has_side_effects,
            ..Default::default()
        })
        .unwrap();
        assert_eq!(descriptor.effect, effect);
    }
}

#[test]
fn cuda_version_check_respects_platform_selection() {
    use jax::jax_plugins::cuda::should_validate_cuda;
    for (platforms, expected) in [
        (None, true),
        (Some("cpu"), false),
        (Some("cpu, gpu"), true),
        (Some("rocm"), false),
    ] {
        assert_eq!(should_validate_cuda(platforms, false), expected);
        assert!(!should_validate_cuda(platforms, true));
    }
}

#[test]
fn triton_atomic_cas_checks_dtype_before_scalar_shape() {
    use jax::_src::pallas::triton::primitives::atomic_cas_abstract_eval;
    let err = atomic_cas_abstract_eval(&[1], &[1], DType::Int32, &[1], DType::Float32).unwrap_err();
    assert_eq!(err.source_class(), Some(SourceErrorClass::ValueError));
    assert!(
        err.to_string()
            .contains("cmp and val must have identical dtypes and shapes")
    );
    let err = atomic_cas_abstract_eval(&[1], &[], DType::Int32, &[], DType::Int32).unwrap_err();
    assert!(err.to_string().contains("ref must be scalar."));
}
