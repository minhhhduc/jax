#[path = "common/numeric.rs"]
mod numeric;

use jax::_src::core::{CoreIrError, CoreIrValue, ShapedArray};
use jax::_src::dtypes::DType;
use jax::numpy::{self as jnp, NumpyOperand};
use jax::{
    Array, GradOptions, JaxCallable, JitOptions, RematOptions, VmapOptions, block_until_ready,
    checkpoint, clear_caches, custom_jvp, custom_vjp, disable_jit, eval_shape,
    grad, grad_with_options, jit, jit_with_options, jvp, make_jaxpr, remat, remat_with_options,
    value_and_grad, value_and_grad_with_options, vjp, vmap, vmap_with_options,
};
use num_bigint::BigInt;

fn shaped(dims: &[usize], dtype: DType) -> ShapedArray {
    ShapedArray::new(
        dims.iter().map(|&d| BigInt::from(d)).collect(),
        dtype,
        false,
    )
}

fn f32_vec(val: &CoreIrValue) -> Vec<f32> {
    Array::from_core(val.clone())
        .expect("array value")
        .as_f32_vec()
        .expect("F32 array")
}

fn assert_close(actual: &[f32], expected: &[f32], tol: f32) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "length mismatch: {actual:?} vs {expected:?}"
    );
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (a - e).abs() <= tol,
            "mismatch at index {i}: actual={a}, expected={e} (tol={tol})"
        );
    }
}

#[test]
fn grad_reduces_broadcast_axes_to_the_input_shape() {
    let weights = jnp::array([1.0_f32, 2.0, 4.0]);
    let derivative = grad(move |x: &Array| {
        jnp::sum((x * &weights) + (x / &weights) + (x + &weights) + (&weights - x))
    });
    for x in [jnp::array(2.0_f32), jnp::array([2.0_f32])] {
        let g = derivative(&x);
        assert_eq!(g.shape(), x.shape());
        // sum(weights + 1 / weights + 1 - 1)
        assert_eq!(g.to_host::<f32>().unwrap(), ndarray::ArrayD::from_elem(x.shape(), 8.75));
    }
}

#[test]
fn grad_cond_uses_the_selected_branch_with_a_scalar_constant() {
    let derivative = grad(|x: &Array| {
        jax::lax::cond_array(
            jax::lax::gt(x, &jnp::array(0.0_f32)),
            |z| z * z,
            |z| z * 3.0_f32,
            x,
        )
    });
    let g = derivative(&jnp::array(-2.0_f32));
    assert_eq!(g.to_host::<f32>().unwrap(), ndarray::arr0(3.0).into_dyn());
}

#[test]
fn array_ergonomics_and_numpy_constructors() {
    let v = jnp::lax_numpy::array(ndarray::array![1.5_f32, 2.5, 3.5].into_dyn().view()).unwrap();
    assert_eq!(f32_vec(&v), vec![1.5, 2.5, 3.5]);

    let a1 = jnp::asarray([1.0_f32, 2.0, 3.0, 4.0]).unwrap();
    assert_eq!(f32_vec(&a1), vec![1.0, 2.0, 3.0, 4.0]);

    let m = jnp::asarray_with_shape([1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
    assert_eq!(Array::from_core(m.clone()).unwrap().shape(), &[2, 3]);
    assert_eq!(f32_vec(&m), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

    let s = jnp::scalar_f32(7.0).unwrap();
    assert!(Array::from_core(s.clone()).unwrap().shape().is_empty());
    assert_eq!(f32_vec(&s), vec![7.0]);

    let arr = Array::from_core(
        jnp::array_from_f32(ndarray::array![10.0_f32, 20.0, 30.0].into_dyn().view(), &[3]).unwrap(),
    )
    .unwrap();
    arr.block_until_ready().unwrap();
    block_until_ready(&arr).unwrap();
    assert_eq!(arr.as_f32_vec().unwrap(), vec![10.0, 20.0, 30.0]);
    assert_eq!(arr.shape(), &[3]);
    assert_eq!(arr.dtype(), DType::Float32);

    let int_arr = Array::from_core(
        jnp::array_from_i32(ndarray::array![1_i32, 2].into_dyn().view(), &[2]).unwrap(),
    )
    .unwrap();
    assert_eq!(int_arr.as_i32_vec().unwrap(), vec![1, 2]);
    assert!(int_arr.as_f32_vec().is_err());
}

#[test]
fn eval_shape_and_make_jaxpr_facade() {
    let out_shapes = eval_shape(
        |args| Ok(vec![jnp::matmul(&args[0], &args[1])?]),
        &[
            shaped(&[2, 3], DType::Float32),
            shaped(&[3, 5], DType::Float32),
        ],
    )
    .unwrap();
    assert_eq!(out_shapes.len(), 1);
    assert_eq!(out_shapes[0].shape(), &[BigInt::from(2), BigInt::from(5)]);
    assert_eq!(out_shapes[0].dtype(), DType::Float32);

    let jaxpr = make_jaxpr(
        |args| {
            let s = jnp::add(&args[0], &args[1])?;
            Ok(vec![jnp::multiply(&s, &args[0])?])
        },
        &[shaped(&[4], DType::Float32), shaped(&[4], DType::Float32)],
    )
    .unwrap();
    assert_eq!(jaxpr.eqns().read().unwrap().len(), 2);
}

#[test]
fn grad_and_value_and_grad_scalar_vector_multiarg_and_higher_order() {
    // f(x) = x^3 => f'(x) = 3x^2, f''(x) = 6x
    let cube = |args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
        let x2 = jnp::multiply(&args[0], &args[0])?;
        Ok(vec![jnp::multiply(&x2, &args[0])?])
    };
    let x = jnp::scalar_f32(3.0).unwrap();
    let df = grad(cube);
    assert_close(&f32_vec(&df.call1(&x).unwrap()), &[27.0], 1e-5);

    let (val, g) = value_and_grad(cube).call1(&x).unwrap();
    assert_close(&f32_vec(&val), &[27.0], 1e-5);
    assert_close(&f32_vec(&g), &[27.0], 1e-5);

    // Higher-order derivative: grad(grad(cube))(3.0) == 6 * 3.0 == 18.0
    let d2f = grad(grad(cube));
    assert_close(&f32_vec(&d2f.call1(&x).unwrap()), &[18.0], 1e-5);

    // Transcendentals: f(x) = sin(x) + exp(x) => f'(x) = cos(x) + exp(x)
    let trig = |args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
        let s = jnp::sin(&args[0])?;
        let e = jnp::exp(&args[0])?;
        Ok(vec![jnp::add(&s, &e)?])
    };
    let x0 = jnp::scalar_f32(0.5).unwrap();
    let expected = 0.5_f32.cos() + 0.5_f32.exp();
    assert_close(&f32_vec(&grad(trig).call1(&x0).unwrap()), &[expected], 1e-5);

    // Vector reduction: f(x) = sum(x * x) => grad = 2 * x
    let sum_sq = |args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
        let sq = jnp::multiply(&args[0], &args[0])?;
        Ok(vec![jax::lax::reduce_sum(&sq, &[0])?])
    };
    let xv = jnp::asarray([1.0_f32, -2.0, 3.0, 4.0]).unwrap();
    assert_close(
        &f32_vec(&grad(sum_sq).call1(&xv).unwrap()),
        &[2.0, -4.0, 6.0, 8.0],
        1e-5,
    );

    // Multi-arg with argnums = [1, 0]: f(x, y) = dot(x, y) => d/dy = x, d/dx = y
    let dot_fn = |args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
        Ok(vec![jnp::dot(&args[0], &args[1])?])
    };
    let a = jnp::asarray([1.0_f32, 2.0, 3.0]).unwrap();
    let b = jnp::asarray([4.0_f32, 5.0, 6.0]).unwrap();
    let (v, grads) = value_and_grad_with_options(dot_fn, GradOptions::new().with_argnums([1, 0]))
        .call(&[a.clone(), b.clone()])
        .unwrap();
    assert_close(&f32_vec(&v), &[32.0], 1e-5);
    assert_eq!(grads.len(), 2);
    assert_close(&f32_vec(&grads[0]), &[1.0, 2.0, 3.0], 1e-5);
    assert_close(&f32_vec(&grads[1]), &[4.0, 5.0, 6.0], 1e-5);

    // Also test grad_with_options directly (argnum = 1 => d(dot(a, b))/db == a)
    let g_b = grad_with_options(dot_fn, GradOptions::new().with_argnum(1))
        .call2(&a, &b)
        .unwrap();
    assert_close(&f32_vec(&g_b), &[1.0, 2.0, 3.0], 1e-5);

    // Non-scalar output must error cleanly (upstream TypeError contract)
    let vec_out = |args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
        Ok(vec![jnp::multiply(&args[0], &args[0])?])
    };
    let err = grad(vec_out).call1(&xv).unwrap_err();
    assert!(
        err.to_string().contains("scalar-output"),
        "unexpected error: {err}"
    );
}

#[test]
fn jvp_and_vjp_forward_and_reverse_mode() {
    let f = |args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
        let y0 = jnp::multiply(&args[0], &args[0])?;
        let y1 = jnp::sin(&args[0])?;
        Ok(vec![y0, y1])
    };
    let x = jnp::asarray([1.0_f32, 2.0]).unwrap();
    let t = jnp::asarray([3.0_f32, -1.0]).unwrap();

    let (primals_out, tangents_out) = jvp(f, &[x.clone()], &[t]).unwrap();
    assert_eq!(primals_out.len(), 2);
    assert_eq!(tangents_out.len(), 2);
    assert_close(&f32_vec(&primals_out[0]), &[1.0, 4.0], 1e-5);
    assert_close(&f32_vec(&primals_out[1]), &[1.0_f32.sin(), 2.0_f32.sin()], 1e-5);
    // d(x^2)/dx * t = [2*1*3, 2*2*(-1)] = [6, -4]
    assert_close(&f32_vec(&tangents_out[0]), &[6.0, -4.0], 1e-5);
    assert_close(
        &f32_vec(&tangents_out[1]),
        &[1.0_f32.cos() * 3.0, 2.0_f32.cos() * -1.0],
        1e-5,
    );

    // VJP pullback with cotangents [1, 1] and [1, 1]
    let (vjp_primals, pullback) = vjp(f, &[x]).unwrap();
    assert_close(&f32_vec(&vjp_primals[0]), &[1.0, 4.0], 1e-5);
    let ct0 = jnp::asarray([1.0_f32, 1.0]).unwrap();
    let ct1 = jnp::asarray([2.0_f32, 2.0]).unwrap();
    let cts = pullback.call(&[ct0, ct1]).unwrap();
    assert_eq!(cts.len(), 1);
    assert_close(
        &f32_vec(&cts[0]),
        &[2.0 + 2.0 * 1.0_f32.cos(), 4.0 + 2.0 * 2.0_f32.cos()],
        1e-5,
    );
}

#[test]
fn vmap_batching_broadcast_and_composition_with_grad() {
    // vmap over batched matrix-vector product: f(x, W) = dot(x, W) with in_axes = (0, None)
    let mv = |args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
        Ok(vec![jnp::dot(&args[0], &args[1])?])
    };
    let xs = jnp::array_from_f32(
        ndarray::array![1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0].into_dyn().view(),
        &[3, 2],
    )
    .unwrap();
    let w = jnp::asarray([10.0_f32, 100.0]).unwrap();
    let batched_mv = vmap_with_options(mv, VmapOptions::new().with_in_axes([Some(0), None]));
    let out = batched_mv.call2(&xs, &w).unwrap();
    assert_close(&f32_vec(&out), &[210.0, 430.0, 650.0], 1e-4);

    // vmap(grad(f)): per-example gradients of f(x) = sum(x * x * x) -> 3 * x^2
    let sum_cube = |args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
        let x2 = jnp::multiply(&args[0], &args[0])?;
        let x3 = jnp::multiply(&x2, &args[0])?;
        Ok(vec![jax::lax::reduce_sum(&x3, &[0])?])
    };
    let per_example = vmap(grad(sum_cube));
    let batch = jnp::array_from_f32(
        ndarray::array![1.0_f32, 2.0, 3.0, 4.0].into_dyn().view(),
        &[2, 2],
    )
    .unwrap();
    let grads = per_example.call1(&batch).unwrap();
    assert_eq!(Array::from_core(grads.clone()).unwrap().shape(), &[2, 2]);
    assert_close(&f32_vec(&grads), &[3.0, 12.0, 27.0, 48.0], 1e-4);
}

#[test]
fn jit_compositions_lower_to_stablehlo_and_respect_zero_fake_backend() {
    let sum_sq = |args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
        let sq = jnp::multiply(&args[0], &args[0])?;
        Ok(vec![jax::lax::reduce_sum(&sq, &[0])?])
    };

    // jit(grad(f)) traces and lowers to StableHLO MLIR
    let jg = jit_with_options(grad(sum_sq), JitOptions::new().with_module_name("jit_grad"));
    let mlir = jg.lower(&[shaped(&[4], DType::Float32)]).unwrap();
    assert!(mlir.contains("@jit_grad"), "{mlir}");
    assert!(mlir.contains("stablehlo.multiply"), "{mlir}");

    // jit(vmap(grad(f))) composes all 3 transforms into one StableHLO module
    // with explicitly broadcast operands (never size-1 [1, 3] vs [2, 3] mismatch).
    let jvg = jit(vmap(grad(sum_sq)));
    let mlir_vg = jvg.lower(&[shaped(&[3, 4], DType::Float32)]).unwrap();
    assert!(mlir_vg.contains("tensor<3x4xf32>"), "{mlir_vg}");
    assert!(
        !mlir_vg.contains("tensor<1x4xf32>"),
        "batched MLIR must explicitly broadcast to batch size 3, not size 1:\n{mlir_vg}"
    );

    // Scalar-const case: jit(vmap(grad(square))) on [4] broadcasts 0-D scalar cotangent 1.0 to [4].
    let square = |args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
        Ok(vec![jnp::multiply(&args[0], &args[0])?])
    };
    let jvg_sq = jit(vmap(grad(square)));
    let mlir_sq = jvg_sq.lower(&[shaped(&[4], DType::Float32)]).unwrap();
    assert!(mlir_sq.contains("tensor<4xf32>"), "{mlir_sq}");
    assert!(
        !mlir_sq.contains("tensor<1xf32>"),
        "scalar-const batched MLIR must broadcast to tensor<4xf32>:\n{mlir_sq}"
    );

    let add_one_mul = |args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
        Ok(vec![jnp::multiply(&args[0], &args[0])?])
    };
    let has_pjrt_plugin = std::env::var_os(jax::PJRT_CPU_PLUGIN_PATH_ENV)
        .filter(|value| !value.is_empty())
        .is_some()
        || std::env::var_os(jax::_src::xla_bridge::PJRT_PLUGIN_PATH_ENV)
            .filter(|value| !value.is_empty())
            .is_some();

    if !has_pjrt_plugin {
        // Without a PJRT plugin path configured, concrete transfers fail explicitly
        // before any concrete array can exist (no silent fake backend or host fallback).
        assert!(jax::default_cpu_backend().is_err());
        let host = ndarray::array![1.0_f32, 2.0].into_dyn();
        assert!(jnp::array_from_f32(host.view(), &[2]).is_err());
        assert!(jnp::try_array([1.0_f32]).is_err());
        assert!(jax::device_put_default(ndarray::array![1.0_f32].into_dyn().view()).is_err());
    } else {
        // vmap(jit(f)) composes through active trace
        let vj = vmap(jit(add_one_mul));
        let batch = jnp::array_from_f32(
            ndarray::array![1.0_f32, 2.0, 3.0, 4.0].into_dyn().view(),
            &[2, 2],
        )
        .unwrap();
        assert_close(
            &f32_vec(&vj.call1(&batch).unwrap()),
            &[1.0, 4.0, 9.0, 16.0],
            1e-5,
        );

        // disable_jit allows eager evaluation of JitFn::call_values
        let j = jit(add_one_mul);
        let x = jnp::asarray([2.0_f32, 3.0]).unwrap();
        let res = disable_jit(|| j.call_values(&[x])).unwrap();
        assert_close(&f32_vec(&res[0]), &[4.0, 9.0], 1e-5);

        // Direct facade validation on live PJRT: single-element array dtype/data
        // and explicit host->device roundtrip via `device_put_default`.
        let single = jnp::array([1.0_f32]);
        assert_eq!(single.dtype(), DType::Float32);
        assert_eq!(single.as_f32_vec().unwrap(), vec![1.0]);
        let roundtrip = jax::device_put_default(single.to_host::<f32>().unwrap().view()).unwrap();
        assert_eq!(roundtrip.dtype(), DType::Float32);
        assert_eq!(roundtrip.as_f32_vec().unwrap(), vec![1.0]);
    }
}

#[test]
fn remat_checkpoint_and_custom_derivatives_facade() {
    let f = |args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
        let s = jnp::sin(&args[0])?;
        let sq = jnp::multiply(&s, &s)?;
        Ok(vec![jax::lax::reduce_sum(&sq, &[0])?])
    };

    // make_jaxpr preserves the remat primitive in the traced Jaxpr
    let rematted = remat_with_options(f, RematOptions::new().with_prevent_cse(true));
    let jaxpr = make_jaxpr(
        |args| rematted.call_values(args),
        &[shaped(&[3], DType::Float32)],
    )
    .unwrap();
    assert!(jax::_src::dispatch::jaxpr_has_primitive_name(&jaxpr, "remat"));

    // grad(remat(f)) and grad(checkpoint(f)) match grad(f)
    let x = jnp::asarray([0.2_f32, 0.7, 1.1]).unwrap();
    let g_ref = f32_vec(&grad(f).call1(&x).unwrap());
    let g_remat = f32_vec(&grad(remat(f)).call1(&x).unwrap());
    let g_ckpt = f32_vec(&grad(checkpoint(f)).call1(&x).unwrap());
    assert_close(&g_remat, &g_ref, 1e-5);
    assert_close(&g_ckpt, &g_ref, 1e-5);

    // jit(grad(remat(f))) inlines remat and lowers cleanly to StableHLO
    let mlir = jit(grad(remat(f)))
        .lower(&[shaped(&[3], DType::Float32)])
        .unwrap();
    assert!(mlir.contains("stablehlo.cosine"), "{mlir}");

    // vmap(remat(f)) matches vmap(f)
    let batch = jnp::array_from_f32(
        ndarray::array![0.1_f32, 0.2, 0.3, 0.4, 0.5, 0.6].into_dyn().view(),
        &[2, 3],
    )
    .unwrap();
    assert_close(
        &f32_vec(&vmap(remat(f)).call1(&batch).unwrap()),
        &f32_vec(&vmap(f).call1(&batch).unwrap()),
        1e-5,
    );

    // custom_jvp / custom_vjp re-exports work & satisfy JaxCallable
    let cj = custom_jvp(|args: &[CoreIrValue]| Ok(vec![jnp::add(&args[0], &args[0])?]))
        .defjvp(|p: f32, t: f32| (2.0 * p, 2.0 * t));
    assert!(cj.has_jvp());
    assert_eq!(cj.call_jvp(3.0, 1.0).unwrap(), (6.0, 2.0));
    assert_close(
        &f32_vec(&cj.call1(&jnp::asarray([4.0_f32]).unwrap()).unwrap()),
        &[8.0],
        1e-5,
    );

    let cv = custom_vjp(
        |args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
            Ok(vec![jnp::multiply(&args[0], &args[0])?])
        },
    )
    .defvjp(|x: f32| (x * x, x), |res: f32, g: f32| 2.0 * res * g);
    assert!(cv.has_vjp());
    let (y, res) = cv.call_fwd(5.0).unwrap();
    assert_eq!(y, 25.0);
    assert_eq!(cv.call_bwd(res, 1.0).unwrap(), 10.0);
}

#[test]
fn optional_live_pjrt_cpu_jit_cache_and_compositions() {
    if std::env::var_os(jax::PJRT_CPU_PLUGIN_PATH_ENV).is_none()
        && std::env::var_os(jax::_src::xla_bridge::PJRT_PLUGIN_PATH_ENV).is_none()
    {
        return;
    }

    clear_caches();
    let f = |args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
        let s = jnp::add(&args[0], &args[1])?;
        Ok(vec![jnp::multiply(&s, &args[0])?])
    };
    let j = jit(f);
    assert_eq!(j.cache_size(), 0);

    let a = Array::from_core(
        jnp::array_from_f32(
            ndarray::array![1.0_f32, 2.0, 3.0, 4.0].into_dyn().view(),
            &[4],
        )
        .unwrap(),
    )
    .unwrap();
    let b = Array::from_core(
        jnp::array_from_f32(
            ndarray::array![10.0_f32, 20.0, 30.0, 40.0].into_dyn().view(),
            &[4],
        )
        .unwrap(),
    )
    .unwrap();
    let out1 = j.call2(&a, &b).unwrap();
    out1.block_until_ready().unwrap();
    assert_close(&out1.as_f32_vec().unwrap(), &[11.0, 44.0, 99.0, 176.0], 1e-4);
    assert_eq!(j.cache_size(), 1);

    // Same shape+dtype hits cache
    let out2 = j.call2(&b, &a).unwrap();
    assert_close(&out2.as_f32_vec().unwrap(), &[110.0, 440.0, 990.0, 1760.0], 1e-3);
    assert_eq!(j.cache_size(), 1);

    // Different shape compiles a second cached executable
    let a2 = Array::from_core(
        jnp::array_from_f32(ndarray::array![2.0_f32, 3.0].into_dyn().view(), &[2]).unwrap(),
    )
    .unwrap();
    let b2 = Array::from_core(
        jnp::array_from_f32(ndarray::array![4.0_f32, 5.0].into_dyn().view(), &[2]).unwrap(),
    )
    .unwrap();
    let out3 = j.call2(&a2, &b2).unwrap();
    assert_close(&out3.as_f32_vec().unwrap(), &[12.0, 24.0], 1e-4);
    assert_eq!(j.cache_size(), 2);

    // clear_caches invalidates all caches
    clear_caches();
    assert_eq!(j.cache_size(), 0);

    // jit(vmap(grad(sum_sq))) executes end-to-end on real PJRT CPU!
    let sum_sq = |args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
        let sq = jnp::multiply(&args[0], &args[0])?;
        Ok(vec![jax::lax::reduce_sum(&sq, &[0])?])
    };
    let jvg = jit(vmap(grad(sum_sq)));
    let batch_dev = Array::from_core(
        jnp::array_from_f32(
            ndarray::array![1.0_f32, -2.0, 3.0, 4.0, -5.0, 6.0]
                .into_dyn()
                .view(),
            &[2, 3],
        )
        .unwrap(),
    )
    .unwrap();
    let grad_out = jvg.call1(&batch_dev).unwrap();
    grad_out.block_until_ready().unwrap();
    assert_eq!(grad_out.shape(), &[2, 3]);
    assert_close(
        &grad_out.as_f32_vec().unwrap(),
        &[2.0, -4.0, 6.0, 8.0, -10.0, 12.0],
        1e-4,
    );

    // Scalar-const case on live PJRT CPU: jit(vmap(grad(square))) on [4]
    let square = |args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
        Ok(vec![jnp::multiply(&args[0], &args[0])?])
    };
    let jvg_sq = jit(vmap(grad(square)));
    let vec_dev = Array::from_core(
        jnp::array_from_f32(
            ndarray::array![1.5_f32, -2.0, 3.0, 4.5].into_dyn().view(),
            &[4],
        )
        .unwrap(),
    )
    .unwrap();
    let sq_grad_out = jvg_sq.call1(&vec_dev).unwrap();
    sq_grad_out.block_until_ready().unwrap();
    assert_eq!(sq_grad_out.shape(), &[4]);
    assert_close(&sq_grad_out.as_f32_vec().unwrap(), &[3.0, -4.0, 6.0, 9.0], 1e-4);
}

#[test]
fn grad_many_and_tree_single_pass_wrappers() {
    let w1 = jnp::array(2.0_f32);
    let b1 = jnp::array(3.0_f32);
    let w2 = jnp::array(4.0_f32);
    let b2 = jnp::array(5.0_f32);

    // f(w1, b1, w2, b2) = w1*b1 + w2*b2^2
    let (val, grads) = jax::value_and_grad_many(
        |p: &[Array]| &p[0] * &p[1] + &p[2] * &p[3] * &p[3],
        GradOptions::new().with_argnums([0, 1, 2, 3]),
    )(&[&w1, &b1, &w2, &b2]);
    assert_close(&val.as_f32_vec().unwrap(), &[106.0], 1e-4);
    assert_eq!(grads.len(), 4);
    assert_close(&grads[0].as_f32_vec().unwrap(), &[3.0], 1e-4);
    assert_close(&grads[1].as_f32_vec().unwrap(), &[2.0], 1e-4);
    assert_close(&grads[2].as_f32_vec().unwrap(), &[25.0], 1e-4);
    assert_close(&grads[3].as_f32_vec().unwrap(), &[40.0], 1e-4);

    let g_only = jax::grad_many(
        |p: &[Array]| &p[0] * &p[1] + &p[2] * &p[3] * &p[3],
        GradOptions::new().with_argnums([1, 3]),
    )(&[&w1, &b1, &w2, &b2]);
    assert_eq!(g_only.len(), 2);
    assert_close(&g_only[0].as_f32_vec().unwrap(), &[2.0], 1e-4);
    assert_close(&g_only[1].as_f32_vec().unwrap(), &[40.0], 1e-4);

    // Nested tuple ArrayTree: ((w1, b1), (w2, b2))
    let params = ((w1.clone(), b1.clone()), (w2.clone(), b2.clone()));
    let (tval, ((gw1, gb1), (gw2, gb2))) = jax::value_and_grad_tree(
        |((w1, b1), (w2, b2)): &((Array, Array), (Array, Array))| w1 * b1 + w2 * b2 * b2,
    )(&params);
    assert_close(&tval.as_f32_vec().unwrap(), &[106.0], 1e-4);
    assert_close(&gw1.as_f32_vec().unwrap(), &[3.0], 1e-4);
    assert_close(&gb1.as_f32_vec().unwrap(), &[2.0], 1e-4);
    assert_close(&gw2.as_f32_vec().unwrap(), &[25.0], 1e-4);
    assert_close(&gb2.as_f32_vec().unwrap(), &[40.0], 1e-4);

    // Vec<Array> ArrayTree
    let vec_params = vec![w1, b1, w2, b2];
    let vec_grads = jax::grad_tree(|p: &Vec<Array>| &p[0] * &p[1] + &p[2] * &p[3] * &p[3])(&vec_params);
    assert_eq!(vec_grads.len(), 4);
    assert_close(&vec_grads[0].as_f32_vec().unwrap(), &[3.0], 1e-4);
    assert_close(&vec_grads[3].as_f32_vec().unwrap(), &[40.0], 1e-4);

    // 3-, 4-, 6-tuple and Vec<Array> ArrayOutput under disable_jit
    disable_jit(|| {
        let a = jnp::array(2.0_f32);
        let (x3, y3, z3) = jit(|x: &Array| (x + 1.0, x * 2.0, x - 1.0))(&a);
        assert_close(&x3.as_f32_vec().unwrap(), &[3.0], 1e-4);
        assert_close(&y3.as_f32_vec().unwrap(), &[4.0], 1e-4);
        assert_close(&z3.as_f32_vec().unwrap(), &[1.0], 1e-4);

        let (o0, o1, o2, o3) = jit(|x: &Array| (x + 1.0, x + 2.0, x + 3.0, x + 4.0))(&a);
        assert_close(
            &[
                o0.as_f32_vec().unwrap()[0],
                o1.as_f32_vec().unwrap()[0],
                o2.as_f32_vec().unwrap()[0],
                o3.as_f32_vec().unwrap()[0],
            ],
            &[3.0, 4.0, 5.0, 6.0],
            1e-4,
        );

        let (s0, s1, s2, s3, s4, s5) =
            jit(|x: &Array| (x + 1.0, x + 2.0, x + 3.0, x + 4.0, x + 5.0, x + 6.0))(&a);
        assert_close(&s0.as_f32_vec().unwrap(), &[3.0], 1e-4);
        assert_close(&s5.as_f32_vec().unwrap(), &[8.0], 1e-4);

        let vo: Vec<Array> = jit(|x: &Array| vec![x + 1.0, x * 3.0])(&a);
        assert_eq!(vo.len(), 2);
        assert_close(&vo[0].as_f32_vec().unwrap(), &[3.0], 1e-4);
        assert_close(&vo[1].as_f32_vec().unwrap(), &[6.0], 1e-4);
        let _ = (s1, s2, s3, s4);
    });
}

#[test]
fn numpy_ndarray_ufunc_nn_and_array_readout_wrappers() {
    // Direct ndarray -> jax::Array conversion (owned, borrowed, and non-contiguous transpose view)
    let mat = ndarray::array![[1.0_f32, 2.0, 3.0], [4.0, 5.0, 6.0]];
    let a = jnp::array(&mat);
    assert_eq!(a.shape(), &[2, 3]);
    assert_close(&a.as_f32_vec().unwrap(), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 1e-6);

    let transposed = jnp::array(&mat.t());
    assert_eq!(transposed.shape(), &[3, 2]);
    assert_close(
        &transposed.as_f32_vec().unwrap(),
        &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0],
        1e-6,
    );

    let owned = jnp::array(ndarray::array![10_i32, 20, 30]);
    assert_eq!(owned.as_i32_vec().unwrap(), vec![10, 20, 30]);

    let bools = jnp::array([true, false, true]);
    assert_eq!(bools.as_bool_vec().unwrap(), vec![true, false, true]);

    // Missing ufunc Array wrappers
    let x = jnp::array([-1.5_f32, 0.0, 2.25]);
    assert_close(&jnp::square(&x).as_f32_vec().unwrap(), &[2.25, 0.0, 5.0625], 1e-5);
    assert_close(&jnp::floor(&x).as_f32_vec().unwrap(), &[-2.0, 0.0, 2.0], 1e-5);
    assert_close(&jnp::ceil(&x).as_f32_vec().unwrap(), &[-1.0, 0.0, 3.0], 1e-5);
    assert_close(&jnp::sign(&x).as_f32_vec().unwrap(), &[-1.0, 0.0, 1.0], 1e-5);
    assert_close(&jnp::tanh(&x).as_f32_vec().unwrap(), &[(-1.5_f32).tanh(), 0.0, 2.25_f32.tanh()], 1e-5);
    assert_close(&jnp::expm1(&jnp::array(0.0_f32)).as_f32_vec().unwrap(), &[0.0], 1e-6);
    assert_close(&jnp::log1p(&jnp::array(0.0_f32)).as_f32_vec().unwrap(), &[0.0], 1e-6);
    assert_close(&jnp::power(jnp::array(2.0_f32), jnp::array(3.0_f32)).as_f32_vec().unwrap(), &[8.0], 1e-5);
    assert_eq!(jnp::logical_not(&bools).as_bool_vec().unwrap(), vec![false, true, false]);
    assert_eq!(
        jnp::greater(&x, jnp::array(0.0_f32)).as_bool_vec().unwrap(),
        vec![false, false, true]
    );
    assert_eq!(
        jnp::logical_and(jnp::array([true, false]), jnp::array([true, true]))
            .as_bool_vec()
            .unwrap(),
        vec![true, false]
    );

    // jax::nn Array wrappers
    let z = jnp::array([-1.0_f32, 0.0, 2.0]);
    assert_close(&jax::nn::relu(&z).as_f32_vec().unwrap(), &[0.0, 0.0, 2.0], 1e-6);
    assert_close(&jax::nn::sigmoid(&jnp::array(0.0_f32)).as_f32_vec().unwrap(), &[0.5], 1e-6);
    assert_close(&jax::nn::tanh(&jnp::array(0.0_f32)).as_f32_vec().unwrap(), &[0.0], 1e-6);
    assert_close(&jax::nn::hard_swish(&z).as_f32_vec().unwrap(), &jax::nn::hard_silu(&z).as_f32_vec().unwrap(), 1e-6);
    let probs = jax::nn::softmax(&jnp::array([1.0_f32, 2.0, 3.0])).as_f32_vec().unwrap();
    let prob_sum: f32 = probs.iter().sum();
    assert!((prob_sum - 1.0).abs() < 1e-5);
    numeric::run_result(&format!("one_hot_{}_facade", numeric::mode()), |x, s| {
        let classes = serde_json::from_value(s["classes"].clone()).unwrap();
        jax::nn::one_hot(&Array::from_core(x.clone())?, classes).core_value()
    });

    // Exhaustive check: remaining Array readout helpers & error checks
    let f64_arr = Array::from_core(
        jnp::array_from_f64(ndarray::array![1.25_f64, -2.5].into_dyn().view(), &[2]).unwrap(),
    )
    .unwrap();
    assert_eq!(f64_arr.as_f64_vec().unwrap(), vec![1.25, -2.5]);
    assert!(f64_arr.as_i64_vec().is_err());
    let i64_arr = Array::from_core(
        jnp::array_from_i64(ndarray::array![7_i64, -9].into_dyn().view(), &[2]).unwrap(),
    )
    .unwrap();
    assert_eq!(i64_arr.as_i64_vec().unwrap(), vec![7, -9]);
    assert!(i64_arr.as_f64_vec().is_err());

    // Exhaustive check: ArrayTree fixed-size array [Array; 2]
    let arr_params = [jnp::array(3.0_f32), jnp::array(4.0_f32)];
    let (aval, agrads) = jax::value_and_grad_tree(|p: &[Array; 2]| &p[0] * &p[0] + &p[1] * 2.0)(&arr_params);
    assert_close(&aval.as_f32_vec().unwrap(), &[17.0], 1e-4);
    assert_close(&agrads[0].as_f32_vec().unwrap(), &[6.0], 1e-4);
    assert_close(&agrads[1].as_f32_vec().unwrap(), &[2.0], 1e-4);

    // Exhaustive check: remaining 29 ufunc Array + try_* wrappers
    let half = jnp::array(0.5_f32);
    let two = jnp::array(2.0_f32);
    let three = jnp::array(3.0_f32);
    let neg_half = jnp::array(-0.5_f32);
    let one = jnp::array(1.0_f32);
    assert_close(&jnp::tan(&half).as_f32_vec().unwrap(), &[0.5_f32.tan()], 1e-5);
    assert_close(&jnp::try_tan(&half).unwrap().as_f32_vec().unwrap(), &[0.5_f32.tan()], 1e-5);
    assert_close(&jnp::arcsin(&half).as_f32_vec().unwrap(), &[0.5_f32.asin()], 1e-5);
    assert_close(&jnp::arccos(&half).as_f32_vec().unwrap(), &[0.5_f32.acos()], 1e-5);
    assert_close(&jnp::arctan(&half).as_f32_vec().unwrap(), &[0.5_f32.atan()], 1e-5);
    assert_close(&jnp::arctan2(&one, &one).as_f32_vec().unwrap(), &[1.0_f32.atan2(1.0)], 1e-5);
    assert_close(&jnp::try_arctan2(&one, &one).unwrap().as_f32_vec().unwrap(), &[1.0_f32.atan2(1.0)], 1e-5);
    assert_close(&jnp::sinh(&half).as_f32_vec().unwrap(), &[0.5_f32.sinh()], 1e-5);
    assert_close(&jnp::cosh(&half).as_f32_vec().unwrap(), &[0.5_f32.cosh()], 1e-5);
    assert_close(&jnp::exp2(&three).as_f32_vec().unwrap(), &[8.0], 1e-5);
    assert_close(&jnp::log2(&jnp::array(8.0_f32)).as_f32_vec().unwrap(), &[3.0], 1e-5);
    assert_close(&jnp::cbrt(&jnp::array(27.0_f32)).as_f32_vec().unwrap(), &[3.0], 1e-5);
    assert_close(&jnp::reciprocal(&two).as_f32_vec().unwrap(), &[0.5], 1e-6);
    assert_close(&jnp::arcsinh(&half).as_f32_vec().unwrap(), &[0.5_f32.asinh()], 1e-5);
    assert_close(&jnp::arccosh(&two).as_f32_vec().unwrap(), &[2.0_f32.acosh()], 1e-5);
    assert_close(&jnp::arctanh(&half).as_f32_vec().unwrap(), &[0.5_f32.atanh()], 1e-5);
    assert_eq!(jnp::equal(&two, &two).as_bool_vec().unwrap(), vec![true]);
    assert_eq!(jnp::not_equal(&two, &three).as_bool_vec().unwrap(), vec![true]);
    assert_eq!(jnp::less(&two, &three).as_bool_vec().unwrap(), vec![true]);
    assert_eq!(jnp::less_equal(&two, &two).as_bool_vec().unwrap(), vec![true]);
    assert_eq!(jnp::greater_equal(&two, &two).as_bool_vec().unwrap(), vec![true]);
    assert_eq!(
        jnp::logical_or(jnp::array([true, false]), jnp::array([false, false]))
            .as_bool_vec()
            .unwrap(),
        vec![true, false]
    );
    assert_eq!(
        jnp::logical_xor(jnp::array([true, true]), jnp::array([true, false]))
            .as_bool_vec()
            .unwrap(),
        vec![false, true]
    );
    assert_close(&jnp::fmax(&neg_half, &half).as_f32_vec().unwrap(), &[0.5], 1e-6);
    assert_close(&jnp::fmin(&neg_half, &half).as_f32_vec().unwrap(), &[-0.5], 1e-6);
    assert_close(&jnp::floor_divide(&jnp::array(7.0_f32), &two).as_f32_vec().unwrap(), &[3.0], 1e-5);
    assert_close(&jnp::remainder(&jnp::array(7.0_f32), &three).as_f32_vec().unwrap(), &[1.0], 1e-5);
    assert_close(&jnp::fmod(&jnp::array(-7.0_f32), &three).as_f32_vec().unwrap(), &[-1.0], 1e-5);
    assert_close(&jnp::logaddexp(&jnp::array(0.0_f32), &jnp::array(0.0_f32)).as_f32_vec().unwrap(), &[2.0_f32.ln()], 1e-5);
    assert_close(&jnp::logaddexp2(&jnp::array(0.0_f32), &jnp::array(0.0_f32)).as_f32_vec().unwrap(), &[1.0], 1e-5);
    assert_close(&jnp::hypot(&three, &jnp::array(4.0_f32)).as_f32_vec().unwrap(), &[5.0], 1e-5);

    // Exhaustive check: remaining 24 jax::nn &Array wrappers
    let v = jnp::array([-1.0_f32, 0.5, 2.0]);
    assert_eq!(jax::nn::log1mexp(&jnp::array(2.0_f32.ln())).shape(), &[] as &[usize]);
    assert_eq!(jax::nn::leaky_relu(&v, 0.1).shape(), &[3]);
    assert_eq!(jax::nn::elu(&v, 1.0).shape(), &[3]);
    assert_eq!(jax::nn::celu(&v, 1.0).shape(), &[3]);
    assert_eq!(jax::nn::selu(&v).shape(), &[3]);
    assert_eq!(jax::nn::gelu(&v, false).shape(), &[3]);
    assert_eq!(jax::nn::silu(&v).shape(), &[3]);
    assert_eq!(jax::nn::swish(&v).shape(), &[3]);
    assert_eq!(jax::nn::mish(&v).shape(), &[3]);
    assert_eq!(jax::nn::softplus(&v).shape(), &[3]);
    assert_eq!(jax::nn::log_sigmoid(&v).shape(), &[3]);
    assert_eq!(jax::nn::log_softmax(&v).shape(), &[3]);
    assert_eq!(jax::nn::logsumexp(&v).shape(), &[] as &[usize]);
    assert_eq!(jax::nn::logmeanexp(&v).shape(), &[] as &[usize]);
    assert_close(&jax::nn::identity(&v).as_f32_vec().unwrap(), &[-1.0, 0.5, 2.0], 1e-6);
    assert_eq!(jax::nn::sparse_plus(&v).shape(), &[3]);
    assert_eq!(jax::nn::soft_sign(&v).shape(), &[3]);
    assert_eq!(jax::nn::sparse_sigmoid(&v).shape(), &[3]);
    assert_eq!(jax::nn::hard_tanh(&v).shape(), &[3]);
    assert_close(&jax::nn::relu6(&jnp::array([-1.0_f32, 3.0, 9.0])).as_f32_vec().unwrap(), &[0.0, 3.0, 6.0], 1e-6);
    assert_eq!(jax::nn::hard_sigmoid(&v).shape(), &[3]);
    assert_eq!(jax::nn::glu(&jnp::array([1.0_f32, 2.0, 3.0, 4.0])).shape(), &[2]);
    assert_eq!(jax::nn::standardize(&v, 1e-5).shape(), &[3]);
    assert_eq!(jax::nn::squareplus(&v, 4.0).shape(), &[3]);

    // Check jax::nn::relu works directly inside jax::value_and_grad_tree!
    let (rval, rgrad) = jax::value_and_grad_tree(|p: &Array| jnp::sum(jax::nn::relu(p)))(&z);
    assert_close(&rval.as_f32_vec().unwrap(), &[2.0], 1e-5);
    assert_close(&rgrad.as_f32_vec().unwrap(), &[0.0, 0.0, 1.0], 1e-5);
}

#[test]
fn wrapped_numpy_linalg_fft_random_scipy_and_nn_values() {
    // Numeric value assertions for jax::nn wrappers
    let v = jnp::array([-1.0_f32, 0.5, 2.0]);
    assert_close(&jax::nn::log1mexp(&jnp::array(2.0_f32.ln())).as_f32_vec().unwrap(), &[0.5_f32.ln()], 1e-5);
    assert_close(&jax::nn::leaky_relu(&v, 0.1).as_f32_vec().unwrap(), &[-0.1, 0.5, 2.0], 1e-5);
    assert_close(&jax::nn::elu(&jnp::array([0.0_f32, 2.0]), 1.0).as_f32_vec().unwrap(), &[0.0, 2.0], 1e-5);
    assert_close(&jax::nn::celu(&jnp::array([0.0_f32, 2.0]), 1.0).as_f32_vec().unwrap(), &[0.0, 2.0], 1e-5);
    assert_close(&jax::nn::selu(&jnp::array(0.0_f32)).as_f32_vec().unwrap(), &[0.0], 1e-5);
    assert_close(&jax::nn::gelu(&jnp::array(0.0_f32), false).as_f32_vec().unwrap(), &[0.0], 1e-5);
    assert_close(&jax::nn::silu(&jnp::array(0.0_f32)).as_f32_vec().unwrap(), &[0.0], 1e-5);
    assert_close(&jax::nn::swish(&jnp::array(0.0_f32)).as_f32_vec().unwrap(), &[0.0], 1e-5);
    assert_close(&jax::nn::mish(&jnp::array(0.0_f32)).as_f32_vec().unwrap(), &[0.0], 1e-5);
    assert_close(&jax::nn::softplus(&jnp::array(0.0_f32)).as_f32_vec().unwrap(), &[2.0_f32.ln()], 1e-5);
    assert_close(&jax::nn::log_sigmoid(&jnp::array(0.0_f32)).as_f32_vec().unwrap(), &[0.5_f32.ln()], 1e-5);
    let ls = jax::nn::log_softmax(&jnp::array([1.0_f32, 2.0, 3.0])).as_f32_vec().unwrap();
    let ls_sum: f32 = ls.iter().map(|x| x.exp()).sum();
    assert!((ls_sum - 1.0).abs() < 1e-5);
    assert_close(&jax::nn::logsumexp(&jnp::array([0.0_f32, 0.0])).as_f32_vec().unwrap(), &[2.0_f32.ln()], 1e-5);
    assert_close(&jax::nn::logmeanexp(&jnp::array([1.0_f32, 1.0])).as_f32_vec().unwrap(), &[1.0], 1e-5);
    assert_close(&jax::nn::sparse_plus(&jnp::array(-2.0_f32)).as_f32_vec().unwrap(), &[0.0], 1e-5);
    assert_close(&jax::nn::soft_sign(&jnp::array(1.0_f32)).as_f32_vec().unwrap(), &[0.5], 1e-5);
    assert_close(&jax::nn::sparse_sigmoid(&jnp::array(0.0_f32)).as_f32_vec().unwrap(), &[0.5], 1e-5);
    assert_close(&jax::nn::hard_tanh(&jnp::array([-2.0_f32, 0.5, 2.0])).as_f32_vec().unwrap(), &[-1.0, 0.5, 1.0], 1e-5);
    assert_close(&jax::nn::hard_sigmoid(&jnp::array(0.0_f32)).as_f32_vec().unwrap(), &[0.5], 1e-5);
    assert_close(&jax::nn::glu(&jnp::array([2.0_f32, 0.0])).as_f32_vec().unwrap(), &[1.0], 1e-5);
    let std_v = jax::nn::standardize(&jnp::array([1.0_f32, 3.0]), 0.0).as_f32_vec().unwrap();
    assert_close(&std_v, &[-1.0, 1.0], 1e-4);
    assert_close(&jax::nn::squareplus(&jnp::array(0.0_f32), 4.0).as_f32_vec().unwrap(), &[1.0], 1e-5);

    // Remaining jax::numpy shape / creation / reduction / clip / argmax / argmin
    let m = jnp::array([[1.0_f32, 2.0, 3.0], [4.0, 5.0, 6.0]]);
    assert_eq!(jnp::ravel(&m).as_f32_vec().unwrap().len(), 6);
    assert_eq!(jnp::expand_dims(&jnp::array([1.0_f32, 2.0]), 0).shape(), &[1, 2]);
    assert_eq!(jnp::squeeze(&jnp::array([[1.0_f32, 2.0]]), Some(&[0])).shape(), &[2]);
    assert_eq!(jnp::broadcast_to(&jnp::array(3.0_f32), &[2, 2]).as_f32_vec().unwrap(), vec![3.0; 4]);
    assert_eq!(jnp::astype(&jnp::array([1.0_f32, 2.0]), DType::Int32).as_i32_vec().unwrap(), vec![1, 2]);
    assert_eq!(jnp::swapaxes(&m, 0, 1).shape(), &[3, 2]);
    assert_eq!(jnp::tile(&jnp::array([1.0_f32, 2.0]), &[2]).as_f32_vec().unwrap(), vec![1.0, 2.0, 1.0, 2.0]);
    assert_eq!(jnp::atleast_1d(&jnp::array(1.0_f32)).shape(), &[1]);
    assert_eq!(jnp::atleast_2d(&jnp::array(1.0_f32)).shape(), &[1, 1]);
    assert_eq!(jnp::atleast_3d(&jnp::array(1.0_f32)).shape(), &[1, 1, 1]);
    let sq = jnp::array([[1.0_f32, 2.0], [3.0, 4.0]]);
    assert_close(&jnp::trace(&sq).as_f32_vec().unwrap(), &[5.0], 1e-6);
    assert_close(&jnp::diag(&sq, 0).as_f32_vec().unwrap(), &[1.0, 4.0], 1e-6);
    assert_close(&jnp::diagflat(&jnp::array([1.0_f32, 2.0]), 0).as_f32_vec().unwrap(), &[1.0, 0.0, 0.0, 2.0], 1e-6);
    assert_close(&jnp::triu(&sq, 0).as_f32_vec().unwrap(), &[1.0, 2.0, 0.0, 4.0], 1e-6);
    assert_close(&jnp::tril(&sq, 0).as_f32_vec().unwrap(), &[1.0, 0.0, 3.0, 4.0], 1e-6);
    assert_close(&jnp::flipud(&sq).as_f32_vec().unwrap(), &[3.0, 4.0, 1.0, 2.0], 1e-6);
    assert_close(&jnp::fliplr(&sq).as_f32_vec().unwrap(), &[2.0, 1.0, 4.0, 3.0], 1e-6);
    assert_close(&jnp::matrix_transpose(&sq).as_f32_vec().unwrap(), &[1.0, 3.0, 2.0, 4.0], 1e-6);
    assert_close(&jnp::zeros_like(&sq, None).as_f32_vec().unwrap(), &[0.0; 4], 1e-6);
    assert_close(&jnp::ones_like(&sq, None).as_f32_vec().unwrap(), &[1.0; 4], 1e-6);
    assert_close(
        &jnp::full_like(&sq, 7.0_f32).as_f32_vec().unwrap(),
        &[7.0; 4],
        1e-6,
    );
    assert_close(
        &jnp::full_array(&[2, 2], 9.0_f32).as_f32_vec().unwrap(),
        &[9.0; 4],
        1e-6,
    );
    assert_close(&jnp::eye_array(2, DType::Float32).as_f32_vec().unwrap(), &[1.0, 0.0, 0.0, 1.0], 1e-6);
    assert_close(&jnp::concat(&[&jnp::array([1.0_f32, 2.0]), &jnp::array([3.0_f32])], 0).as_f32_vec().unwrap(), &[1.0, 2.0, 3.0], 1e-6);
    assert_eq!(jnp::stack_arrays(&[&jnp::array([1.0_f32, 2.0]), &jnp::array([3.0_f32, 4.0])], 0).shape(), &[2, 2]);
    let lo = jnp::array(0.0_f32);
    let hi = jnp::array(5.0_f32);
    assert_close(&jnp::clip(&jnp::array([-2.0_f32, 3.0, 9.0]), Some(&lo), Some(&hi)).as_f32_vec().unwrap(), &[0.0, 3.0, 5.0], 1e-6);
    assert_close(&jnp::sum_axis(&m, Some(&[1]), false).as_f32_vec().unwrap(), &[6.0, 15.0], 1e-5);
    assert_close(&jnp::mean_axis(&m, Some(&[0]), false).as_f32_vec().unwrap(), &[2.5, 3.5, 4.5], 1e-5);
    assert_close(&jnp::prod(&jnp::array([2.0_f32, 3.0, 4.0]), None, false).as_f32_vec().unwrap(), &[24.0], 1e-5);
    assert_close(&jnp::max(&m, None, false).as_f32_vec().unwrap(), &[6.0], 1e-5);
    assert_close(&jnp::min(&m, None, false).as_f32_vec().unwrap(), &[1.0], 1e-5);
    assert_eq!(jnp::any(&jnp::array([false, true]), None, false).as_bool_vec().unwrap(), vec![true]);
    assert_eq!(jnp::all(&jnp::array([true, false]), None, false).as_bool_vec().unwrap(), vec![false]);
    assert_close(&jnp::var(&jnp::array([1.0_f32, 3.0]), None, 0.0, false).as_f32_vec().unwrap(), &[1.0], 1e-5);
    assert_close(&jnp::std(&jnp::array([1.0_f32, 3.0]), None, 0.0, false).as_f32_vec().unwrap(), &[1.0], 1e-5);
    assert_eq!(jnp::argmax(&jnp::array([1.0_f32, 5.0, 2.0]), None, Some(DType::Int32)).as_i32_vec().unwrap(), vec![1]);
    assert_eq!(jnp::argmin(&jnp::array([1.0_f32, -5.0, 2.0]), None, Some(DType::Int32)).as_i32_vec().unwrap(), vec![1]);

    // jax::numpy::linalg
    let spd = jnp::array([[4.0_f32, 0.0], [0.0, 9.0]]);
    assert_close(&jnp::linalg::det(&spd).as_f32_vec().unwrap(), &[36.0], 1e-4);
    assert_close(&jnp::linalg::inv(&spd).as_f32_vec().unwrap(), &[0.25, 0.0, 0.0, 1.0 / 9.0], 1e-4);
    assert_close(&jnp::linalg::solve(&spd, &jnp::array([8.0_f32, 18.0])).as_f32_vec().unwrap(), &[2.0, 2.0], 1e-4);
    assert_close(&jnp::linalg::cholesky(&spd).as_f32_vec().unwrap(), &[2.0, 0.0, 0.0, 3.0], 1e-4);
    assert_close(&jnp::linalg::eigvalsh(&spd).as_f32_vec().unwrap(), &[4.0, 9.0], 1e-4);
    assert_close(&jnp::linalg::trace(&spd).as_f32_vec().unwrap(), &[13.0], 1e-5);
    assert_close(&jnp::linalg::diagonal(&spd, 0).as_f32_vec().unwrap(), &[4.0, 9.0], 1e-5);
    assert_close(&jnp::linalg::matrix_transpose(&sq).as_f32_vec().unwrap(), &[1.0, 3.0, 2.0, 4.0], 1e-5);
    assert_close(&jnp::linalg::matrix_power(&spd, 2).as_f32_vec().unwrap(), &[16.0, 0.0, 0.0, 81.0], 1e-4);
    assert_close(&jnp::linalg::norm(&jnp::array([3.0_f32, 4.0]), None, None, false).as_f32_vec().unwrap(), &[5.0], 1e-5);
    assert_close(&jnp::linalg::cross(&jnp::array([1.0_f32, 0.0, 0.0]), &jnp::array([0.0_f32, 1.0, 0.0])).as_f32_vec().unwrap(), &[0.0, 0.0, 1.0], 1e-5);
    assert_close(&jnp::linalg::outer(&jnp::array([1.0_f32, 2.0]), &jnp::array([3.0_f32, 4.0])).as_f32_vec().unwrap(), &[3.0, 4.0, 6.0, 8.0], 1e-5);
    assert_close(&jnp::linalg::vecdot(&jnp::array([1.0_f32, 2.0]), &jnp::array([3.0_f32, 4.0])).as_f32_vec().unwrap(), &[11.0], 1e-5);
    assert_close(&jnp::linalg::matmul(&jnp::eye_array(2, DType::Float32), &sq).as_f32_vec().unwrap(), &[1.0, 2.0, 3.0, 4.0], 1e-5);

    // jax::numpy::fft
    let sig = jnp::array([1.0_f32, 0.0, 0.0, 0.0]);
    let spec = jnp::fft::fft(&sig, None, "backward");
    assert_eq!(spec.shape(), &[4]);
    let roundtrip = jnp::fft::ifft(&spec, None, "backward");
    assert_eq!(roundtrip.shape(), &[4]);
    let rs = jnp::fft::rfft(&sig, None, "backward");
    assert_eq!(rs.shape(), &[3]);
    let rt = jnp::fft::irfft(&rs, Some(4), "backward");
    assert_close(&rt.as_f32_vec().unwrap(), &[1.0, 0.0, 0.0, 0.0], 1e-5);
    let sh = jnp::fft::fftshift(&jnp::array([0.0_f32, 1.0, 2.0, 3.0]));
    assert_close(&sh.as_f32_vec().unwrap(), &[2.0, 3.0, 0.0, 1.0], 1e-6);
    assert_close(&jnp::fft::ifftshift(&sh).as_f32_vec().unwrap(), &[0.0, 1.0, 2.0, 3.0], 1e-6);

    // jax::random
    let k = jax::random::key(42);
    assert_eq!(k.shape(), &[2]);
    let ks = jax::random::split(&k, &[3]);
    assert_eq!(ks.shape(), &[3, 2]);
    let kf = jax::random::fold_in(&k, 7);
    assert_eq!(kf.shape(), &[2]);
    let u = jax::random::uniform(&k, 0.0, 1.0, &[8], DType::Float32).as_f32_vec().unwrap();
    assert!(u.iter().all(|&x| (0.0..1.0).contains(&x)));
    let ri = jax::random::randint(&k, 0, 10, &[8], DType::Int32).as_i32_vec().unwrap();
    assert!(ri.iter().all(|&x| (0..10).contains(&x)));
    assert_eq!(jax::random::normal(&k, &[6], DType::Float32).shape(), &[6]);
    assert_eq!(jax::random::exponential(&k, &[4], DType::Float32).shape(), &[4]);
    assert_eq!(jax::random::laplace(&k, &[4], DType::Float32).shape(), &[4]);
    assert_eq!(jax::random::logistic(&k, &[4], DType::Float32).shape(), &[4]);
    assert_eq!(jax::random::cauchy(&k, &[4], DType::Float32).shape(), &[4]);
    assert_eq!(jax::random::gumbel(&k, &[4], DType::Float32, "high").shape(), &[4]);
    assert_eq!(jax::random::pareto(&k, 2.0, &[4], DType::Float32).shape(), &[4]);
    assert_eq!(jax::random::bernoulli(&k, 0.5, &[4], DType::Float32).as_bool_vec().unwrap().len(), 4);
    assert_eq!(jax::random::rademacher(&k, &[4], DType::Int32).shape(), &[4]);
    let tn = jax::random::truncated_normal(&k, -1.0, 1.0, &[8], DType::Float32, "high").as_f32_vec().unwrap();
    assert!(tn.iter().all(|&x| (-1.0..=1.0).contains(&x)));
    let base = jnp::array([1_i32, 2, 3, 4, 5]);
    assert_eq!(jax::random::shuffle(&k, &base, 0).shape(), &[5]);
    assert_eq!(jax::random::permutation(&k, &base, 0, false).shape(), &[5]);

    // jax::scipy::special
    assert_close(&jax::scipy::special::gammaln(&jnp::array(1.0_f32)).as_f32_vec().unwrap(), &[0.0], 1e-5);
    assert_close(&jax::scipy::special::gamma(&jnp::array(4.0_f32)).as_f32_vec().unwrap(), &[6.0], 1e-4);
    assert_close(&jax::scipy::special::expit(&jnp::array(0.0_f32)).as_f32_vec().unwrap(), &[0.5], 1e-5);
    assert_close(&jax::scipy::special::logit(&jnp::array(0.5_f32)).as_f32_vec().unwrap(), &[0.0], 1e-5);
    assert_close(&jax::scipy::special::ndtr(&jnp::array(0.0_f32)).as_f32_vec().unwrap(), &[0.5], 1e-5);
    assert_close(&jax::scipy::special::log_ndtr(&jnp::array(0.0_f32)).as_f32_vec().unwrap(), &[0.5_f32.ln()], 1e-5);
    assert_close(&jax::scipy::special::ndtri(&jnp::array(0.5_f32)).as_f32_vec().unwrap(), &[0.0], 1e-5);
    assert_close(&jax::scipy::special::erf(&jnp::array(0.0_f32)).as_f32_vec().unwrap(), &[0.0], 1e-5);
    assert_close(&jax::scipy::special::erfc(&jnp::array(0.0_f32)).as_f32_vec().unwrap(), &[1.0], 1e-5);
    assert_close(&jax::scipy::special::erfinv(&jnp::array(0.0_f32)).as_f32_vec().unwrap(), &[0.0], 1e-5);
    assert_close(&jax::scipy::special::beta(&jnp::array(1.0_f32), &jnp::array(1.0_f32)).as_f32_vec().unwrap(), &[1.0], 1e-5);
    assert_close(&jax::scipy::special::betaln(&jnp::array(1.0_f32), &jnp::array(1.0_f32)).as_f32_vec().unwrap(), &[0.0], 1e-5);
    assert_close(&jax::scipy::special::bessel_i0e(&jnp::array(0.0_f32)).as_f32_vec().unwrap(), &[1.0], 1e-5);
    assert_close(&jax::scipy::special::bessel_i1e(&jnp::array(0.0_f32)).as_f32_vec().unwrap(), &[0.0], 1e-5);
    assert_close(&jax::scipy::special::xlogy(&jnp::array(0.0_f32), &jnp::array(2.0_f32)).as_f32_vec().unwrap(), &[0.0], 1e-5);
    assert_close(&jax::scipy::special::xlog1py(&jnp::array(0.0_f32), &jnp::array(2.0_f32)).as_f32_vec().unwrap(), &[0.0], 1e-5);
    assert_close(&jax::scipy::special::factorial(&jnp::array(4.0_f32), false).as_f32_vec().unwrap(), &[24.0], 1e-4);
    assert_close(&jax::scipy::special::comb(&jnp::array(5.0_f32), &jnp::array(2.0_f32), false).as_f32_vec().unwrap(), &[10.0], 1e-4);
    assert_close(&jax::scipy::special::entr(&jnp::array(1.0_f32)).as_f32_vec().unwrap(), &[0.0], 1e-5);
    assert_close(&jax::scipy::special::gammainc(&jnp::array(1.0_f32), &jnp::array(1.0_f32)).as_f32_vec().unwrap(), &[1.0 - (-1.0_f32).exp()], 1e-5);
    assert_close(&jax::scipy::special::gammaincc(&jnp::array(1.0_f32), &jnp::array(1.0_f32)).as_f32_vec().unwrap(), &[(-1.0_f32).exp()], 1e-5);
    assert_close(&jax::scipy::special::betainc(&jnp::array(1.0_f32), &jnp::array(1.0_f32), &jnp::array(0.25_f32)).as_f32_vec().unwrap(), &[0.25], 1e-5);
    assert_eq!(jax::scipy::special::digamma(&jnp::array(1.0_f32)).shape(), &[] as &[usize]);

    // jax::scipy::linalg
    assert_close(&jax::scipy::linalg::cholesky(&spd, true).as_f32_vec().unwrap(), &[2.0, 0.0, 0.0, 3.0], 1e-4);
    assert_close(&jax::scipy::linalg::det(&spd).as_f32_vec().unwrap(), &[36.0], 1e-4);
    assert_close(&jax::scipy::linalg::inv(&spd).as_f32_vec().unwrap(), &[0.25, 0.0, 0.0, 1.0 / 9.0], 1e-4);
    assert_close(&jax::scipy::linalg::solve(&spd, &jnp::array([8.0_f32, 18.0]), false).as_f32_vec().unwrap(), &[2.0, 2.0], 1e-4);
    assert_close(&jax::scipy::linalg::expm(&jnp::array([[0.0_f32, 0.0], [0.0, 0.0]])).as_f32_vec().unwrap(), &[1.0, 0.0, 0.0, 1.0], 1e-5);
    let sm = jax::scipy::linalg::sqrtm(&spd);
    assert_eq!(sm.dtype(), DType::Complex64);
    assert_close(&jnp::real(&sm).as_f32_vec().unwrap(), &[2.0, 0.0, 0.0, 3.0], 1e-4);
    assert_close(&jnp::imag(&sm).as_f32_vec().unwrap(), &[0.0, 0.0, 0.0, 0.0], 1e-4);
}
