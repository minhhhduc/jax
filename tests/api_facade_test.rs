use jax::_src::core::{CoreIrError, CoreIrValue, ShapedArray};
use jax::_src::dtypes::DType;
use jax::_src::host_array::{HostArray, HostStorage};
use jax::_src::lax::eval::value_as_host_array;
use jax::numpy as jnp;
use jax::{
    Array, GradOptions, JaxCallable, JitOptions, RematOptions, VmapOptions, block_until_ready,
    checkpoint, clear_caches, custom_jvp, custom_vjp, device_put_default, disable_jit, eval_shape,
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
    let arr = value_as_host_array(val).expect("HostArray");
    match arr.storage() {
        HostStorage::F32(v) => v.clone(),
        other => panic!("expected F32, got {other:?}"),
    }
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
fn array_ergonomics_and_numpy_constructors() {
    let v = jnp::lax_numpy::array(vec![1.5_f32, 2.5, 3.5]);
    assert_eq!(f32_vec(&v), vec![1.5, 2.5, 3.5]);

    let a1 = jnp::asarray([1.0_f32, 2.0, 3.0, 4.0]).unwrap();
    assert_eq!(f32_vec(&a1), vec![1.0, 2.0, 3.0, 4.0]);

    let m = jnp::asarray_with_shape([1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
    let m_host = value_as_host_array(&m).unwrap();
    assert_eq!(m_host.shape(), &[2, 3]);
    assert_eq!(f32_vec(&m), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

    let s = jnp::scalar_f32(7.0);
    let s_host = value_as_host_array(&s).unwrap();
    assert!(s_host.shape().is_empty());
    assert_eq!(f32_vec(&s), vec![7.0]);

    let arr = Array::from_host(HostArray::from_vec_f32(vec![10.0, 20.0, 30.0]));
    arr.block_until_ready().unwrap();
    block_until_ready(&arr).unwrap();
    assert_eq!(arr.as_f32_vec().unwrap(), vec![10.0, 20.0, 30.0]);
    assert_eq!(
        arr.to_host().unwrap().storage(),
        &HostStorage::F32(vec![10.0, 20.0, 30.0])
    );

    let int_arr = Array::from_host(
        HostArray::from_storage(vec![2], HostStorage::I32(vec![1, 2])).unwrap(),
    );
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
    let x = jnp::scalar_f32(3.0);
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
    let x0 = jnp::scalar_f32(0.5);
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
    let xs = jnp::array_from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2]).unwrap();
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
    let batch = jnp::array_from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    let grads = per_example.call1(&batch).unwrap();
    let grads_host = value_as_host_array(&grads).unwrap();
    assert_eq!(grads_host.shape(), &[2, 2]);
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

    // vmap(jit(f)) composes through active trace
    let add_one_mul = |args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
        Ok(vec![jnp::multiply(&args[0], &args[0])?])
    };
    let vj = vmap(jit(add_one_mul));
    let batch = jnp::array_from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    assert_close(&f32_vec(&vj.call1(&batch).unwrap()), &[1.0, 4.0, 9.0, 16.0], 1e-5);

    // disable_jit allows host eager evaluation of JitFn::call_values
    let j = jit(add_one_mul);
    let x = jnp::asarray([2.0_f32, 3.0]).unwrap();
    let res = disable_jit(|| j.call_values(&[x])).unwrap();
    assert_close(&f32_vec(&res[0]), &[4.0, 9.0], 1e-5);

    // Without a PJRT plugin path configured, concrete jit.call() fails explicitly
    // (no silent fake backend).
    if std::env::var_os(jax::PJRT_CPU_PLUGIN_PATH_ENV).is_none()
        && std::env::var_os(jax::_src::xla_bridge::PJRT_PLUGIN_PATH_ENV).is_none()
    {
        let arr = Array::from_host(HostArray::from_vec_f32(vec![1.0, 2.0]));
        assert!(j.call1(&arr).is_err());
        assert!(device_put_default(&HostArray::from_vec_f32(vec![1.0])).is_err());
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
    let batch = jnp::array_from_f32(&[0.1, 0.2, 0.3, 0.4, 0.5, 0.6], &[2, 3]).unwrap();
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

    let a = device_put_default(&HostArray::from_vec_f32(vec![1.0, 2.0, 3.0, 4.0])).unwrap();
    let b = device_put_default(&HostArray::from_vec_f32(vec![10.0, 20.0, 30.0, 40.0])).unwrap();
    let out1 = j.call2(&a, &b).unwrap();
    out1.block_until_ready().unwrap();
    assert_close(&out1.as_f32_vec().unwrap(), &[11.0, 44.0, 99.0, 176.0], 1e-4);
    assert_eq!(j.cache_size(), 1);

    // Same shape+dtype hits cache
    let out2 = j.call2(&b, &a).unwrap();
    assert_close(&out2.as_f32_vec().unwrap(), &[110.0, 440.0, 990.0, 1760.0], 1e-3);
    assert_eq!(j.cache_size(), 1);

    // Different shape compiles a second cached executable
    let a2 = device_put_default(&HostArray::from_vec_f32(vec![2.0, 3.0])).unwrap();
    let b2 = device_put_default(&HostArray::from_vec_f32(vec![4.0, 5.0])).unwrap();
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
    let batch_host = HostArray::from_storage(
        vec![2, 3],
        HostStorage::F32(vec![1.0, -2.0, 3.0, 4.0, -5.0, 6.0]),
    )
    .unwrap();
    let batch_dev = device_put_default(&batch_host).unwrap();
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
    let vec_dev = device_put_default(&HostArray::from_vec_f32(vec![1.5, -2.0, 3.0, 4.5])).unwrap();
    let sq_grad_out = jvg_sq.call1(&vec_dev).unwrap();
    sq_grad_out.block_until_ready().unwrap();
    assert_eq!(sq_grad_out.shape(), &[4]);
    assert_close(&sq_grad_out.as_f32_vec().unwrap(), &[3.0, -4.0, 6.0, 9.0], 1e-4);
}
