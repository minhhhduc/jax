use super::transforms::normalize_reductions;

    #[test]
    fn legacy_reduction_descriptor_serializes_a_native_region() {
        let text = "    %v1 = stablehlo.reduce %arg0 {dimensions = dense<[0, 1]> : tensor<2xi64>, reducer = \"sum\"} : tensor<2x3xf32> -> tensor<f32>";
        let normalized = normalize_reductions(text).unwrap();
        assert!(normalized.contains("stablehlo.constant dense<0.0> : tensor<f32>"));
        assert!(normalized.contains("\"stablehlo.reduce\"(%arg0, %__jax_reduce_init_0)"));
        assert!(normalized.contains("stablehlo.add %lhs, %rhs : tensor<f32>"));
        assert!(normalized.contains("dimensions = array<i64: 0, 1>"));
        assert!(!normalized.contains("reducer ="));
        assert!(normalize_reductions("%v = stablehlo.reduce broken").is_err());
    }

    #[test]
    fn valid_stablehlo_reduce_passes_through_unchanged() {
        let valid = "    %init = stablehlo.constant dense<0.0> : tensor<f32>\n    %v1 = \"stablehlo.reduce\"(%arg0, %init) ({\n    ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):\n      %reduced = stablehlo.add %lhs, %rhs : tensor<f32>\n      stablehlo.return %reduced : tensor<f32>\n    }) {dimensions = array<i64: 0>} : (tensor<3xf32>, tensor<f32>) -> tensor<f32>\n";
        assert_eq!(normalize_reductions(valid).unwrap(), valid);
    }

    #[test]
    fn legacy_bool_bitwise_reductions_use_boolean_identities() {
        for (reducer, identity) in [("and", "true"), ("or", "false"), ("xor", "false")] {
            let text = format!(
                "    %v1 = stablehlo.reduce %arg0 {{dimensions = dense<[0]> : tensor<1xi64>, reducer = \"{reducer}\"}} : tensor<4xi1> -> tensor<i1>"
            );
            let normalized = normalize_reductions(&text).unwrap();
            let expected = format!("stablehlo.constant dense<{identity}> : tensor<i1>");
            assert!(normalized.contains(&expected), "{normalized}");
            assert!(
                normalized.contains(&format!("stablehlo.{reducer} %lhs, %rhs : tensor<i1>")),
                "{normalized}"
            );
        }
    }

    #[test]
    fn legacy_unsigned_and_reduction_uses_unsigned_max_identity() {
        let text = "    %v1 = stablehlo.reduce %arg0 {dimensions = dense<[0]> : tensor<1xi64>, reducer = \"and\"} : tensor<4xui8> -> tensor<ui8>";
        let normalized = normalize_reductions(text).unwrap();
        assert!(
            normalized.contains("stablehlo.constant dense<255> : tensor<ui8>"),
            "{normalized}"
        );
        assert!(!normalized.contains("dense<-1>"), "{normalized}");
    }

    #[test]
    fn phase2_ad_and_batching_regressions() {
        use crate::_src::api::{
            GradOptions, JaxCallable, grad, jvp, value_and_grad_with_options, vmap,
        };
        use crate::_src::core::{CoreIrError, CoreIrValue, JaxprParams};
        use crate::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
        use crate::_src::lax::eval::eval_primitive_host;
        use crate::_src::lax::lax;
        use std::sync::Arc;

        let f32_scalar = |v: f32| -> CoreIrValue {
            Arc::new(NdArrayValue::from_storage(vec![], NdArrayStorage::F32(vec![v])).unwrap())
        };
        let to_f32 = |v: &CoreIrValue| -> Vec<f32> {
            match v.downcast_ref::<NdArrayValue>().unwrap().storage() {
                NdArrayStorage::F32(xs) => xs.clone(),
                other => panic!("expected F32, got {other:?}"),
            }
        };

        // 1. jvp(abs, [0.0], [1.0]) == 1.0 (not 0.0)
        let abs_fn = |args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
            eval_primitive_host(lax::abs_p(), args, JaxprParams::default())
        };
        let (_, tangents) = jvp(abs_fn, &[f32_scalar(0.0)], &[f32_scalar(1.0)]).unwrap();
        assert_eq!(to_f32(&tangents[0]), vec![1.0]);

        // 2. jvp(|y| 0.0^y, [2.0], [1.0]) == 0.0 and jvp(|x| x^0.0, [0.0], [1.0]) == 0.0
        let pow_zero_base = |args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
            eval_primitive_host(
                lax::pow_p(),
                &[f32_scalar(0.0), Arc::clone(&args[0])],
                JaxprParams::default(),
            )
        };
        let (_, tangents) = jvp(pow_zero_base, &[f32_scalar(2.0)], &[f32_scalar(1.0)]).unwrap();
        assert_eq!(to_f32(&tangents[0]), vec![0.0]);
        let pow_zero_exp = |args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
            eval_primitive_host(
                lax::pow_p(),
                &[Arc::clone(&args[0]), f32_scalar(0.0)],
                JaxprParams::default(),
            )
        };
        let (_, tangents) = jvp(pow_zero_exp, &[f32_scalar(0.0)], &[f32_scalar(1.0)]).unwrap();
        assert_eq!(to_f32(&tangents[0]), vec![0.0]);

        // 2b. clamp JVP matches lax.py:8724-8732 (strict bounds on x, min < max on lo)
        let clamp_fn = |args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
            eval_primitive_host(lax::clamp_p(), args, JaxprParams::default())
        };
        let (_, t) = jvp(
            clamp_fn,
            &[f32_scalar(1.0), f32_scalar(1.0), f32_scalar(3.0)],
            &[f32_scalar(0.0), f32_scalar(1.0), f32_scalar(0.0)],
        )
        .unwrap();
        assert_eq!(to_f32(&t[0]), vec![0.0]);
        let (_, t) = jvp(
            clamp_fn,
            &[f32_scalar(5.0), f32_scalar(2.0), f32_scalar(3.0)],
            &[f32_scalar(1.0), f32_scalar(0.0), f32_scalar(0.0)],
        )
        .unwrap();
        assert_eq!(to_f32(&t[0]), vec![0.0]);

        // 3. grad(max(x, 0.0)) matches JAX 0.12.1 `_balanced_cmp` (0.5 at tie, 0.0 at NaN)
        let max_zero = |args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
            eval_primitive_host(
                lax::max_p(),
                &[Arc::clone(&args[0]), f32_scalar(0.0)],
                JaxprParams::default(),
            )
        };
        assert_eq!(to_f32(&grad(max_zero).call1(&f32_scalar(2.0)).unwrap()), vec![1.0]);
        assert_eq!(to_f32(&grad(max_zero).call1(&f32_scalar(-2.0)).unwrap()), vec![0.0]);
        assert_eq!(to_f32(&grad(max_zero).call1(&f32_scalar(0.0)).unwrap()), vec![0.5]);
        assert_eq!(to_f32(&grad(max_zero).call1(&f32_scalar(f32::NAN)).unwrap()), vec![0.0]);

        // 3b. grad(nn::relu) matches jax/_src/nn/functions.py:105 (0.0 at 0.0 and NaN)
        let nn_relu = |args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
            Ok(vec![
                crate::_src::nn::functions::relu(&args[0]).map_err(CoreIrError::Source)?,
            ])
        };
        assert_eq!(to_f32(&grad(nn_relu).call1(&f32_scalar(2.0)).unwrap()), vec![1.0]);
        assert_eq!(to_f32(&grad(nn_relu).call1(&f32_scalar(-2.0)).unwrap()), vec![0.0]);
        assert_eq!(to_f32(&grad(nn_relu).call1(&f32_scalar(0.0)).unwrap()), vec![0.0]);
        assert_eq!(to_f32(&grad(nn_relu).call1(&f32_scalar(f32::NAN)).unwrap()), vec![0.0]);

        // 4. value_and_grad(has_aux=true) preserves aux and skips Zero cotangent in backward_pass3
        let with_aux = |args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
            let x = Arc::clone(&args[0]);
            let y = eval_primitive_host(
                lax::mul_p(),
                &[Arc::clone(&x), Arc::clone(&x)],
                JaxprParams::default(),
            )?
            .pop()
            .unwrap();
            let aux = eval_primitive_host(
                lax::add_p(),
                &[x, f32_scalar(10.0)],
                JaxprParams::default(),
            )?
            .pop()
            .unwrap();
            Ok(vec![y, aux])
        };
        let vag = value_and_grad_with_options(with_aux, GradOptions::new().with_has_aux(true));
        let (val, aux, grads) = vag.call_with_aux(&[f32_scalar(3.0)]).unwrap();
        assert_eq!(to_f32(&val), vec![9.0]);
        assert_eq!(aux.len(), 1);
        assert_eq!(to_f32(&aux[0]), vec![13.0]);
        assert_eq!(to_f32(&grads[0]), vec![6.0]);
        let packed = vag.call_values(&[f32_scalar(3.0)]).unwrap();
        assert_eq!(packed.len(), 3);
        assert_eq!(to_f32(&packed[0]), vec![9.0]);
        assert_eq!(to_f32(&packed[1]), vec![13.0]);
        assert_eq!(to_f32(&packed[2]), vec![6.0]);

        // 5. vmap over reduce_max and rev
        let mat: CoreIrValue = Arc::new(
            NdArrayValue::from_storage(vec![2, 3], NdArrayStorage::F32(vec![1.0, 5.0, 2.0, 9.0, 3.0, 4.0]))
                .unwrap(),
        );
        let row_max = |args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
            Ok(vec![lax::reduce_max(&args[0], &[0])?])
        };
        assert_eq!(to_f32(&vmap(row_max).call1(&mat).unwrap()), vec![5.0, 9.0]);

        let row_rev = |args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
            let params = JaxprParams::default();
            params.write().expect("params lock").insert(
                "dimensions".to_owned(),
                Arc::new(crate::_src::tree_util::RustTreeTuple(vec![Arc::new(
                    num_bigint::BigInt::from(0),
                ) as crate::_src::tree_util::RustTreeValue])) as CoreIrValue,
            );
            eval_primitive_host(lax::rev_p(), args, params)
        };
        assert_eq!(
            to_f32(&vmap(row_rev).call1(&mat).unwrap()),
            vec![2.0, 5.0, 1.0, 4.0, 3.0, 9.0]
        );
    }

    #[test]
    fn jacobian_and_hessian_array_api() {
        use crate::numpy as jnp;
        use crate::{hessian, jacfwd, jacobian, jacrev};

        let close = |actual: &[f32], expected: &[f32], tol: f32| {
            assert_eq!(actual.len(), expected.len());
            for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
                assert!((a - e).abs() <= tol, "idx {i}: actual={a} expected={e}");
            }
        };

        // Vector -> Vector: f(x) = [x0^2 + x0*x1, 3*x0 + x1^2]
        // J(x) = [[2*x0 + x1, x0], [3, 2*x1]]; at x = [2, 5]: [[9, 2], [3, 10]]
        let f = |x: &crate::Array| {
            let w = jnp::array([[2.0_f32, 0.0], [0.0, 1.0]]);
            let lin = jnp::matmul(&w, x);
            jnp::add(&jnp::multiply(x, x), &lin)
        };
        let x = jnp::array([2.0_f32, 5.0]);
        // f(x) = [x0^2 + 2*x0, x1^2 + x1] => J = [[2*x0 + 2, 0], [0, 2*x1 + 1]] = [[6, 0], [0, 11]]
        let jr = jacrev(f)(&x);
        let jf = jacfwd(f)(&x);
        let jb = jacobian(f)(&x);
        assert_eq!(jr.shape(), &[2, 2]);
        assert_eq!(jf.shape(), &[2, 2]);
        assert_eq!(jb.shape(), &[2, 2]);
        close(&jr.as_f32_vec().unwrap(), &[6.0, 0.0, 0.0, 11.0], 1e-4);
        close(&jf.as_f32_vec().unwrap(), &[6.0, 0.0, 0.0, 11.0], 1e-4);
        close(&jb.as_f32_vec().unwrap(), &[6.0, 0.0, 0.0, 11.0], 1e-4);

        // Non-diagonal vector -> vector: f(x) = A @ (x * x)
        let a_mat = jnp::array([[1.0_f32, 2.0], [3.0, 4.0], [5.0, 6.0]]);
        let g = move |x: &crate::Array| jnp::matmul(&a_mat, &jnp::multiply(x, x));
        // J[i, j] = A[i, j] * 2 * x[j]; at x = [2, 3]: [[4, 12], [12, 24], [20, 36]]
        let xv = jnp::array([2.0_f32, 3.0]);
        let g_jr = jacrev(&g)(&xv);
        let g_jf = jacfwd(&g)(&xv);
        assert_eq!(g_jr.shape(), &[3, 2]);
        assert_eq!(g_jf.shape(), &[3, 2]);
        let expected_g = [4.0, 12.0, 12.0, 24.0, 20.0, 36.0];
        close(&g_jr.as_f32_vec().unwrap(), &expected_g, 1e-4);
        close(&g_jf.as_f32_vec().unwrap(), &expected_g, 1e-4);

        // Scalar -> Scalar: f(x) = x^3 => f'(3) = 27, f''(3) = 18
        let cube = |x: &crate::Array| jnp::multiply(&jnp::multiply(x, x), x);
        let s = jnp::array(3.0_f32);
        assert_eq!(jacrev(cube)(&s).shape(), &[] as &[usize]);
        close(&jacrev(cube)(&s).as_f32_vec().unwrap(), &[27.0], 1e-4);
        close(&jacfwd(cube)(&s).as_f32_vec().unwrap(), &[27.0], 1e-4);
        assert_eq!(hessian(cube)(&s).shape(), &[] as &[usize]);
        close(&hessian(cube)(&s).as_f32_vec().unwrap(), &[18.0], 1e-4);

        // Hessian of non-diagonal quadratic: f(x) = x^T Q x with Q = [[2, 1], [1, 3]]
        // H = Q + Q^T = [[4, 2], [2, 6]]
        let q = jnp::array([[2.0_f32, 1.0], [1.0, 3.0]]);
        let quad = move |x: &crate::Array| jnp::dot(x, &jnp::matmul(&q, x));
        let h = hessian(quad)(&jnp::array([1.0_f32, -2.0]));
        assert_eq!(h.shape(), &[2, 2]);
        close(&h.as_f32_vec().unwrap(), &[4.0, 2.0, 2.0, 6.0], 1e-4);
    }

    #[test]
    fn scipy_array_wrappers_smoke() {
        use crate::numpy as jnp;
        use crate::scipy::{fft, integrate, linalg, ndimage, signal};

        let v = jnp::array([1.0_f32, 2.0, 3.0, 4.0]);
        let d = fft::dct(&v, 2, None, -1, Some("ortho"));
        let r = fft::idct(&d, 2, None, -1, Some("ortho"));
        assert_eq!(r.shape(), &[4]);
        let m2 = jnp::array([[1.0_f32, 2.0], [3.0, 4.0]]);
        assert_eq!(fft::idctn(&fft::dctn(&m2, 2, None, None, Some("ortho")), 2, None, None, Some("ortho")).shape(), &[2, 2]);

        let k = jnp::array([1.0_f32, 2.0]);
        assert_eq!(signal::convolve(&v, &k, "same").shape(), &[4]);
        assert_eq!(signal::correlate(&v, &k, "same").shape(), &[4]);

        let trap1 = integrate::trapezoid(&v, None, 1.0, -1);
        assert_eq!(trap1.shape(), &[] as &[usize]);
        let xs = jnp::array([0.0_f32, 1.0, 2.0, 3.0]);
        let trap2 = integrate::trapezoid(&v, Some(&xs), 1.0, -1);
        assert_eq!(trap2.shape(), &[] as &[usize]);

        let tri = jnp::array([[2.0_f32, 0.0], [1.0, 4.0]]);
        let rhs = jnp::array([4.0_f32, 10.0]);
        assert_eq!(linalg::solve_triangular(&tri, &rhs, true, false, false).shape(), &[2]);

        let spd = jnp::array([[4.0_f32, 1.0], [1.0, 3.0]]);
        let (p, l, u) = linalg::lu(&spd);
        assert_eq!((p.shape(), l.shape(), u.shape()), (&[2, 2][..], &[2, 2][..], &[2, 2][..]));
        let (pl, u2) = linalg::lu_permute_l(&spd);
        assert_eq!((pl.shape(), u2.shape()), (&[2, 2][..], &[2, 2][..]));
        let (q, r_qr) = linalg::qr(&spd, "full", false);
        assert_eq!((q.unwrap().shape(), r_qr.shape()), (&[2, 2][..], &[2, 2][..]));
        let (w, vecs) = linalg::eigh(&spd, None, true, false);
        assert_eq!((w.shape(), vecs.unwrap().shape()), (&[2][..], &[2, 2][..]));
        let (su, ss, svh) = linalg::svd(&spd, true, true);
        assert_eq!((su.unwrap().shape(), ss.shape(), svh.unwrap().shape()), (&[2, 2][..], &[2][..], &[2, 2][..]));

        let coords = jnp::array([0.5_f32, 1.5]);
        assert_eq!(ndimage::map_coordinates(&v, &coords, 1, "nearest", 0.0).shape(), &[2]);
        let cy = jnp::array([0.0_f32, 1.0]);
        let cx = jnp::array([0.0_f32, 1.0]);
        assert_eq!(ndimage::map_coordinates_nd(&m2, &[cy, cx], 1, "nearest", 0.0).shape(), &[2]);
    }

    #[test]
    fn device_get_block_until_ready_and_array_trace_ad_helpers() {
        use crate::_src::array::Array as NativeArray;
        use crate::_src::dtypes::DType;
        use crate::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
        use crate::numpy as jnp;
        use crate::{
            Array, block_until_ready, device_get, eval_shape_array, jvp_array, make_jaxpr_array,
            vjp_array,
        };

        // 1. Both `&jax::Array` and `&jax::_src::array::Array` work with identical return types.
        let host = NdArrayValue::from_vec_f32(vec![1.0, 2.0, 3.0]);
        let pub_arr = Array::from_host(host.clone());
        let native_arr = NativeArray::from_host(host);
        block_until_ready(&pub_arr).unwrap();
        block_until_ready(&native_arr).unwrap();
        assert_eq!(
            device_get(&pub_arr).unwrap().storage(),
            &NdArrayStorage::F32(vec![1.0, 2.0, 3.0])
        );
        assert_eq!(
            device_get(&native_arr).unwrap().storage(),
            &NdArrayStorage::F32(vec![1.0, 2.0, 3.0])
        );
        let f_pub: fn(&Array) -> Result<NdArrayValue, crate::_src::core::CoreIrError> = device_get;
        let f_nat: fn(&NativeArray) -> Result<NdArrayValue, crate::_src::core::CoreIrError> =
            device_get;
        assert_eq!(f_pub(&pub_arr).unwrap().shape(), f_nat(&native_arr).unwrap().shape());

        // 2. jvp_array: f(x) = x^2 at x=[2, 3], t=[1, 4] => y=[4, 9], dy=[4, 24]
        let x = jnp::array([2.0_f32, 3.0]);
        let t = jnp::array([1.0_f32, 4.0]);
        let (y, dy): (Array, Array) = jvp_array(|xs| &xs[0] * &xs[0], &[&x], &[&t]).unwrap();
        assert_eq!(y.as_f32_vec().unwrap(), vec![4.0, 9.0]);
        assert_eq!(dy.as_f32_vec().unwrap(), vec![4.0, 24.0]);

        // 3. vjp_array: f(x, y) = x * y + x at x=[2, 3], y=[4, 5], ct=[1, 1] => dx=[5, 6], dy=[2, 3]
        let y_in = jnp::array([4.0_f32, 5.0]);
        let (out, vjp_fn): (Array, _) =
            vjp_array(|xs| &xs[0] * &xs[1] + &xs[0], &[&x, &y_in]).unwrap();
        assert_eq!(out.as_f32_vec().unwrap(), vec![10.0, 18.0]);
        let ct = jnp::array([1.0_f32, 1.0]);
        let grads = vjp_fn(&[&ct]).unwrap();
        assert_eq!(grads.len(), 2);
        assert_eq!(grads[0].as_f32_vec().unwrap(), vec![5.0, 6.0]);
        assert_eq!(grads[1].as_f32_vec().unwrap(), vec![2.0, 3.0]);

        // 4. eval_shape_array & make_jaxpr_array accept both `&Array` and `ShapedArray`.
        let a = jnp::array([[1.0_f32, 2.0, 3.0], [4.0, 5.0, 6.0]]);
        let b = jnp::array([[1.0_f32, 2.0], [3.0, 4.0], [5.0, 6.0]]);
        let shapes = eval_shape_array(|xs| jnp::matmul(&xs[0], &xs[1]), &[&a, &b]).unwrap();
        assert_eq!(shapes.len(), 1);
        assert_eq!(shapes[0].dtype(), DType::Float32);
        assert_eq!(shapes[0].shape().len(), 2);

        let jaxpr = make_jaxpr_array(
            |xs| {
                // Traced Array returns ConcretizationTypeError instead of panicking via Deref.
                assert!(device_get(&xs[0]).is_err());
                assert!(block_until_ready(&xs[0]).is_err());
                &xs[0] + &xs[1]
            },
            &[x.shaped_array(), y_in.shaped_array()],
        )
        .unwrap();
        assert_eq!(jaxpr.eqns().read().unwrap().len(), 1);
    }

    #[test]
    fn shard_map_default_device_and_custom_gradient_top_level() {
        use crate::numpy as jnp;
        use crate::{
            Array, ShardMapOptions, current_default_device, custom_gradient, default_device, grad,
            shard_map, value_and_grad,
        };

        // 1. Top-level jax::shard_map re-export
        let sm = shard_map(|x: &Array| x * 2.0f32, ShardMapOptions::default());
        let x = jnp::array([1.0f32, 2.0, 3.0]);
        assert_eq!(sm.apply(&x).as_f32_vec().unwrap(), vec![2.0, 4.0, 6.0]);

        // 2. jax::default_device thread-local scope
        assert!(current_default_device().is_none());
        let inner = default_device(None, || {
            assert!(current_default_device().is_none());
            42
        });
        assert_eq!(inner, 42);
        if let Ok(backend) = crate::default_cpu_backend() {
            if let Ok(devs) = crate::local_devices(&backend) {
                if let Some(dev) = devs.into_iter().next() {
                    let expected_ptr = dev.as_ptr();
                    default_device(dev, || {
                        assert_eq!(
                            current_default_device().expect("installed default device").as_ptr(),
                            expected_ptr
                        );
                        default_device(None, || {
                            assert!(current_default_device().is_none());
                        });
                        assert_eq!(
                            current_default_device().expect("restored default device").as_ptr(),
                            expected_ptr
                        );
                    });
                    assert!(current_default_device().is_none());
                }
            }
        }

        // 3. jax::custom_gradient with Array-facing grad & value_and_grad
        let f = custom_gradient(|a: &Array| {
            let y = a * a;
            let saved = a.clone();
            (y, move |g: &Array| g * (&saved * 10.0f32))
        });
        let s = jnp::array(3.0f32);
        assert_eq!(f.call(&s).as_f32_vec().unwrap(), vec![9.0]);
        let g = grad(f)(&s);
        assert_eq!(g.as_f32_vec().unwrap(), vec![30.0]);

        let f2 = custom_gradient(|a: &Array| {
            let y = a + 5.0f32;
            (y, |g: &Array| g * 7.0f32)
        });
        let (val, gr) = value_and_grad(f2)(&s);
        assert_eq!(val.as_f32_vec().unwrap(), vec![8.0]);
        assert_eq!(gr.as_f32_vec().unwrap(), vec![7.0]);

        // 4. jax::custom_gradient with CoreIrValue-facing grad
        let f_core = custom_gradient(|args: &[crate::_src::core::CoreIrValue]| {
            let y = crate::_src::lax::lax::mul(&args[0], &args[0]).unwrap();
            let saved = args[0].clone();
            (vec![y], move |cts: &[crate::_src::core::CoreIrValue]| {
                let scale = jnp::array(5.0f32).to_core().unwrap();
                let prod = crate::_src::lax::lax::mul(&saved, &scale).unwrap();
                vec![crate::_src::lax::lax::mul(&cts[0], &prod).unwrap()]
            })
        });
        let sc = s.to_core().unwrap();
        let gc = grad(f_core).call1(&sc).unwrap();
        assert_eq!(Array::from_core(gc).unwrap().as_f32_vec().unwrap(), vec![15.0]);
    }
