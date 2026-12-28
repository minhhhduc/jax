//! Live PJRT GPU/CPU parity tests (runs when `JAX_PJRT_PLUGIN_PATH` or `PJRT_CPU_PLUGIN_PATH` is set).
//! Set `RUST_JAX_REQUIRE_GPU=1` (e.g. on Colab Tesla T4) to fail if the active platform is not `cuda`.

use jax::_src::array::Array;
use jax::_src::core::{CoreIrError, CoreIrValue};
use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
use jax::_src::api::trace_to_jaxpr;
use jax::_src::core::{Jaxpr, ShapedArray};
use jax::_src::lax::lax;
use jax::numpy::lax_numpy as jnp;
use jax::{clear_caches, device_put_default, grad, jit, vmap};
use num_complex::Complex32;

fn has_plugin() -> bool {
    std::env::var_os(jax::PJRT_CPU_PLUGIN_PATH_ENV).is_some()
        || std::env::var_os(jax::_src::xla_bridge::PJRT_PLUGIN_PATH_ENV).is_some()
}

fn require_gpu() -> bool {
    std::env::var("RUST_JAX_REQUIRE_GPU")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
}

fn assert_device_platform(arr: &Array, label: &str) {
    let dev = arr
        .device()
        .unwrap_or_else(|e| panic!("{label}: device() failed: {e}"))
        .unwrap_or_else(|| panic!("{label}: output is on host instead of PJRT device"));
    let platform = dev.platform().unwrap();
    let kind = String::from_utf8_lossy(&dev.device_kind().unwrap()).into_owned();
    println!("[{label}] platform={platform} device_kind={kind}");
    if require_gpu() {
        assert!(
            matches!(platform.as_str(), "cuda" | "gpu"),
            "{label}: RUST_JAX_REQUIRE_GPU=1 but got platform={platform} ({kind})"
        );
    }
}

fn assert_close_f32(actual: &[f32], expected: &[f32], tol: f32, label: &str) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{label}: len mismatch {actual:?} vs {expected:?}"
    );
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (a - e).abs() <= tol,
            "{label}[{i}]: actual={a} expected={e} tol={tol}"
        );
    }
}

#[test]
fn gpu_h2d_d2h_and_device_placement() {
    if !has_plugin() {
        if require_gpu() {
            panic!("RUST_JAX_REQUIRE_GPU=1 but neither JAX_PJRT_PLUGIN_PATH nor PJRT_CPU_PLUGIN_PATH is set");
        }
        return;
    }

    let f = device_put_default(&NdArrayValue::from_vec_f32(vec![1.5, -2.5, 3.0, 0.0])).unwrap();
    assert!(f.is_on_device());
    assert_device_platform(&f, "h2d_f32");
    assert_close_f32(&f.as_f32_vec().unwrap(), &[1.5, -2.5, 3.0, 0.0], 0.0, "d2h_f32");

    let i = device_put_default(&NdArrayValue::from_vec_i32(vec![-7, 0, 3, 42])).unwrap();
    assert_device_platform(&i, "h2d_i32");
    assert_eq!(i.to_host().unwrap().storage(), &NdArrayStorage::I32(vec![-7, 0, 3, 42]));

    let b = device_put_default(&NdArrayValue::from_storage(vec![3], NdArrayStorage::Bool(vec![true, false, true])).unwrap()).unwrap();
    assert_device_platform(&b, "h2d_bool");
    assert_eq!(b.to_host().unwrap().storage(), &NdArrayStorage::Bool(vec![true, false, true]));

    let c = device_put_default(
        &NdArrayValue::from_vec_c64(vec![Complex32::new(1.0, -2.0), Complex32::new(0.5, 4.0)]),
    )
    .unwrap();
    assert_device_platform(&c, "h2d_c64");
    assert_eq!(
        c.to_host().unwrap().storage(),
        &NdArrayStorage::C64(vec![Complex32::new(1.0, -2.0), Complex32::new(0.5, 4.0)])
    );
}

#[test]
fn gpu_jit_elementwise_poly_and_cache_reuse() {
    if !has_plugin() {
        return;
    }
    clear_caches();
    let f = jit(|args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
        let x = &args[0];
        let x2 = jnp::multiply(x, x)?;
        let two_x = jnp::multiply(&jnp::scalar_f32(2.0), x)?;
        let sum = jnp::add(&jnp::add(&x2, &two_x)?, &jnp::scalar_f32(1.0))?;
        Ok(vec![jnp::multiply(&sum, &jnp::scalar_f32(0.5))?])
    });

    let x = device_put_default(&NdArrayValue::from_vec_f32(vec![-2.0, -1.0, 0.0, 1.0, 3.0])).unwrap();
    let out1 = f.call1(&x).unwrap();
    out1.block_until_ready().unwrap();
    assert_device_platform(&out1, "poly");
    assert_close_f32(&out1.as_f32_vec().unwrap(), &[0.5, 0.0, 0.5, 2.0, 8.0], 1e-5, "poly1");
    assert_eq!(f.cache_size(), 1);

    // Repeat call hits cached compiled executable
    let out2 = f.call1(&x).unwrap();
    out2.block_until_ready().unwrap();
    assert_close_f32(&out2.as_f32_vec().unwrap(), &[0.5, 0.0, 0.5, 2.0, 8.0], 1e-5, "poly2");
    assert_eq!(f.cache_size(), 1);
}

#[test]
fn gpu_jit_where_pad_rev_reduce_and_sort() {
    if !has_plugin() {
        return;
    }
    // where_ / select_n ordering
    let f_where = jit(|args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
        let cond = jnp::greater(&args[0], &jnp::scalar_f32(0.0))?;
        Ok(vec![jnp::where_(&cond, &args[0], &args[1])?])
    });
    let a = device_put_default(&NdArrayValue::from_vec_f32(vec![-3.0, 2.0, 0.0, 5.0])).unwrap();
    let b = device_put_default(&NdArrayValue::from_vec_f32(vec![10.0, 20.0, 30.0, 40.0])).unwrap();
    let w = f_where.call2(&a, &b).unwrap();
    assert_device_platform(&w, "where");
    assert_close_f32(&w.as_f32_vec().unwrap(), &[10.0, 2.0, 30.0, 5.0], 1e-5, "where");

    // pad + rev + reduce_sum + reduce_max
    let f_ops = jit(|args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
        let padded = lax::pad(&args[0], &jnp::scalar_f32(-1.0), &[(1, 1, 0)])?;
        let reversed = lax::rev(&padded, &[0])?;
        Ok(vec![reversed])
    });
    let v = device_put_default(&NdArrayValue::from_vec_f32(vec![1.0, 2.0, 3.0])).unwrap();
    let pr = f_ops.call1(&v).unwrap();
    assert_device_platform(&pr, "pad_rev");
    assert_close_f32(&pr.as_f32_vec().unwrap(), &[-1.0, 3.0, 2.0, 1.0, -1.0], 1e-5, "pad_rev");

    let f_red = jit(|args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
        Ok(vec![lax::reduce_sum(&args[0], &[0])?])
    });
    let s = f_red.call1(&v).unwrap();
    assert_device_platform(&s, "reduce_sum");
    assert_close_f32(&s.as_f32_vec().unwrap(), &[6.0], 1e-5, "reduce_sum");

    let f_max = jit(|args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
        Ok(vec![lax::reduce_max(&args[0], &[0])?])
    });
    let m = f_max.call1(&v).unwrap();
    assert_device_platform(&m, "reduce_max");
    assert_close_f32(&m.as_f32_vec().unwrap(), &[3.0], 1e-5, "reduce_max");

    // sort
    let f_sort = jit(|args: &[CoreIrValue]| lax::sort(args, 0, true, 1));
    let uns = device_put_default(&NdArrayValue::from_vec_f32(vec![4.0, -1.0, 3.0, 2.0])).unwrap();
    let sorted = f_sort.call1(&uns).unwrap();
    assert_device_platform(&sorted, "sort");
    assert_close_f32(&sorted.as_f32_vec().unwrap(), &[-1.0, 2.0, 3.0, 4.0], 1e-5, "sort");
}

#[test]
fn gpu_jit_matmul_vmap_grad_and_relu_custom_jvp() {
    if !has_plugin() {
        return;
    }
    // matmul 2x3 @ 3x2
    let f_mm = jit(|args: &[CoreIrValue]| Ok(vec![jnp::matmul(&args[0], &args[1])?]));
    let lhs = device_put_default(
        &NdArrayValue::from_vec_f32(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
            .reshape(&[2, 3])
            .unwrap(),
    )
    .unwrap();
    let rhs = device_put_default(
        &NdArrayValue::from_vec_f32(vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0])
            .reshape(&[3, 2])
            .unwrap(),
    )
    .unwrap();
    let mm = f_mm.call2(&lhs, &rhs).unwrap();
    assert_device_platform(&mm, "matmul");
    assert_close_f32(&mm.as_f32_vec().unwrap(), &[58.0, 64.0, 139.0, 154.0], 1e-4, "matmul");

    // vmap(grad(x -> x * x))
    let f_vg = jit(vmap(grad(|args: &[CoreIrValue]| {
        Ok(vec![jnp::multiply(&args[0], &args[0])?])
    })));
    let vx = device_put_default(&NdArrayValue::from_vec_f32(vec![-3.0, 0.0, 2.5, 4.0])).unwrap();
    let vg = f_vg.call1(&vx).unwrap();
    assert_device_platform(&vg, "vmap_grad_sq");
    assert_close_f32(&vg.as_f32_vec().unwrap(), &[-6.0, 0.0, 5.0, 8.0], 1e-4, "vmap_grad_sq");

    // nn.relu custom JVP at x = 0 gives gradient 0.0 (not 0.5)
    let f_relu_g = jit(vmap(grad(|args: &[CoreIrValue]| {
        let out = jax::_src::nn::functions::relu(&args[0]).map_err(CoreIrError::Source)?;
        Ok(vec![out])
    })));
    let rx = device_put_default(&NdArrayValue::from_vec_f32(vec![-2.0, 0.0, 3.0])).unwrap();
    let rg = f_relu_g.call1(&rx).unwrap();
    assert_device_platform(&rg, "vmap_grad_relu");
    assert_close_f32(&rg.as_f32_vec().unwrap(), &[0.0, 0.0, 1.0], 1e-4, "vmap_grad_relu");
}

#[test]
fn gpu_jit_numpy_ufuncs_parity() {
    if !has_plugin() {
        return;
    }
    let f_div = jit(|args: &[CoreIrValue]| Ok(vec![jnp::true_divide(&args[0], &args[1])?]));
    let a = device_put_default(&NdArrayValue::from_vec_i32(vec![3, -7])).unwrap();
    let b = device_put_default(&NdArrayValue::from_vec_i32(vec![2, 3])).unwrap();
    let d = f_div.call2(&a, &b).unwrap();
    assert_device_platform(&d, "true_divide_i32");
    assert_close_f32(&d.as_f32_vec().unwrap(), &[1.5, -7.0 / 3.0], 1e-5, "true_divide_i32");

    let f_rem = jit(|args: &[CoreIrValue]| Ok(vec![jnp::remainder(&args[0], &args[1])?]));
    let x = device_put_default(&NdArrayValue::from_vec_i32(vec![-7, 7, -7, 6])).unwrap();
    let y = device_put_default(&NdArrayValue::from_vec_i32(vec![3, -3, -3, -3])).unwrap();
    let r = f_rem.call2(&x, &y).unwrap();
    assert_device_platform(&r, "remainder_i32");
    assert_eq!(r.to_host().unwrap().storage(), &NdArrayStorage::I32(vec![2, -2, -1, 0]));

    let f_fmod = jit(|args: &[CoreIrValue]| Ok(vec![jnp::fmod(&args[0], &args[1])?]));
    let fm = f_fmod.call2(&x, &y).unwrap();
    assert_device_platform(&fm, "fmod_i32");
    assert_eq!(fm.to_host().unwrap().storage(), &NdArrayStorage::I32(vec![-1, 1, -1, 0]));

    let f_land = jit(|args: &[CoreIrValue]| Ok(vec![jnp::logical_and(&args[0], &args[1])?]));
    let l1 = device_put_default(&NdArrayValue::from_vec_i32(vec![2, 0, -5])).unwrap();
    let l2 = device_put_default(&NdArrayValue::from_vec_i32(vec![1, 1, 0])).unwrap();
    let la = f_land.call2(&l1, &l2).unwrap();
    assert_device_platform(&la, "logical_and_i32");
    assert_eq!(la.to_host().unwrap().storage(), &NdArrayStorage::Bool(vec![true, false, false]));
}

#[test]
fn gpu_jit_kernels_lower_to_valid_stablehlo() {
    use jax::_src::core::ShapedArray;
    use jax::_src::dtypes::DType;
    use num_bigint::BigInt;

    let shaped = |dims: &[usize], dt: DType| {
        ShapedArray::new(dims.iter().map(|&d| BigInt::from(d)).collect(), dt, false)
    };
    let s4_f32 = shaped(&[4], DType::Float32);
    let s3_f32 = shaped(&[3], DType::Float32);
    let s4_i32 = shaped(&[4], DType::Int32);

    let cases = [
        (
            "poly",
            jit(|args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
                let x = &args[0];
                let x2 = jnp::multiply(x, x)?;
                let two_x = jnp::multiply(&jnp::scalar_f32(2.0), x)?;
                let sum = jnp::add(&jnp::add(&x2, &two_x)?, &jnp::scalar_f32(1.0))?;
                Ok(vec![jnp::multiply(&sum, &jnp::scalar_f32(0.5))?])
            })
            .lower(std::slice::from_ref(&s4_f32))
            .unwrap(),
        ),
        (
            "where",
            jit(|args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
                let cond = jnp::greater(&args[0], &jnp::scalar_f32(0.0))?;
                Ok(vec![jnp::where_(&cond, &args[0], &args[1])?])
            })
            .lower(&[s4_f32.clone(), s4_f32.clone()])
            .unwrap(),
        ),
        (
            "pad_rev",
            jit(|args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
                let padded = lax::pad(&args[0], &jnp::scalar_f32(-1.0), &[(1, 1, 0)])?;
                Ok(vec![lax::rev(&padded, &[0])?])
            })
            .lower(std::slice::from_ref(&s3_f32))
            .unwrap(),
        ),
        (
            "sort",
            jit(|args: &[CoreIrValue]| lax::sort(args, 0, true, 1))
                .lower(std::slice::from_ref(&s4_f32))
                .unwrap(),
        ),
        (
            "vmap_grad_relu",
            jit(vmap(grad(|args: &[CoreIrValue]| {
                let out = jax::_src::nn::functions::relu(&args[0]).map_err(CoreIrError::Source)?;
                Ok(vec![out])
            })))
            .lower(std::slice::from_ref(&s3_f32))
            .unwrap(),
        ),
        (
            "true_divide_i32",
            jit(|args: &[CoreIrValue]| Ok(vec![jnp::true_divide(&args[0], &args[1])?]))
                .lower(&[s4_i32.clone(), s4_i32.clone()])
                .unwrap(),
        ),
        (
            "remainder_i32",
            jit(|args: &[CoreIrValue]| Ok(vec![jnp::remainder(&args[0], &args[1])?]))
                .lower(&[s4_i32.clone(), s4_i32.clone()])
                .unwrap(),
        ),
        (
            "fmod_i32",
            jit(|args: &[CoreIrValue]| Ok(vec![jnp::fmod(&args[0], &args[1])?]))
                .lower(&[s4_i32.clone(), s4_i32.clone()])
                .unwrap(),
        ),
        (
            "logical_and_i32",
            jit(|args: &[CoreIrValue]| Ok(vec![jnp::logical_and(&args[0], &args[1])?]))
                .lower(&[s4_i32.clone(), s4_i32.clone()])
                .unwrap(),
        ),
    ];

    for (name, mlir) in &cases {
        // Verify every stablehlo.select operand has a matching tensor shape
        let mut types = std::collections::HashMap::new();
        for line in mlir.lines() {
            let t = line.trim();
            if let Some(params) = t
                .strip_prefix("func.func public @main(")
                .and_then(|s| s.split_once(") -> ").map(|(p, _)| p))
            {
                for param in params.split(", ") {
                    if let Some((arg, ty)) = param.split_once(": ") {
                        types.insert(arg.trim().to_owned(), ty.trim().to_owned());
                    }
                }
            }
            if let Some((lhs, rhs)) = t.split_once(" = ") {
                if let Some((_, ty)) = rhs.rsplit_once(" : ") {
                    let res_ty = ty
                        .split(" -> ")
                        .last()
                        .unwrap()
                        .split(", ")
                        .last()
                        .unwrap()
                        .trim();
                    types.insert(lhs.trim().to_owned(), res_ty.to_owned());
                }
            }
            if let Some(rest) = t.split_once(" = stablehlo.select ").map(|(_, r)| r) {
                let (ops, _) = rest.split_once(" : ").unwrap();
                let ops: Vec<&str> = ops.split(", ").map(str::trim).collect();
                assert_eq!(ops.len(), 3, "{name}: bad select line: {t}");
                let t_true = types.get(ops[1]).unwrap_or_else(|| panic!("{name}: unknown {}: {t}", ops[1]));
                let t_false = types.get(ops[2]).unwrap_or_else(|| panic!("{name}: unknown {}: {t}", ops[2]));
                assert_eq!(
                    t_true, t_false,
                    "{name}: stablehlo.select operand mismatch ({t_true} vs {t_false}):\n{mlir}"
                );
            }
        }
        assert!(
            !mlir.contains(": tensor<4xi1>, tensor<i32>"),
            "{name} emitted mismatched stablehlo.select operand types:\n{mlir}"
        );
        assert!(
            !mlir.contains("stablehlo.pad ") && !mlir.contains("stablehlo.reverse "),
            "{name} emitted invalid unquoted stablehlo.pad/reverse syntax:\n{mlir}"
        );
    }
}

#[test]
fn gpu_heavy_matmul_and_batched_compute() {
    if !has_plugin() {
        return;
    }
    const N: usize = 4096;
    const ITERS: usize = 150;
    let elems = N * N;

    let a_host = NdArrayValue::from_storage(vec![N, N], NdArrayStorage::F32(vec![1.0; elems])).unwrap();
    let b_host = NdArrayValue::from_storage(vec![N, N], NdArrayStorage::F32(vec![0.5; elems])).unwrap();
    let a = device_put_default(&a_host).unwrap();
    let b = device_put_default(&b_host).unwrap();
    assert_device_platform(&a, "heavy_matmul_lhs");

    let f_mm = jit(|args: &[CoreIrValue]| Ok(vec![jnp::matmul(&args[0], &args[1])?]));

    // Warmup + correctness check
    let warm = f_mm.call2(&a, &b).unwrap();
    warm.block_until_ready().unwrap();
    assert_device_platform(&warm, "heavy_matmul_out");
    let expected = (N as f32) * 0.5;
    let vals = warm.as_f32_vec().unwrap();
    assert_eq!(vals.len(), elems);
    for &idx in &[0, elems / 2, elems - 1] {
        assert!(
            (vals[idx] - expected).abs() <= 1e-2,
            "heavy_matmul[{idx}]: actual={} expected={expected}",
            vals[idx]
        );
    }
    drop(vals);
    drop(warm);

    // Sustained GPU compute loop (4096x4096 matmul x ITERS)
    let flops_per_iter = 2.0_f64 * (N as f64) * (N as f64) * (N as f64);
    let t0 = std::time::Instant::now();
    for _ in 0..ITERS {
        let out = f_mm.call2(&a, &b).unwrap();
        out.block_until_ready().unwrap();
    }
    let elapsed_s = t0.elapsed().as_secs_f64();
    let ms_per_iter = (elapsed_s / ITERS as f64) * 1000.0;
    let tflops = (flops_per_iter * ITERS as f64) / (elapsed_s * 1e12);
    println!(
        "[heavy_matmul {N}x{N} x{ITERS}] total={elapsed_s:.2}s | {ms_per_iter:.2} ms/iter | {tflops:.2} TFLOP/s"
    );

    // Large batched autodiff: vmap(grad(sum(x * x))) on [4096, 4096]
    let f_vg = jit(vmap(grad(|args: &[CoreIrValue]| {
        let sq = jnp::multiply(&args[0], &args[0])?;
        Ok(vec![lax::reduce_sum(&sq, &[0])?])
    })));
    let x_host = NdArrayValue::from_storage(vec![N, N], NdArrayStorage::F32(vec![3.0; elems])).unwrap();
    let x = device_put_default(&x_host).unwrap();
    let g_warm = f_vg.call1(&x).unwrap();
    g_warm.block_until_ready().unwrap();
    assert_device_platform(&g_warm, "heavy_vmap_grad_out");
    let g_vals = g_warm.as_f32_vec().unwrap();
    assert_eq!(g_vals.len(), elems);
    for &idx in &[0, elems / 2, elems - 1] {
        assert!(
            (g_vals[idx] - 6.0).abs() <= 1e-3,
            "heavy_vmap_grad[{idx}]: actual={} expected=6.0",
            g_vals[idx]
        );
    }
    drop(g_vals);
    drop(g_warm);

    let tv = std::time::Instant::now();
    for _ in 0..30 {
        let g = f_vg.call1(&x).unwrap();
        g.block_until_ready().unwrap();
    }
    let vg_s = tv.elapsed().as_secs_f64();
    println!(
        "[heavy_vmap_grad {N}x{N} x30] total={vg_s:.2}s | {:.2} ms/iter",
        (vg_s / 30.0) * 1000.0
    );
}

#[test]
fn gpu_jit_gather_and_scatter() {
    if !has_plugin() {
        return;
    }
    clear_caches();
    let gather_fn = jit(|args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
        let indices = lax::iota(jax::_src::dtypes::DType::Int32, &[3, 1], 0)?;
        let gathered = lax::gather(
            &args[0],
            &indices,
            lax::GatherDimensionNumbers {
                offset_dims: vec![],
                collapsed_slice_dims: vec![0],
                start_index_map: vec![0],
                operand_batching_dims: vec![],
                start_indices_batching_dims: vec![],
            },
            &[1],
            lax::GatherScatterMode::PromiseInBounds,
        )?;
        Ok(vec![gathered])
    });
    let operand = device_put_default(&NdArrayValue::from_vec_f32(vec![10., 20., 30.])).unwrap();
    let gathered = gather_fn.call1(&operand).unwrap();
    gathered.block_until_ready().unwrap();
    assert_device_platform(&gathered, "gather");
    assert_close_f32(
        &gathered.as_f32_vec().unwrap(),
        &[10.0, 20.0, 30.0],
        1e-6,
        "gather",
    );

    let scatter_fn = jit(|args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
        let indices = lax::iota(jax::_src::dtypes::DType::Int32, &[3, 1], 0)?;
        let operand = jnp::subtract(&args[0], &args[0])?;
        let updates = lax::iota(jax::_src::dtypes::DType::Float32, &[3], 0)?;
        let scattered = lax::scatter(
            &operand,
            &indices,
            &updates,
            &lax::ScatterDimensionNumbers {
                update_window_dims: vec![],
                inserted_window_dims: vec![0],
                scatter_dims_to_operand_dims: vec![0],
                operand_batching_dims: vec![],
                scatter_indices_batching_dims: vec![],
            },
            lax::GatherScatterMode::Clip,
        )?;
        Ok(vec![scattered])
    });
    let target = device_put_default(&NdArrayValue::from_vec_f32(vec![0., 0., 0.])).unwrap();
    let scattered = scatter_fn.call1(&target).unwrap();
    scattered.block_until_ready().unwrap();
    assert_device_platform(&scattered, "scatter");
    assert_close_f32(
        &scattered.as_f32_vec().unwrap(),
        &[0.0, 1.0, 2.0],
        1e-6,
        "scatter",
    );
}

fn scalar_f32_aval() -> ShapedArray {
    ShapedArray::new(
        Vec::<num_bigint::BigInt>::new(),
        jax::_src::dtypes::DType::Float32,
        false,
    )
}

fn multiplying_branch(factor: f32) -> Jaxpr {
    let (jaxpr, _) = trace_to_jaxpr(
        move |args| {
            Ok(vec![jnp::multiply(
                &args[0],
                &jnp::array_from_f32(&[factor], &[])?,
            )?])
        },
        &[scalar_f32_aval()],
    )
    .unwrap();
    jaxpr
}

#[test]
fn gpu_jit_cond_and_while() {
    if !has_plugin() {
        return;
    }
    clear_caches();
    let false_jaxpr = multiplying_branch(10.0);
    let true_jaxpr = multiplying_branch(100.0);
    let cond_fn = jit(move |args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
        let pred = jnp::greater(&args[0], &jnp::array_from_f32(&[0.0], &[])?)?;
        lax::cond_on(
            &pred,
            std::slice::from_ref(&args[0]),
            &[false_jaxpr.clone(), true_jaxpr.clone()],
        )
    });
    for (input, expected) in [(-2.0f32, -20.0f32), (3.0, 300.0)] {
        let arg = device_put_default(
            &NdArrayValue::from_vec_f32(vec![input]).reshape(&[]).unwrap(),
        )
        .unwrap();
        let value = cond_fn.call1(&arg).unwrap();
        value.block_until_ready().unwrap();
        assert_device_platform(&value, "cond");
        assert_close_f32(&value.as_f32_vec().unwrap(), &[expected], 1e-6, "cond");
    }

    let (cond_jaxpr, _) = trace_to_jaxpr(
        |args| Ok(vec![jnp::less(&args[0], &jnp::array_from_f32(&[100.0], &[])?)?]),
        &[scalar_f32_aval()],
    )
    .unwrap();
    let (body_jaxpr, _) = trace_to_jaxpr(
        |args| Ok(vec![jnp::multiply(&args[0], &jnp::array_from_f32(&[2.0], &[])?)?]),
        &[scalar_f32_aval()],
    )
    .unwrap();
    let while_fn = jit(move |args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
        lax::while_loop(&cond_jaxpr, &body_jaxpr, 0, 0, std::slice::from_ref(&args[0]))
    });
    let start = device_put_default(&NdArrayValue::from_vec_f32(vec![3.0]).reshape(&[]).unwrap()).unwrap();
    let looped = while_fn.call1(&start).unwrap();
    looped.block_until_ready().unwrap();
    assert_device_platform(&looped, "while");
    assert_close_f32(&looped.as_f32_vec().unwrap(), &[192.0], 1e-6, "while");
}

#[test]
fn gpu_jit_take() {
    if !has_plugin() {
        return;
    }
    clear_caches();
    let f = jit(|args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
        Ok(vec![jnp::take(&args[0], &[0, -1, 5], Some(0))?])
    });
    let x = device_put_default(
        &NdArrayValue::from_vec_f32(vec![10., 20., 30.])
            .reshape(&[3, 1])
            .unwrap(),
    )
    .unwrap();
    let value = f.call1(&x).unwrap();
    value.block_until_ready().unwrap();
    assert_device_platform(&value, "take");
    let values = value.as_f32_vec().unwrap();
    assert_eq!(&values[..2], &[10.0, 30.0]);
    assert!(values[2].is_nan(), "out-of-bounds take should fill with NaN");
}

#[test]
fn gpu_jit_cumsum() {
    if !has_plugin() {
        return;
    }
    clear_caches();
    let f = jit(|args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
        Ok(vec![jnp::cumsum(&args[0], Some(0), None)?])
    });
    let x = device_put_default(&NdArrayValue::from_vec_f32(vec![1., 2., 3., 4.])).unwrap();
    let value = f.call1(&x).unwrap();
    value.block_until_ready().unwrap();
    assert_device_platform(&value, "cumsum");
    assert_close_f32(&value.as_f32_vec().unwrap(), &[1., 3., 6., 10.], 1e-6, "cumsum");
}

#[test]
fn gpu_jit_nonzero() {
    if !has_plugin() {
        return;
    }
    clear_caches();
    let f = jit(|args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
        let parts = jnp::nonzero(&args[0], Some(4), Some(9))?;
        Ok(vec![parts[0].clone()])
    });
    let x = device_put_default(
        &NdArrayValue::from_vec_f32(vec![0., 5., 0., 6., 0., 7.])
            .reshape(&[2, 3])
            .unwrap(),
    )
    .unwrap();
    let value = f.call1(&x).unwrap();
    value.block_until_ready().unwrap();
    assert_device_platform(&value, "nonzero");
    let host = value.to_host().unwrap();
    assert_eq!(host.storage(), &NdArrayStorage::I32(vec![0, 1, 1, 9]));
}

#[test]
fn gpu_jit_rankdata() {
    if !has_plugin() {
        return;
    }
    clear_caches();
    let f = jit(|args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
        Ok(vec![jax::scipy::stats::rankdata(&args[0], "average", Some(1))?])
    });
    let x = device_put_default(
        &NdArrayValue::from_vec_f32(vec![2., 3., 1., 1., 2., 1.])
            .reshape(&[3, 2])
            .unwrap(),
    )
    .unwrap();
    let value = f.call1(&x).unwrap();
    value.block_until_ready().unwrap();
    assert_device_platform(&value, "rankdata");
    assert_close_f32(
        &value.as_f32_vec().unwrap(),
        &[1.0, 2.0, 1.5, 1.5, 2.0, 1.0],
        1e-6,
        "rankdata",
    );
}

#[test]
fn gpu_jit_mode() {
    if !has_plugin() {
        return;
    }
    clear_caches();
    let f = jit(|args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
        let m = jax::scipy::stats::mode(&args[0], Some(1), "propagate", false).unwrap();
        Ok(vec![m.mode])
    });
    let x = device_put_default(
        &NdArrayValue::from_vec_i32(vec![2, 3, 1, 1, 2, 1])
            .reshape(&[3, 2])
            .unwrap(),
    )
    .unwrap();
    let value = f.call1(&x).unwrap();
    value.block_until_ready().unwrap();
    assert_device_platform(&value, "mode");
    assert_eq!(value.to_host().unwrap().storage(), &NdArrayStorage::I32(vec![2, 1, 1]));
}

#[test]
fn gpu_jit_cg() {
    if !has_plugin() {
        return;
    }
    clear_caches();
    // Solve [[4,1],[1,3]] x = [1,2] entirely on device through the CG while loop.
    let f = jit(|args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
        let matrix = jnp::reshape(&args[0], &[2, 2])?;
        let rhs = jnp::array_from_f32(&[1., 2.], &[2])?;
        let (solution, _) = jax::scipy::sparse::linalg::cg(&matrix, &rhs, 1e-5, 0., Some(20)).unwrap();
        Ok(vec![solution])
    });
    let packed = device_put_default(&NdArrayValue::from_vec_f32(vec![4., 1., 1., 3.])).unwrap();
    let value = f.call1(&packed).unwrap();
    value.block_until_ready().unwrap();
    assert_device_platform(&value, "cg");
    assert_close_f32(
        &value.as_f32_vec().unwrap(),
        &[0.090_909_09, 0.636_363_6],
        1e-5,
        "cg",
    );
}

#[test]
fn gpu_jit_bicgstab() {
    if !has_plugin() {
        return;
    }
    clear_caches();
    // Solve [[4,1,0],[1,3,1],[0,1,2]] x = [1,2,3] through the BiCGSTAB while loop.
    let f = jit(|args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, CoreIrError> {
        let matrix = jnp::reshape(&args[0], &[3, 3])?;
        let rhs = jnp::array_from_f32(&[1., 2., 3.], &[3])?;
        let (solution, _) = jax::scipy::sparse::linalg::bicgstab(&matrix, &rhs, 1e-6, 0.0, Some(30)).unwrap();
        Ok(vec![solution])
    });
    let packed = device_put_default(&NdArrayValue::from_vec_f32(vec![
        4., 1., 0., 1., 3., 1., 0., 1., 2.,
    ]))
    .unwrap();
    let value = f.call1(&packed).unwrap();
    value.block_until_ready().unwrap();
    assert_device_platform(&value, "bicgstab");
    assert_close_f32(
        &value.as_f32_vec().unwrap(),
        &[0.222_222_2, 0.111_111_1, 1.444_444_5],
        1e-4,
        "bicgstab",
    );
}
