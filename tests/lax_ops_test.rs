use std::sync::Arc;

use jax::_src::core::CoreIrValue;
use jax::_src::dtypes::DType;
use jax::_src::linear_util::{DebugInfo, ResultPaths, wrap_init};
use jax::lax::{self, DotDimensionNumbers};
use jax::{
    Array, GradOptions, JitOptions, array_val, as_array, default_array_provider, grad, jit, jvp,
    vmap,
};

fn arr_f64(shape: Vec<usize>, data: Vec<f64>) -> CoreIrValue {
    array_val(Array::from_vec_f64(shape, data).unwrap())
}

fn s_f64(v: f64) -> CoreIrValue {
    array_val(Array::from_scalar_f64(v))
}

fn s_i32(v: i32) -> CoreIrValue {
    array_val(Array::from_scalar_i32(v))
}

fn dbg(name: &str) -> DebugInfo {
    DebugInfo::new(
        name,
        format!("{name} lax_ops_test.rs:1"),
        None,
        ResultPaths::Unknown,
    )
}

fn assert_close(actual: &[f64], expected: &[f64], tol: f64) {
    assert_eq!(actual.len(), expected.len());
    for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (a - e).abs() <= tol,
            "mismatch at index {i}: actual={a}, expected={e}, diff={}",
            (a - e).abs()
        );
    }
}

#[test]
fn lax_reductions_cumulative_and_sort_with_grad_and_vmap() {
    let prov = default_array_provider();
    let x = arr_f64(vec![2, 3], vec![1.0, 4.0, 2.0, 3.0, 2.0, 5.0]);

    assert_close(
        &as_array(&lax::reduce_prod(&x, &[1]).unwrap())
            .unwrap()
            .to_f64_vec()
            .unwrap(),
        &[8.0, 30.0],
        1e-12,
    );
    assert_close(
        &as_array(&lax::reduce_max(&x, &[0]).unwrap())
            .unwrap()
            .to_f64_vec()
            .unwrap(),
        &[3.0, 4.0, 5.0],
        1e-12,
    );
    assert_close(
        &as_array(&lax::reduce_min(&x, &[1]).unwrap())
            .unwrap()
            .to_f64_vec()
            .unwrap(),
        &[1.0, 2.0],
        1e-12,
    );
    assert_eq!(
        as_array(&lax::argmax(&x, 1, DType::Int64).unwrap())
            .unwrap()
            .to_i64_vec()
            .unwrap(),
        vec![1, 2]
    );
    assert_eq!(
        as_array(&lax::argmin(&x, 1, DType::Int64).unwrap())
            .unwrap()
            .to_i64_vec()
            .unwrap(),
        vec![0, 1]
    );

    let bools = array_val(Array::from_vec_bool(vec![2, 2], vec![true, false, true, true]).unwrap());
    assert_eq!(
        as_array(&lax::reduce_and(&bools, &[1]).unwrap())
            .unwrap()
            .to_bool_vec()
            .unwrap(),
        vec![false, true]
    );
    assert_eq!(
        as_array(&lax::reduce_or(&bools, &[1]).unwrap())
            .unwrap()
            .to_bool_vec()
            .unwrap(),
        vec![true, true]
    );

    assert_close(
        &as_array(&lax::cumsum(&x, 1, false).unwrap())
            .unwrap()
            .to_f64_vec()
            .unwrap(),
        &[1.0, 5.0, 7.0, 3.0, 5.0, 10.0],
        1e-12,
    );
    assert_close(
        &as_array(&lax::cumprod(&x, 1, false).unwrap())
            .unwrap()
            .to_f64_vec()
            .unwrap(),
        &[1.0, 4.0, 8.0, 3.0, 6.0, 30.0],
        1e-12,
    );
    assert_close(
        &as_array(&lax::cummax(&x, 1, false).unwrap())
            .unwrap()
            .to_f64_vec()
            .unwrap(),
        &[1.0, 4.0, 4.0, 3.0, 3.0, 5.0],
        1e-12,
    );
    assert_close(
        &as_array(&lax::cummin(&x, 1, false).unwrap())
            .unwrap()
            .to_f64_vec()
            .unwrap(),
        &[1.0, 1.0, 1.0, 3.0, 2.0, 2.0],
        1e-12,
    );
    assert_close(
        &as_array(&lax::sort(&x, 1).unwrap())
            .unwrap()
            .to_f64_vec()
            .unwrap(),
        &[1.0, 2.0, 4.0, 2.0, 3.0, 5.0],
        1e-12,
    );

    // grad of cumsum weighted sum + reduce_max + reduce_prod
    let v = arr_f64(vec![3], vec![2.0, 5.0, 3.0]);
    let f_red = wrap_init(
        "f_red",
        Arc::new(|args, _kw| {
            let cs = lax::cumsum(&args[0], 0, false)?;
            let s1 = lax::reduce_sum(&cs, &[0])?;
            let mx = lax::reduce_max(&args[0], &[0])?;
            let pr = lax::reduce_prod(&args[0], &[0])?;
            lax::add(&lax::add(&s1, &mx)?, &pr)
        }),
        None,
        dbg("f_red"),
    );
    let (g, _) = grad(
        &f_red,
        std::slice::from_ref(&v),
        &GradOptions::default(),
        prov.clone(),
    )
    .unwrap();
    // d/dv sum(cumsum(v)) = [3, 2, 1]; d/dv max(v) = [0, 1, 0]; d/dv prod(v) = [15, 6, 10]
    assert_close(
        &as_array(&g[0]).unwrap().to_f64_vec().unwrap(),
        &[18.0, 9.0, 11.0],
        1e-12,
    );

    // vmap(cumsum)
    let f_cs = wrap_init(
        "f_cs",
        Arc::new(|args, _kw| lax::cumsum(&args[0], 0, false)),
        None,
        dbg("f_cs"),
    );
    let vm_cs = vmap(
        &f_cs,
        std::slice::from_ref(&x),
        &[Some(0)],
        &[Some(0)],
        None,
        None,
        prov.as_ref(),
    )
    .unwrap();
    assert_close(
        &as_array(&vm_cs).unwrap().to_f64_vec().unwrap(),
        &[1.0, 5.0, 7.0, 3.0, 5.0, 10.0],
        1e-12,
    );
}

#[test]
fn lax_dot_general_slicing_and_pad_with_grad_and_vmap() {
    let prov = default_array_provider();

    // dot_general: matmul + batched matmul + AD + vmap
    let a = arr_f64(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let b = arr_f64(vec![3, 2], vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0]);
    let dn_mm = DotDimensionNumbers::new(vec![1], vec![0], vec![], vec![]);
    let c = lax::dot_general(&a, &b, dn_mm.clone()).unwrap();
    assert_eq!(as_array(&c).unwrap().shape(), &[2, 2]);
    assert_close(
        &as_array(&c).unwrap().to_f64_vec().unwrap(),
        &[58.0, 64.0, 139.0, 154.0],
        1e-12,
    );

    let f_dot = wrap_init(
        "f_dot",
        Arc::new({
            let dn = dn_mm.clone();
            move |args, _kw| {
                let prod = lax::dot_general(&args[0], &args[1], dn.clone())?;
                lax::reduce_sum(&prod, &[0, 1])
            }
        }),
        None,
        dbg("f_dot"),
    );
    let (g_dot, _) = grad(
        &f_dot,
        &[a.clone(), b.clone()],
        &GradOptions {
            argnums: vec![0, 1],
            ..Default::default()
        },
        prov.clone(),
    )
    .unwrap();
    // d/dA sum(A @ B) = ones @ B^T => each row = sum of rows of B^T = [15, 19, 23]
    assert_close(
        &as_array(&g_dot[0]).unwrap().to_f64_vec().unwrap(),
        &[15.0, 19.0, 23.0, 15.0, 19.0, 23.0],
        1e-12,
    );
    // d/dB sum(A @ B) = A^T @ ones => col sum of A^T = [5, 7, 9] duplicated across cols
    assert_close(
        &as_array(&g_dot[1]).unwrap().to_f64_vec().unwrap(),
        &[5.0, 5.0, 7.0, 7.0, 9.0, 9.0],
        1e-12,
    );

    // vmap over LHS of dot_general
    let ba = arr_f64(
        vec![2, 2, 3],
        vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0],
    );
    let f_mm = wrap_init(
        "f_mm",
        Arc::new({
            let dn = dn_mm;
            move |args, _kw| lax::dot_general(&args[0], &args[1], dn.clone())
        }),
        None,
        dbg("f_mm"),
    );
    let vm_mm = vmap(
        &f_mm,
        &[ba, b.clone()],
        &[Some(0), None],
        &[Some(0)],
        None,
        None,
        prov.as_ref(),
    )
    .unwrap();
    assert_eq!(as_array(&vm_mm).unwrap().shape(), &[2, 2, 2]);
    assert_close(
        &as_array(&vm_mm).unwrap().to_f64_vec().unwrap(),
        &[7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 16.0, 18.0],
        1e-12,
    );

    // Slicing: slice, dynamic_slice, dynamic_update_slice, gather, scatter_add, pad + grad + vmap
    let xs = arr_f64(vec![5], vec![10.0, 20.0, 30.0, 40.0, 50.0]);
    let s1 = lax::slice_in_dim(&xs, Some(1), Some(-1), 2, 0).unwrap();
    assert_close(
        &as_array(&s1).unwrap().to_f64_vec().unwrap(),
        &[20.0, 40.0],
        1e-12,
    );

    let f_slc = wrap_init(
        "f_slc",
        Arc::new(|args, _kw| {
            let x = &args[0];
            let d = lax::dynamic_slice(x, &[s_i32(1)], &[3])?;
            let upd = lax::dynamic_update_slice(x, &lax::mul(&d, &s_f64(2.0))?, &[s_i32(0)])?;
            let idx = array_val(Array::from_vec_i32(vec![2], vec![0, 4]).unwrap());
            let g = lax::gather(&upd, &idx, 0)?;
            let pd = lax::pad(&g, &args[1], &[(1, 1, 0)])?;
            lax::reduce_sum(&pd, &[0])
        }),
        None,
        dbg("f_slc"),
    );
    let (g_slc, _) = grad(
        &f_slc,
        &[xs.clone(), s_f64(3.0)],
        &GradOptions {
            argnums: vec![0, 1],
            ..Default::default()
        },
        prov.clone(),
    )
    .unwrap();
    // idx 0 receives 2*x[1], idx 4 receives x[4], pad_val contributes 2 elements => d/dx=[0, 2, 0, 0, 1], d/d_padval=2
    assert_close(
        &as_array(&g_slc[0]).unwrap().to_f64_vec().unwrap(),
        &[0.0, 2.0, 0.0, 0.0, 1.0],
        1e-12,
    );
    assert_close(
        &as_array(&g_slc[1]).unwrap().to_f64_vec().unwrap(),
        &[2.0],
        1e-12,
    );

    // scatter_add transpose = gather
    let base = arr_f64(vec![4], vec![0.0; 4]);
    let idx = array_val(Array::from_vec_i32(vec![3], vec![1, 3, 1]).unwrap());
    let up = arr_f64(vec![3], vec![2.0, 5.0, 7.0]);
    let sc = lax::scatter_add(&base, &idx, &up, 0).unwrap();
    assert_close(
        &as_array(&sc).unwrap().to_f64_vec().unwrap(),
        &[0.0, 9.0, 0.0, 5.0],
        1e-12,
    );

    // vmap(pad)
    let mat = arr_f64(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    let f_pad = wrap_init(
        "f_pad",
        Arc::new(|args, _kw| lax::pad(&args[0], &s_f64(-1.0), &[(1, 1, 0)])),
        None,
        dbg("f_pad"),
    );
    let vm_pad = vmap(
        &f_pad,
        std::slice::from_ref(&mat),
        &[Some(0)],
        &[Some(0)],
        None,
        None,
        prov.as_ref(),
    )
    .unwrap();
    assert_eq!(as_array(&vm_pad).unwrap().shape(), &[2, 4]);
    assert_close(
        &as_array(&vm_pad).unwrap().to_f64_vec().unwrap(),
        &[-1.0, 1.0, 2.0, -1.0, -1.0, 3.0, 4.0, -1.0],
        1e-12,
    );
}

#[test]
fn lax_control_flow_cond_switch_while_fori_scan_with_jit_grad_and_vmap() {
    let prov = default_array_provider();

    // cond + switch + grad(cond)
    let f_cond = wrap_init(
        "f_cond",
        Arc::new(|args, _kw| {
            let pred = &args[0];
            let x = &args[1];
            let outs = lax::cond(
                pred,
                Arc::new(|ops| Ok(vec![lax::square(&ops[0])?])),
                Arc::new(|ops| Ok(vec![lax::mul(&ops[0], &s_f64(5.0))?])),
                std::slice::from_ref(x),
            )?;
            Ok(Arc::clone(&outs[0]))
        }),
        None,
        dbg("f_cond"),
    );
    let (g_true, _) = grad(
        &f_cond,
        &[array_val(Array::from_scalar_bool(true)), s_f64(3.0)],
        &GradOptions {
            argnums: vec![1],
            ..Default::default()
        },
        prov.clone(),
    )
    .unwrap();
    assert_close(
        &as_array(&g_true[0]).unwrap().to_f64_vec().unwrap(),
        &[6.0],
        1e-12,
    );

    let (g_false, _) = grad(
        &f_cond,
        &[array_val(Array::from_scalar_bool(false)), s_f64(3.0)],
        &GradOptions {
            argnums: vec![1],
            ..Default::default()
        },
        prov.clone(),
    )
    .unwrap();
    assert_close(
        &as_array(&g_false[0]).unwrap().to_f64_vec().unwrap(),
        &[5.0],
        1e-12,
    );

    // switch with 3 branches
    let sw_out = lax::switch(
        &s_i32(1),
        &[
            Arc::new(|ops| Ok(vec![lax::add(&ops[0], &s_f64(1.0))?])),
            Arc::new(|ops| Ok(vec![lax::mul(&ops[0], &s_f64(10.0))?])),
            Arc::new(|ops| Ok(vec![lax::neg(&ops[0])?])),
        ],
        &[s_f64(4.0)],
    )
    .unwrap();
    assert_close(
        &as_array(&sw_out[0]).unwrap().to_f64_vec().unwrap(),
        &[40.0],
        1e-12,
    );

    // while_loop & fori_loop
    let w_out = lax::while_loop(
        Arc::new(|st| Ok(vec![lax::lt(&st[0], &s_i32(4))?])),
        Arc::new(|st| {
            Ok(vec![
                lax::add(&st[0], &s_i32(1))?,
                lax::add(&st[1], &s_f64(2.5))?,
            ])
        }),
        &[s_i32(0), s_f64(1.0)],
    )
    .unwrap();
    assert_eq!(as_array(&w_out[0]).unwrap().item_i64().unwrap(), 4);
    assert_close(
        &as_array(&w_out[1]).unwrap().to_f64_vec().unwrap(),
        &[11.0],
        1e-12,
    );

    let fi_out = lax::fori_loop(
        0,
        5,
        Arc::new(|i, st| {
            let fi = lax::convert_element_type(i, DType::Float64)?;
            Ok(vec![lax::add(&st[0], &fi)?])
        }),
        &[s_f64(0.0)],
    )
    .unwrap();
    assert_close(
        &as_array(&fi_out[0]).unwrap().to_f64_vec().unwrap(),
        &[10.0],
        1e-12,
    );

    // scan: c_{t+1} = c_t * 2 + x_t, y_t = c_{t+1}^2
    let f_scan = wrap_init(
        "f_scan",
        Arc::new(|args, _kw| {
            let (carry, ys) = lax::scan(
                Arc::new(|c, x| {
                    let next_c = lax::add(&lax::mul(&c[0], &s_f64(2.0))?, &x[0])?;
                    let y = lax::square(&next_c)?;
                    Ok((vec![next_c], vec![y]))
                }),
                &[args[0].clone()],
                &[args[1].clone()],
                None,
                false,
            )?;
            let s_ys = lax::reduce_sum(&ys[0], &[0])?;
            lax::add(&carry[0], &s_ys)
        }),
        None,
        dbg("f_scan"),
    );

    let init0 = s_f64(1.0);
    let xs0 = arr_f64(vec![3], vec![0.5, 1.5, -1.0]);
    // jvp(scan) & grad(scan) & jit(grad(scan))
    let (pv, tv, _) = jvp(
        &f_scan,
        &[init0.clone(), xs0.clone()],
        &[s_f64(1.0), arr_f64(vec![3], vec![0.0, 1.0, 0.0])],
        false,
        prov.as_ref(),
    )
    .unwrap();
    // Step 0: c1 = 2*1 + 0.5 = 2.5, y0 = 6.25
    // Step 1: c2 = 2*2.5 + 1.5 = 6.5, y1 = 42.25
    // Step 2: c3 = 2*6.5 - 1.0 = 12.0, y2 = 144.0 => out = 12 + 6.25 + 42.25 + 144 = 204.5
    assert_close(
        &as_array(&pv).unwrap().to_f64_vec().unwrap(),
        &[204.5],
        1e-12,
    );

    let (g_scan, _) = grad(
        &f_scan,
        &[init0.clone(), xs0.clone()],
        &GradOptions {
            argnums: vec![0, 1],
            ..Default::default()
        },
        prov.clone(),
    )
    .unwrap();
    // Exact directional derivative dot check: dot(g, tangent) == tv
    let g0 = as_array(&g_scan[0]).unwrap().item_f64().unwrap();
    let g1 = as_array(&g_scan[1]).unwrap().to_f64_vec().unwrap();
    assert_close(
        &[g0 * 1.0 + g1[1] * 1.0],
        &[as_array(&tv).unwrap().item_f64().unwrap()],
        1e-10,
    );

    // jit(scan)
    let jitted_scan = jit(
        f_scan.clone(),
        JitOptions::default(),
        prov.clone(),
        prov.clone(),
        prov.clone(),
    );
    let j_out = jitted_scan.call(&[init0.clone(), xs0.clone()]).unwrap();
    assert_close(
        &as_array(&j_out).unwrap().to_f64_vec().unwrap(),
        &[204.5],
        1e-12,
    );

    // vmap(scan) over batch size 2
    let inits_b = arr_f64(vec![2], vec![1.0, 2.0]);
    let xs_b = arr_f64(vec![2, 3], vec![0.5, 1.5, -1.0, 1.0, 0.0, 0.5]);
    let vm_scan = vmap(
        &f_scan,
        &[inits_b, xs_b],
        &[Some(0), Some(0)],
        &[Some(0)],
        None,
        None,
        prov.as_ref(),
    )
    .unwrap();
    // Batch 0 = 204.5; Batch 1: c1=5(y0=25), c2=10(y1=100), c3=20.5(y2=420.25) -> 20.5 + 25 + 100 + 420.25 = 565.75
    assert_close(
        &as_array(&vm_scan).unwrap().to_f64_vec().unwrap(),
        &[204.5, 565.75],
        1e-12,
    );

    // reverse=true and length=0 scan
    let (rev_c, rev_ys) = lax::scan(
        Arc::new(|c, x| {
            let nc = lax::add(&c[0], &x[0])?;
            Ok((vec![nc.clone()], vec![nc]))
        }),
        &[s_f64(0.0)],
        &[arr_f64(vec![3], vec![1.0, 2.0, 3.0])],
        None,
        true,
    )
    .unwrap();
    assert_close(
        &as_array(&rev_c[0]).unwrap().to_f64_vec().unwrap(),
        &[6.0],
        1e-12,
    );
    // Reverse running sums placed at original time positions: [6.0, 5.0, 3.0]
    assert_close(
        &as_array(&rev_ys[0]).unwrap().to_f64_vec().unwrap(),
        &[6.0, 5.0, 3.0],
        1e-12,
    );

    let (e_c, e_ys) = lax::scan(
        Arc::new(|c, x| Ok((vec![lax::add(&c[0], &x[0])?], vec![x[0].clone()]))),
        &[s_f64(7.0)],
        &[array_val(Array::zeros(&[0], DType::Float64).unwrap())],
        Some(0),
        false,
    )
    .unwrap();
    assert_close(
        &as_array(&e_c[0]).unwrap().to_f64_vec().unwrap(),
        &[7.0],
        1e-12,
    );
    assert_eq!(as_array(&e_ys[0]).unwrap().shape(), &[0]);
}
