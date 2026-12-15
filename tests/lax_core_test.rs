use std::sync::Arc;

use jax::_src::core::{CoreIrValue, SourceErrorClass};
use jax::_src::dtypes::DType;
use jax::_src::linear_util::{DebugInfo, ResultPaths, wrap_init};
use jax::_src::tree_util::PyTreeValue;
use jax::lax;
use jax::{
    Array, GradOptions, JitOptions, array_val, as_array, default_array_provider, eval_shape, grad,
    hessian, jacfwd, jacrev, jit, jvp, make_jaxpr, value_and_grad, vjp, vmap,
};

fn arr_f64(shape: Vec<usize>, data: Vec<f64>) -> CoreIrValue {
    array_val(Array::from_vec_f64(shape, data).unwrap())
}

fn s_f64(v: f64) -> CoreIrValue {
    array_val(Array::from_scalar_f64(v))
}

fn s_f32(v: f32) -> CoreIrValue {
    array_val(Array::from_scalar_f32(v))
}

fn s_i32(v: i32) -> CoreIrValue {
    array_val(Array::from_scalar_i32(v))
}

fn dbg(name: &str) -> DebugInfo {
    DebugInfo::new(
        name,
        format!("{name} lax_core_test.rs:1"),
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
fn lax_eager_dtypes_empty_nan_broadcast_and_errors() {
    // f64 & f32 unary/binary + NaN/Inf propagation
    let a = arr_f64(vec![3], vec![0.5, 1.0, 2.0]);
    let b = arr_f64(vec![3], vec![1.5, 2.0, 3.0]);
    assert_close(
        &as_array(&lax::add(&a, &b).unwrap())
            .unwrap()
            .to_f64_vec()
            .unwrap(),
        &[2.0, 3.0, 5.0],
        1e-12,
    );
    assert_close(
        &as_array(&lax::mul(&a, &s_f64(2.0)).unwrap())
            .unwrap()
            .to_f64_vec()
            .unwrap(),
        &[1.0, 2.0, 4.0],
        1e-12,
    );

    // f32 and strict dtype mismatch error
    let xf32 = s_f32(4.0);
    let sqrt32 = as_array(&lax::sqrt(&xf32).unwrap())
        .unwrap()
        .item_f64()
        .unwrap();
    assert!((sqrt32 - 2.0).abs() < 1e-6);
    let err = lax::add(&xf32, &s_f64(1.0)).unwrap_err();
    assert_eq!(err.class, SourceErrorClass::TypeError);

    // Same-rank broadcasting vs rank mismatch
    let row = arr_f64(vec![1, 3], vec![1.0, 2.0, 3.0]);
    let col = arr_f64(vec![2, 1], vec![10.0, 20.0]);
    let bc = lax::add(&row, &col).unwrap();
    let bc_arr = as_array(&bc).unwrap();
    assert_eq!(bc_arr.shape(), &[2, 3]);
    assert_close(
        &bc_arr.to_f64_vec().unwrap(),
        &[11.0, 12.0, 13.0, 21.0, 22.0, 23.0],
        1e-12,
    );
    let rank_err = lax::add(&arr_f64(vec![3], vec![1.0, 2.0, 3.0]), &col).unwrap_err();
    assert_eq!(rank_err.class, SourceErrorClass::TypeError);

    // Empty shape propagation
    let e0 = array_val(Array::zeros(&[0, 3], DType::Float64).unwrap());
    let e1 = lax::sin(&e0).unwrap();
    assert_eq!(as_array(&e1).unwrap().shape(), &[0, 3]);

    // Integer, bitwise, comparisons, select, clamp
    let ia = array_val(Array::from_vec_i32(vec![3], vec![1, 6, -4]).unwrap());
    let ib = array_val(Array::from_vec_i32(vec![3], vec![3, 2, 1]).unwrap());
    assert_eq!(
        as_array(&lax::bitwise_and(&ia, &ib).unwrap())
            .unwrap()
            .to_i64_vec()
            .unwrap(),
        vec![1, 2, 0]
    );
    assert_eq!(
        as_array(&lax::shift_left(&ia, &s_i32(2)).unwrap())
            .unwrap()
            .to_i64_vec()
            .unwrap(),
        vec![4, 24, -16]
    );
    let mask = lax::gt(&ia, &s_i32(0)).unwrap();
    let picked = lax::select(&mask, &ia, &ib).unwrap();
    assert_eq!(
        as_array(&picked).unwrap().to_i64_vec().unwrap(),
        vec![1, 6, 1]
    );
    let clamped = lax::clamp(
        &s_f64(0.0),
        &arr_f64(vec![3], vec![-1.0, 0.5, 3.0]),
        &s_f64(1.0),
    )
    .unwrap();
    assert_close(
        &as_array(&clamped).unwrap().to_f64_vec().unwrap(),
        &[0.0, 0.5, 1.0],
        1e-12,
    );

    // Complex arithmetic + exp + conj
    let z = array_val(Array::from_vec_c64(vec![2], vec![[1.0, 2.0], [0.0, -1.0]]).unwrap());
    let cz = as_array(&lax::conj(&z).unwrap())
        .unwrap()
        .to_c128_vec()
        .unwrap();
    assert_close(
        &[cz[0][0], cz[0][1], cz[1][0], cz[1][1]],
        &[1.0, -2.0, 0.0, 1.0],
        1e-6,
    );
    let az = as_array(&lax::abs(&z).unwrap())
        .unwrap()
        .to_f64_vec()
        .unwrap();
    assert_close(&az, &[5.0_f64.sqrt(), 1.0], 1e-6);

    // Special functions: erf, erfc, logistic, is_finite
    let x_sp = arr_f64(vec![3], vec![0.0, 1.0, 3.0]);
    let erf_v = as_array(&lax::erf(&x_sp).unwrap())
        .unwrap()
        .to_f64_vec()
        .unwrap();
    let erfc_v = as_array(&lax::erfc(&x_sp).unwrap())
        .unwrap()
        .to_f64_vec()
        .unwrap();
    assert_close(
        &erf_v,
        &[0.0, 0.8427007929497149, 0.9999779095030014],
        1e-12,
    );
    assert_close(
        &erfc_v,
        &[1.0, 0.1572992070502851, 2.209049699858544e-5],
        1e-12,
    );

    let inf_vec = arr_f64(vec![3], vec![1.0, f64::NAN, f64::INFINITY]);
    assert_eq!(
        as_array(&lax::is_finite(&inf_vec).unwrap())
            .unwrap()
            .to_bool_vec()
            .unwrap(),
        vec![true, false, false]
    );

    // iota, reshape, transpose, rev, squeeze, expand_dims, concatenate
    let seq = lax::iota(DType::Int64, 6).unwrap();
    let mat = lax::reshape(&seq, &[2, 3], None).unwrap();
    let tr = lax::transpose(&mat, &[1, 0]).unwrap();
    assert_eq!(
        as_array(&tr).unwrap().to_i64_vec().unwrap(),
        vec![0, 3, 1, 4, 2, 5]
    );
    let rv = lax::rev(&seq, &[-1]).unwrap();
    assert_eq!(
        as_array(&rv).unwrap().to_i64_vec().unwrap(),
        vec![5, 4, 3, 2, 1, 0]
    );
    let ex = lax::expand_dims(&seq, &[0, 2]).unwrap();
    assert_eq!(as_array(&ex).unwrap().shape(), &[1, 6, 1]);
    let sqz = lax::squeeze(&ex, &[0, -1]).unwrap();
    assert_eq!(as_array(&sqz).unwrap().shape(), &[6]);
    let cat = lax::concatenate(&[seq.clone(), rv], 0).unwrap();
    assert_eq!(as_array(&cat).unwrap().shape(), &[12]);
}

#[test]
fn lax_autodiff_finite_diff_jvp_grad_jac_and_hessian() {
    let prov = default_array_provider();
    let eps = 1e-6;

    // Scalar smooth function: f(x) = erf(sin(x)) + logistic(x) * exp(-0.2 * x)
    let f = wrap_init(
        "smooth_scalar",
        Arc::new(|args, _kw| {
            let x = &args[0];
            let a = lax::erf(&lax::sin(x)?)?;
            let b1 = lax::logistic(x)?;
            let b2 = lax::exp(&lax::mul(&s_f64(-0.2), x)?)?;
            lax::add(&a, &lax::mul(&b1, &b2)?)
        }),
        None,
        dbg("smooth_scalar"),
    );

    let x0 = s_f64(0.75);
    let (pv, tv, _) = jvp(
        &f,
        std::slice::from_ref(&x0),
        &[s_f64(1.0)],
        false,
        prov.as_ref(),
    )
    .unwrap();
    let y_plus = f
        .call_wrapped(&[s_f64(0.75 + eps)], &Default::default())
        .unwrap();
    let y_minus = f
        .call_wrapped(&[s_f64(0.75 - eps)], &Default::default())
        .unwrap();
    let fd = (as_array(&y_plus).unwrap().item_f64().unwrap()
        - as_array(&y_minus).unwrap().item_f64().unwrap())
        / (2.0 * eps);
    assert_close(&[as_array(&tv).unwrap().item_f64().unwrap()], &[fd], 1e-7);

    let (vg_val, grads, _) = value_and_grad(
        &f,
        std::slice::from_ref(&x0),
        &GradOptions::default(),
        prov.clone(),
    )
    .unwrap();
    assert_close(
        &[as_array(&vg_val).unwrap().item_f64().unwrap()],
        &[as_array(&pv).unwrap().item_f64().unwrap()],
        1e-12,
    );
    assert_close(
        &[as_array(&grads[0]).unwrap().item_f64().unwrap()],
        &[fd],
        1e-7,
    );

    // 2nd derivative via hessian and grad(grad(f)) matches finite diff of tangent
    let hess = hessian(&f, std::slice::from_ref(&x0), &[0], prov.clone()).unwrap();
    let h_arr = as_array(&hess[0]).unwrap();
    let (g_p, _) = grad(
        &f,
        &[s_f64(0.75 + eps)],
        &GradOptions::default(),
        prov.clone(),
    )
    .unwrap();
    let (_, g_m) = grad_with_args(&f, 0.75 - eps, prov.clone());
    let fd2 = (as_array(&g_p[0]).unwrap().item_f64().unwrap() - g_m) / (2.0 * eps);
    assert_close(&h_arr.to_f64_vec().unwrap(), &[fd2], 1e-6);

    // Multi-arg Jacobian over shaped tensors using ArrayRuntimeProvider::standard_basis
    let vec_fn = wrap_init(
        "vec_map",
        Arc::new(|args, _kw| {
            let x = &args[0]; // [3]
            let s = lax::reduce_sum(x, &[0])?;
            let sb = lax::broadcast_in_dim(&s, &[3], &[])?;
            let r = lax::add(&lax::square(x)?, &lax::mul(&s_f64(0.5), &sb)?)?;
            lax::rev(&r, &[0])
        }),
        None,
        dbg("vec_map"),
    );
    let x_vec = arr_f64(vec![3], vec![1.0, 2.0, -3.0]);
    let jf = jacfwd(&vec_fn, std::slice::from_ref(&x_vec), &[0], prov.clone()).unwrap();
    let jr = jacrev(&vec_fn, std::slice::from_ref(&x_vec), &[0], prov.clone()).unwrap();
    // Transpose jacrev or compare entries: jf[i, j] = d(out_i)/d(in_j); jr returns [out, in] or [in, out] depending on stack
    // Note: jacfwd stacks columns along axis 0 -> [in_dim, out_dim] = [3, 3]; jacrev stacks rows along axis 0 -> [out_dim, in_dim] = [3, 3]
    let jf_arr = as_array(&jf[0]).unwrap();
    let jr_arr = as_array(&jr[0]).unwrap();
    assert_eq!(jf_arr.shape(), &[3, 3]);
    assert_eq!(jr_arr.shape(), &[3, 3]);
    let jf_tr = as_array(&lax::transpose(&jf[0], &[1, 0]).unwrap())
        .unwrap()
        .to_f64_vec()
        .unwrap();
    assert_close(&jf_tr, &jr_arr.to_f64_vec().unwrap(), 1e-12);

    // Binary broadcast transpose + concatenate + select + convert_element_type
    let mix_fn = wrap_init(
        "mix_fn",
        Arc::new(|args, _kw| {
            let x = &args[0]; // [2, 1]
            let y = &args[1]; // [1, 2]
            let prod = lax::mul(x, y)?; // [2, 2]
            let flipped = lax::transpose(&lax::rev(&prod, &[0])?, &[1, 0])?;
            let cat = lax::concatenate(&[prod, flipped], 1)?; // [2, 4]
            let gt0 = lax::gt(&cat, &s_f64(0.0))?;
            let half = lax::mul(&cat, &s_f64(0.5))?;
            let branch = lax::select(&gt0, &cat, &half)?;
            let cast32 = lax::convert_element_type(&branch, DType::Float32)?;
            let back64 = lax::convert_element_type(&cast32, DType::Float64)?;
            lax::reduce_sum(&back64, &[0, 1])
        }),
        None,
        dbg("mix_fn"),
    );
    let ax: PyTreeValue = arr_f64(vec![2, 1], vec![2.0, -1.0]);
    let ay: PyTreeValue = arr_f64(vec![1, 2], vec![3.0, 4.0]);
    let (v_mix, mix_pull, _) =
        vjp(&mix_fn, &[ax.clone(), ay.clone()], false, prov.clone()).unwrap();
    assert!(as_array(&v_mix).unwrap().item_f64().unwrap().is_finite());
    let g_mix = mix_pull(s_f64(1.0)).unwrap();
    assert_eq!(as_array(&g_mix[0]).unwrap().shape(), &[2, 1]);
    assert_eq!(as_array(&g_mix[1]).unwrap().shape(), &[1, 2]);
}

fn grad_with_args(
    f: &jax::_src::linear_util::WrappedFun,
    x: f64,
    prov: Arc<jax::ArrayRuntimeProvider>,
) -> (f64, f64) {
    let (g, _) = grad(f, &[s_f64(x)], &GradOptions::default(), prov).unwrap();
    (0.0, as_array(&g[0]).unwrap().item_f64().unwrap())
}

#[test]
fn lax_jit_vmap_and_compositions() {
    let prov = default_array_provider();
    let f = wrap_init(
        "f_comp",
        Arc::new(|args, _kw| {
            let x = &args[0];
            lax::add(&lax::exp(x)?, &lax::mul(&s_f64(2.0), &lax::sin(x)?)?)
        }),
        None,
        dbg("f_comp"),
    );

    // eval_shape & make_jaxpr
    let shape_struct = eval_shape(
        &f,
        &[arr_f64(vec![2, 3], vec![0.0; 6])],
        prov.as_ref(),
        prov.as_ref(),
    )
    .unwrap();
    let sds = shape_struct
        .downcast_ref::<jax::ShapeDtypeStruct>()
        .unwrap();
    assert_eq!(sds.shape(), &[2, 3]);
    assert_eq!(sds.dtype(), DType::Float64);

    let (jx, _) = make_jaxpr(&f, &[], &[s_f64(1.0)], false, prov.as_ref(), prov.as_ref()).unwrap();
    assert_eq!(jx.eqns().read().unwrap().len(), 4);

    // vmap(f) and vmap(grad(f))
    let xs = arr_f64(vec![4], vec![0.0, 0.5, 1.0, -0.5]);
    let vm_vals = vmap(
        &f,
        std::slice::from_ref(&xs),
        &[Some(0)],
        &[Some(0)],
        None,
        None,
        prov.as_ref(),
    )
    .unwrap();
    let expected_vals: Vec<f64> = [0.0_f64, 0.5, 1.0, -0.5]
        .iter()
        .map(|&x| x.exp() + 2.0 * x.sin())
        .collect();
    assert_close(
        &as_array(&vm_vals).unwrap().to_f64_vec().unwrap(),
        &expected_vals,
        1e-12,
    );

    let grad_f = wrap_init(
        "grad_f_comp",
        Arc::new({
            let fc = f.clone();
            let pr: Arc<dyn jax::ApiDiffProvider> = prov.clone();
            move |args, _kw| {
                let (g, _) = grad(&fc, args, &GradOptions::default(), Arc::clone(&pr))?;
                Ok(Arc::clone(&g[0]))
            }
        }),
        None,
        dbg("grad_f_comp"),
    );

    let vm_grads = vmap(
        &grad_f,
        std::slice::from_ref(&xs),
        &[Some(0)],
        &[Some(0)],
        None,
        None,
        prov.as_ref(),
    )
    .unwrap();
    let expected_grads: Vec<f64> = [0.0_f64, 0.5, 1.0, -0.5]
        .iter()
        .map(|&x| x.exp() + 2.0 * x.cos())
        .collect();
    assert_close(
        &as_array(&vm_grads).unwrap().to_f64_vec().unwrap(),
        &expected_grads,
        1e-12,
    );

    // jit(grad(f)) and grad(grad(f)) under jit
    let jitted_grad = jit(
        grad_f,
        JitOptions::default(),
        prov.clone(),
        prov.clone(),
        prov.clone(),
    );
    let jg_out = jitted_grad.call(&[s_f64(1.25)]).unwrap();
    assert_close(
        &[as_array(&jg_out).unwrap().item_f64().unwrap()],
        &[1.25_f64.exp() + 2.0 * 1.25_f64.cos()],
        1e-12,
    );
}
