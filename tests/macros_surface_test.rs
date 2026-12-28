//! Integration tests for R-10 & R-11: equivalence across function, bang-macro,
//! and attribute-macro transformation forms, stacked decorator order, single
//! left-to-right argument evaluation, and compile-time syntax diagnostics.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use jax::{
    GradOptions, JaxCallable, JitOptions, RematOptions, VmapOptions, checkpoint,
    checkpoint_with_options, custom_jvp, custom_vjp, grad, grad_with_options, jit,
    jit_with_options, remat, remat_with_options, value_and_grad, value_and_grad_with_options, vmap,
    vmap_with_options,
};
use jax::_src::api::make_jaxpr;
use jax::_src::core::{CoreIrError, CoreIrValue, ShapedArray};
use jax::_src::dtypes::DType;
use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
use jax::_src::interpreters::mlir::lower_jaxpr_to_stablehlo;
use jax::_src::lax::eval::value_as_ndarray_host;
use jax::numpy::{add, multiply};
use num_bigint::BigInt;

fn shaped(dims: &[usize], dtype: DType) -> ShapedArray {
    ShapedArray::new(
        dims.iter().map(|&d| BigInt::from(d)).collect(),
        dtype,
        false,
    )
}

fn host_f32(dims: &[usize], data: Vec<f32>) -> CoreIrValue {
    let arr = NdArrayValue::from_storage(dims.to_vec(), NdArrayStorage::F32(data)).unwrap();
    Arc::new(arr) as CoreIrValue
}

fn f32_values(val: &CoreIrValue) -> Vec<f32> {
    let arr = value_as_ndarray_host(val).unwrap();
    match arr.storage() {
        NdArrayStorage::F32(v) => v.clone(),
        other => panic!("expected F32 storage, got {other:?}"),
    }
}

fn assert_close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len(), "length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (a - e).abs() <= 1e-5,
            "mismatch at index {i}: actual={a}, expected={e}"
        );
    }
}

fn raw_square(args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
    Ok(vec![multiply(&args[0], &args[0])?])
}

fn raw_xy_plus_y2(args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
    let xy = multiply(&args[0], &args[1])?;
    let y2 = multiply(&args[1], &args[1])?;
    Ok(vec![add(&xy, &y2)?])
}

// ---------------------------------------------------------------------------
// Attribute-decorated functions
// ---------------------------------------------------------------------------

#[jax::jit]
fn attr_jit_square(args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
    raw_square(args)
}

#[jax::jit(module_name = "macro_surface_jit")]
fn attr_jit_square_named(args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
    raw_square(args)
}

#[jax::grad]
fn attr_grad_square(args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
    raw_square(args)
}

#[jax::grad(argnums = 1)]
fn attr_grad_y(args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
    raw_xy_plus_y2(args)
}

#[jax::value_and_grad]
fn attr_value_and_grad_square(args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
    raw_square(args)
}

#[jax::vmap]
fn attr_vmap_square(args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
    raw_square(args)
}

#[jax::remat]
fn attr_remat_square(args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
    raw_square(args)
}

#[jax::checkpoint]
fn attr_checkpoint_square(args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
    raw_square(args)
}

#[jax::custom_jvp]
fn attr_custom_jvp_square(args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
    raw_square(args)
}

#[jax::custom_vjp]
fn attr_custom_vjp_square(args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
    raw_square(args)
}

// Stacked decorators (R-11): outermost wraps innermost, matching Python order.
#[jax::jit]
#[jax::grad]
fn attr_jit_of_grad_square(args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
    raw_square(args)
}

#[jax::vmap]
#[jax::grad]
fn attr_vmap_of_grad_square(args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
    raw_square(args)
}

#[jax::grad]
#[jax::vmap]
fn attr_grad_of_vmap_square(args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
    raw_square(args)
}

#[jax::jit]
#[jax::vmap]
#[jax::grad]
fn attr_jit_vmap_grad_square(args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
    raw_square(args)
}

#[jax::grad]
#[jax::checkpoint]
fn attr_grad_of_checkpoint_square(args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
    raw_square(args)
}

// ---------------------------------------------------------------------------
// R-10: Equivalence across function, bang-macro, and attribute forms
// ---------------------------------------------------------------------------

#[test]
fn jit_three_forms_produce_identical_jaxpr_and_stablehlo() {
    let avals = [shaped(&[4], DType::Float32)];

    let fn_jitted = jit(raw_square);
    let macro_jitted = jax::macros::jit!(raw_square);

    let jaxpr_fn = make_jaxpr(|a| fn_jitted.call_values(a), &avals).unwrap();
    let jaxpr_macro = make_jaxpr(|a| macro_jitted.call_values(a), &avals).unwrap();
    let jaxpr_attr = make_jaxpr(attr_jit_square, &avals).unwrap();

    let mlir_fn = lower_jaxpr_to_stablehlo("square", &jaxpr_fn).unwrap();
    let mlir_macro = lower_jaxpr_to_stablehlo("square", &jaxpr_macro).unwrap();
    let mlir_attr = lower_jaxpr_to_stablehlo("square", &jaxpr_attr).unwrap();
    assert_eq!(mlir_fn, mlir_macro);
    assert_eq!(mlir_fn, mlir_attr);

    // Options form equivalence.
    let opts_fn = jit_with_options(
        raw_square,
        JitOptions::default().with_module_name("macro_surface_jit"),
    );
    let opts_macro = jax::macros::jit!(
        raw_square,
        JitOptions::default().with_module_name("macro_surface_jit"),
    );
    let jaxpr_opts_fn = make_jaxpr(|a| opts_fn.call_values(a), &avals).unwrap();
    let jaxpr_opts_macro = make_jaxpr(|a| opts_macro.call_values(a), &avals).unwrap();
    let jaxpr_opts_attr = make_jaxpr(attr_jit_square_named, &avals).unwrap();
    assert_eq!(
        lower_jaxpr_to_stablehlo("m", &jaxpr_opts_fn).unwrap(),
        lower_jaxpr_to_stablehlo("m", &jaxpr_opts_macro).unwrap()
    );
    assert_eq!(
        lower_jaxpr_to_stablehlo("m", &jaxpr_opts_fn).unwrap(),
        lower_jaxpr_to_stablehlo("m", &jaxpr_opts_attr).unwrap()
    );
}

#[test]
fn grad_and_value_and_grad_three_forms_match() {
    let x = host_f32(&[], vec![3.0]);

    let fn_out = grad(raw_square).call_values(std::slice::from_ref(&x)).unwrap();
    let macro_out = jax::macros::grad!(raw_square)
        .call_values(std::slice::from_ref(&x))
        .unwrap();
    let attr_out = attr_grad_square(std::slice::from_ref(&x)).unwrap();

    assert_close(&f32_values(&fn_out[0]), &[6.0]);
    assert_close(&f32_values(&macro_out[0]), &[6.0]);
    assert_close(&f32_values(&attr_out[0]), &[6.0]);

    // With argnums = 1 on f(x, y) = x*y + y^2 => df/dy = x + 2y = 3 + 10 = 13.
    let y = host_f32(&[], vec![5.0]);
    let args = [x.clone(), y];
    let fn_y = grad_with_options(raw_xy_plus_y2, GradOptions::default().with_argnum(1))
        .call_values(&args)
        .unwrap();
    let macro_y = jax::macros::grad!(raw_xy_plus_y2, GradOptions::default().with_argnum(1))
        .call_values(&args)
        .unwrap();
    let attr_y = attr_grad_y(&args).unwrap();
    assert_close(&f32_values(&fn_y[0]), &[13.0]);
    assert_close(&f32_values(&macro_y[0]), &[13.0]);
    assert_close(&f32_values(&attr_y[0]), &[13.0]);

    // value_and_grad across all 3 forms: value = 9.0, grad = 6.0.
    let vag_fn = value_and_grad(raw_square)
        .call_values(std::slice::from_ref(&x))
        .unwrap();
    let vag_macro = jax::macros::value_and_grad!(raw_square)
        .call_values(std::slice::from_ref(&x))
        .unwrap();
    let vag_attr = attr_value_and_grad_square(std::slice::from_ref(&x)).unwrap();

    for out in [&vag_fn, &vag_macro, &vag_attr] {
        assert_eq!(out.len(), 2);
        assert_close(&f32_values(&out[0]), &[9.0]);
        assert_close(&f32_values(&out[1]), &[6.0]);
    }

    // value_and_grad_with_options via bang macro.
    let vag_opts_fn = value_and_grad_with_options(raw_xy_plus_y2, GradOptions::default().with_argnum(1))
        .call_values(&args)
        .unwrap();
    let vag_opts_macro =
        jax::macros::value_and_grad!(raw_xy_plus_y2, GradOptions::default().with_argnum(1))
            .call_values(&args)
            .unwrap();
    assert_close(&f32_values(&vag_opts_fn[0]), &f32_values(&vag_opts_macro[0]));
    assert_close(&f32_values(&vag_opts_fn[1]), &f32_values(&vag_opts_macro[1]));
}

#[test]
fn vmap_remat_checkpoint_and_custom_derivatives_three_forms_match() {
    let xs = host_f32(&[4], vec![1.0, 2.0, 3.0, 4.0]);

    let vmap_fn = vmap(raw_square).call_values(std::slice::from_ref(&xs)).unwrap();
    let vmap_macro = jax::macros::vmap!(raw_square)
        .call_values(std::slice::from_ref(&xs))
        .unwrap();
    let vmap_attr = attr_vmap_square(std::slice::from_ref(&xs)).unwrap();
    for out in [&vmap_fn, &vmap_macro, &vmap_attr] {
        assert_close(&f32_values(&out[0]), &[1.0, 4.0, 9.0, 16.0]);
    }

    let vmap_opts_fn = vmap_with_options(raw_square, VmapOptions::default().with_in_axes([Some(0)]))
        .call_values(std::slice::from_ref(&xs))
        .unwrap();
    let vmap_opts_macro =
        jax::macros::vmap!(raw_square, VmapOptions::default().with_in_axes([Some(0)]))
            .call_values(std::slice::from_ref(&xs))
            .unwrap();
    assert_close(&f32_values(&vmap_opts_fn[0]), &f32_values(&vmap_opts_macro[0]));

    let x = host_f32(&[], vec![4.0]);

    for out in [
        remat(raw_square).call_values(std::slice::from_ref(&x)).unwrap(),
        jax::macros::remat!(raw_square)
            .call_values(std::slice::from_ref(&x))
            .unwrap(),
        attr_remat_square(std::slice::from_ref(&x)).unwrap(),
        remat_with_options(raw_square, RematOptions::default().with_prevent_cse(false))
            .call_values(std::slice::from_ref(&x))
            .unwrap(),
        jax::macros::remat!(raw_square, RematOptions::default().with_prevent_cse(false))
            .call_values(std::slice::from_ref(&x))
            .unwrap(),
        checkpoint(raw_square)
            .call_values(std::slice::from_ref(&x))
            .unwrap(),
        jax::macros::checkpoint!(raw_square)
            .call_values(std::slice::from_ref(&x))
            .unwrap(),
        attr_checkpoint_square(std::slice::from_ref(&x)).unwrap(),
        checkpoint_with_options(raw_square, RematOptions::default().with_prevent_cse(true))
            .call_values(std::slice::from_ref(&x))
            .unwrap(),
        jax::macros::checkpoint!(raw_square, RematOptions::default().with_prevent_cse(true))
            .call_values(std::slice::from_ref(&x))
            .unwrap(),
    ] {
        assert_close(&f32_values(&out[0]), &[16.0]);
    }

    for out in [
        custom_jvp(raw_square)
            .call_values(std::slice::from_ref(&x))
            .unwrap(),
        jax::macros::custom_jvp!(raw_square)
            .call_values(std::slice::from_ref(&x))
            .unwrap(),
        attr_custom_jvp_square(std::slice::from_ref(&x)).unwrap(),
        custom_vjp(raw_square)
            .call_values(std::slice::from_ref(&x))
            .unwrap(),
        jax::macros::custom_vjp!(raw_square)
            .call_values(std::slice::from_ref(&x))
            .unwrap(),
        attr_custom_vjp_square(std::slice::from_ref(&x)).unwrap(),
    ] {
        assert_close(&f32_values(&out[0]), &[16.0]);
    }
}

// ---------------------------------------------------------------------------
// R-11: Stacked decorator order preserves Python composition order
// ---------------------------------------------------------------------------

#[test]
fn stacked_jit_over_grad_matches_function_and_bang_forms() {
    let avals = [shaped(&[], DType::Float32)];

    let fn_composed = jit(grad(raw_square));
    let macro_composed = jax::macros::jit!(jax::macros::grad!(raw_square));

    let jaxpr_fn = make_jaxpr(|a| fn_composed.call_values(a), &avals).unwrap();
    let jaxpr_macro = make_jaxpr(|a| macro_composed.call_values(a), &avals).unwrap();
    let jaxpr_attr = make_jaxpr(attr_jit_of_grad_square, &avals).unwrap();

    let mlir_fn = lower_jaxpr_to_stablehlo("jit_grad", &jaxpr_fn).unwrap();
    let mlir_macro = lower_jaxpr_to_stablehlo("jit_grad", &jaxpr_macro).unwrap();
    let mlir_attr = lower_jaxpr_to_stablehlo("jit_grad", &jaxpr_attr).unwrap();
    assert_eq!(mlir_fn, mlir_macro);
    assert_eq!(mlir_fn, mlir_attr);

    // Concrete call parity across all 3 forms (succeeds identically when PJRT
    // CPU plugin is available, or returns matching error when absent).
    let x = host_f32(&[], vec![3.0]);
    let res_fn = fn_composed.call_values(std::slice::from_ref(&x));
    let res_macro = macro_composed.call_values(std::slice::from_ref(&x));
    let res_attr = attr_jit_of_grad_square(std::slice::from_ref(&x));
    match (res_fn, res_macro, res_attr) {
        (Ok(a), Ok(b), Ok(c)) => {
            assert_close(&f32_values(&a[0]), &[6.0]);
            assert_close(&f32_values(&b[0]), &[6.0]);
            assert_close(&f32_values(&c[0]), &[6.0]);
        }
        (Err(a), Err(b), Err(c)) => {
            assert_eq!(a.to_string(), b.to_string());
            assert_eq!(a.to_string(), c.to_string());
        }
        other => panic!("divergent results across 3 jit(grad(f)) forms: {other:?}"),
    }
}

#[test]
fn stacked_vmap_grad_proves_non_commutative_decorator_order() {
    let xs = host_f32(&[4], vec![1.0, 2.0, 3.0, 4.0]);

    // vmap(grad(square)) on 1D vector: grad sees scalar per lane, vmap maps => [2, 4, 6, 8].
    let fn_vg = vmap(grad(raw_square))
        .call_values(std::slice::from_ref(&xs))
        .unwrap();
    let macro_vg = jax::macros::vmap!(jax::macros::grad!(raw_square))
        .call_values(std::slice::from_ref(&xs))
        .unwrap();
    let attr_vg = attr_vmap_of_grad_square(std::slice::from_ref(&xs)).unwrap();

    for out in [&fn_vg, &macro_vg, &attr_vg] {
        assert_close(&f32_values(&out[0]), &[2.0, 4.0, 6.0, 8.0]);
    }

    // Reversed order grad(vmap(square)) on 1D vector MUST fail (non-scalar output),
    // proving #[jax::vmap] over #[jax::grad] != #[jax::grad] over #[jax::vmap].
    let fn_gv = grad(vmap(raw_square))
        .call_values(std::slice::from_ref(&xs))
        .expect_err("grad(vmap(f)) on vector must reject non-scalar output");
    let macro_gv = jax::macros::grad!(jax::macros::vmap!(raw_square))
        .call_values(std::slice::from_ref(&xs))
        .expect_err("grad!(vmap!(f)) on vector must reject non-scalar output");
    let attr_gv = attr_grad_of_vmap_square(std::slice::from_ref(&xs))
        .expect_err("#[grad] #[vmap] on vector must reject non-scalar output");
    assert_eq!(fn_gv.to_string(), macro_gv.to_string());
    assert_eq!(fn_gv.to_string(), attr_gv.to_string());

    // Three-level stack jit(vmap(grad(square))) traced via make_jaxpr.
    let avals = [shaped(&[4], DType::Float32)];
    let fn_jvg = jit(vmap(grad(raw_square)));
    let macro_jvg = jax::macros::jit!(jax::macros::vmap!(jax::macros::grad!(raw_square)));
    let mlir_fn = lower_jaxpr_to_stablehlo(
        "jvg",
        &make_jaxpr(|a| fn_jvg.call_values(a), &avals).unwrap(),
    )
    .unwrap();
    let mlir_macro = lower_jaxpr_to_stablehlo(
        "jvg",
        &make_jaxpr(|a| macro_jvg.call_values(a), &avals).unwrap(),
    )
    .unwrap();
    let mlir_attr = lower_jaxpr_to_stablehlo(
        "jvg",
        &make_jaxpr(attr_jit_vmap_grad_square, &avals).unwrap(),
    )
    .unwrap();
    assert_eq!(mlir_fn, mlir_macro);
    assert_eq!(mlir_fn, mlir_attr);

    // grad(checkpoint(square)) across all 3 forms.
    let x = host_f32(&[], vec![5.0]);
    let fn_gc = grad(checkpoint(raw_square))
        .call_values(std::slice::from_ref(&x))
        .unwrap();
    let macro_gc = jax::macros::grad!(jax::macros::checkpoint!(raw_square))
        .call_values(std::slice::from_ref(&x))
        .unwrap();
    let attr_gc = attr_grad_of_checkpoint_square(std::slice::from_ref(&x)).unwrap();
    for out in [&fn_gc, &macro_gc, &attr_gc] {
        assert_close(&f32_values(&out[0]), &[10.0]);
    }
}

// ---------------------------------------------------------------------------
// Single-evaluation and left-to-right order semantics in bang macros
// ---------------------------------------------------------------------------

#[test]
fn bang_macros_evaluate_arguments_once_in_exact_left_to_right_order() {
    let mut order = Vec::new();
    let _ = jax::macros::jit!(
        {
            order.push("jit_fun");
            raw_square
        },
        {
            order.push("jit_opts");
            JitOptions::default()
        }
    );
    let _ = jax::macros::grad!(
        {
            order.push("grad_fun");
            raw_square
        },
        {
            order.push("grad_opts");
            GradOptions::default()
        }
    );
    let _ = jax::macros::value_and_grad!(
        {
            order.push("vag_fun");
            raw_square
        },
        {
            order.push("vag_opts");
            GradOptions::default()
        }
    );
    let _ = jax::macros::vmap!(
        {
            order.push("vmap_fun");
            raw_square
        },
        {
            order.push("vmap_opts");
            VmapOptions::default()
        }
    );
    let _ = jax::macros::remat!(
        {
            order.push("remat_fun");
            raw_square
        },
        {
            order.push("remat_opts");
            RematOptions::default()
        }
    );
    let _ = jax::macros::checkpoint!(
        {
            order.push("ckpt_fun");
            raw_square
        },
        {
            order.push("ckpt_opts");
            RematOptions::default()
        }
    );
    let _ = jax::macros::custom_jvp!(
        {
            order.push("cjvp_fun");
            raw_square
        },
        {
            order.push("cjvp_rule");
            |p: (), _t: ()| p
        }
    );
    let _ = jax::macros::custom_vjp!(
        {
            order.push("cvjp_fun");
            raw_square
        },
        {
            order.push("cvjp_fwd");
            |x: ()| (x, ())
        },
        {
            order.push("cvjp_bwd");
            |_res: (), ct: ()| ct
        }
    );

    assert_eq!(
        order,
        vec![
            "jit_fun",
            "jit_opts",
            "grad_fun",
            "grad_opts",
            "vag_fun",
            "vag_opts",
            "vmap_fun",
            "vmap_opts",
            "remat_fun",
            "remat_opts",
            "ckpt_fun",
            "ckpt_opts",
            "cjvp_fun",
            "cjvp_rule",
            "cvjp_fun",
            "cvjp_fwd",
            "cvjp_bwd",
        ]
    );
}

// ---------------------------------------------------------------------------
// Compile-time syntax error diagnostics via real rustc
// ---------------------------------------------------------------------------

struct BuiltJax {
    library: PathBuf,
    dep_dirs: Vec<PathBuf>,
}

fn build_jax_offline(manifest_dir: &Path) -> BuiltJax {
    let output = Command::new("cargo")
        .current_dir(manifest_dir)
        .args([
            "build",
            "--offline",
            "--locked",
            "--lib",
            "--message-format=json-render-diagnostics",
        ])
        .output()
        .expect("invoke cargo build --lib");
    assert!(
        output.status.success(),
        "cargo build --lib failed:\n{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let mut library = None;
    let mut dep_dirs = BTreeSet::new();
    for line in String::from_utf8_lossy(&output.stdout).lines() {
        let Ok(msg) = serde_json::from_str::<serde_json::Value>(line) else {
            continue;
        };
        if msg.get("reason").and_then(serde_json::Value::as_str) != Some("compiler-artifact") {
            continue;
        }
        let is_jax = msg
            .get("target")
            .and_then(|t| t.get("name"))
            .and_then(serde_json::Value::as_str)
            == Some("jax");
        let Some(filenames) = msg.get("filenames").and_then(serde_json::Value::as_array) else {
            continue;
        };
        for filename in filenames.iter().filter_map(serde_json::Value::as_str) {
            let path = PathBuf::from(filename);
            let ext = path.extension().and_then(|e| e.to_str());
            if (matches!(ext, Some("rlib" | "rmeta" | "dll" | "dylib" | "so"))
                || filename.ends_with(".dll.a"))
                && let Some(parent) = path.parent()
            {
                dep_dirs.insert(parent.to_owned());
            }
            if ext == Some("rlib") && is_jax {
                library = Some(path);
            }
        }
    }
    BuiltJax {
        library: library.expect("jax rlib not reported by cargo"),
        dep_dirs: dep_dirs.into_iter().collect(),
    }
}

fn compile_inline_snippet(built: &BuiltJax, label: &str, code: &str, expected_err: Option<&str>) {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let src_path = std::env::temp_dir().join(format!(
        "rust-jax-macro-surface-{label}-{}-{stamp}.rs",
        std::process::id()
    ));
    let out_path = src_path.with_extension("rlib");
    std::fs::write(&src_path, code).expect("write temp snippet");

    let mut cmd = Command::new("rustc");
    cmd.arg("--edition=2024")
        .arg("--crate-type=lib")
        .arg(&src_path)
        .arg("--extern")
        .arg(format!("jax={}", built.library.display()));
    for dir in &built.dep_dirs {
        cmd.arg("-L").arg(format!("dependency={}", dir.display()));
    }
    let result = cmd.arg("-o").arg(&out_path).output().expect("invoke rustc");
    let stderr = String::from_utf8_lossy(&result.stderr);

    let _ = std::fs::remove_file(&src_path);
    let _ = std::fs::remove_file(&out_path);

    match expected_err {
        None => assert!(
            result.status.success(),
            "valid macro fixture `{label}` failed:\n{stderr}"
        ),
        Some(expected) => {
            assert!(
                !result.status.success(),
                "invalid macro fixture `{label}` unexpectedly compiled"
            );
            assert!(
                stderr.contains(expected),
                "fixture `{label}` did not emit `{expected}`:\n{stderr}"
            );
        }
    }
}

#[test]
fn compile_time_valid_and_invalid_macro_syntax_diagnostics() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let built = build_jax_offline(manifest_dir);

    // Valid external crate usage of attribute + bang macros together.
    compile_inline_snippet(
        &built,
        "valid_external",
        r#"
extern crate jax;
use jax::_src::core::{CoreIrError, CoreIrValue};

#[jax::jit]
#[jax::grad]
pub fn d_id(args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
    Ok(args.to_vec())
}

pub fn make_wrapped() {
    let _ = jax::macros::jit!(d_id);
}
"#,
        None,
    );

    // Invalid option key emits compile-time error.
    compile_inline_snippet(
        &built,
        "unknown_option",
        r#"
extern crate jax;
use jax::_src::core::{CoreIrError, CoreIrValue};

#[jax::jit(nonexistent_opt = 1)]
pub fn bad(args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
    Ok(args.to_vec())
}
"#,
        Some("unknown `jit` option `nonexistent_opt`"),
    );

    // Attribute on non-function emits compile-time error.
    compile_inline_snippet(
        &built,
        "non_function",
        r#"
extern crate jax;

#[jax::grad]
pub struct NotAFunction;
"#,
        Some("can only be applied to a function"),
    );

    // Wrong arity emits compile-time error.
    compile_inline_snippet(
        &built,
        "wrong_arity",
        r#"
extern crate jax;
use jax::_src::core::{CoreIrError, CoreIrValue};

#[jax::vmap]
pub fn bad() -> Result<Vec<CoreIrValue>, CoreIrError> {
    Ok(Vec::new())
}
"#,
        Some("taking one `&[CoreIrValue]` argument"),
    );

    // Invalid option on an inner stacked decorator emits compile-time error.
    compile_inline_snippet(
        &built,
        "invalid_inner_stacked",
        r#"
extern crate jax;
use jax::_src::core::{CoreIrError, CoreIrValue};

#[jax::jit]
#[jax::grad(argnum = 0, argnums = [0])]
pub fn bad(args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
    Ok(args.to_vec())
}
"#,
        Some("cannot specify both `argnum` and `argnums`"),
    );
}
