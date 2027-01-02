use std::sync::Arc;

use jax::_src::abstract_arrays::dtype_config;
use jax::_src::api::{make_jaxpr, trace_to_jaxpr};
use jax::_src::array::{Array as NativeArray, PjrtElement};
use jax::_src::core::{Atom, CoreIrValue, ShapedArray};
use jax::_src::core_ops::{JaxValue, jax_val};
use jax::_src::dtypes::DType;
use jax::_src::interpreters::mlir::lower_jaxpr_to_stablehlo;
use jax::_src::interpreters::partial_eval::DynamicJaxprTracer;
use jax::_src::literals::{TypedFloat, TypedInt};
use jax::numpy as jnp;
use ndarray::{ArrayD, IxDyn};
use num_bigint::BigInt;

fn shaped(dims: &[usize], dtype: DType) -> ShapedArray {
    ShapedArray::new(
        dims.iter().map(|&d| BigInt::from(d)).collect(),
        dtype,
        false,
    )
}

#[path = "common/fixture.rs"]
mod fixture;
#[path = "common/absmax.rs"]
mod absmax;

fn spec() -> &'static serde_json::Value {
    &fixture::load_fixture()["operator_primitives"]
}

fn dims(name: &str) -> Vec<usize> {
    serde_json::from_value(spec()["inputs"][name]["shape"].clone()).unwrap()
}

macro_rules! data {
    ($key:literal, $ty:ty) => {{
        let values = serde_json::from_value(spec()["inputs"][$key]["values"].clone()).unwrap();
        ArrayD::<$ty>::from_shape_vec(IxDyn(&dims($key)), values).unwrap()
    }};
    ($key:literal) => { data!($key, f32) };
}

fn native(host: ArrayD<f32>) -> NativeArray {
    jax::_src::api::device_put_default(host.view()).unwrap()
}

fn value<T: PjrtElement>(host: ArrayD<T>) -> JaxValue {
    JaxValue::from(jnp::lax_numpy::asarray(jax::device_put_default(host.view()).unwrap()).unwrap())
}

fn f32_values(val: &CoreIrValue) -> Vec<f32> {
    jax::Array::from_core(val.clone()).unwrap().as_f32_vec().unwrap()
}

fn check(name: &str, actual: &[f32]) {
    let gold: Vec<f32> = serde_json::from_value(spec()["output"][name]["values"].clone()).unwrap();
    assert_eq!(actual, gold, "{name}");
}

fn scalars() -> (f32, f32, f32, f32) {
    serde_json::from_value(spec()["f32"].clone()).unwrap()
}

fn expected_primitives(case: &str) -> Vec<String> {
    let mode = if dtype_config().enable_x64 { "x64" } else { "x32" };
    serde_json::from_value(spec()[mode][case].clone()).unwrap()
}

fn prim_names(jaxpr: &jax::_src::core::Jaxpr) -> Vec<String> {
    jaxpr
        .eqns()
        .read()
        .unwrap()
        .iter()
        .map(|eqn| eqn.primitive().name().unwrap())
        .collect()
}

#[test]
fn traced_add_mul_operators_match_jnp_jaxpr_and_stablehlo_exact() {
    let in_avals = [shaped(&dims("x"), DType::Float32), shaped(&dims("x"), DType::Float32)];

    let expected_jaxpr = make_jaxpr(
        |args| {
            let s = jnp::add(&args[0], &args[1])?;
            Ok(vec![jnp::multiply(&s, &args[0])?])
        },
        &in_avals,
    )
    .unwrap();

    // Borrowed JaxValue operator chaining: (&a + &b) * &a
    let op_ref_jaxpr = make_jaxpr(
        |args| {
            let a = jax_val(&args[0]);
            let b = jax_val(&args[1]);
            Ok(vec![((&a + &b) * &a).into_core()?])
        },
        &in_avals,
    )
    .unwrap();

    // Owned JaxValue operator chaining: (a.clone() + b) * a
    let op_owned_jaxpr = make_jaxpr(
        |args| {
            let vals = JaxValue::from_slice(args);
            let a = vals[0].clone();
            let b = vals[1].clone();
            Ok(vec![((a.clone() + b) * a).into_core()?])
        },
        &in_avals,
    )
    .unwrap();

    assert_eq!(prim_names(&op_ref_jaxpr), prim_names(&expected_jaxpr));
    assert_eq!(prim_names(&op_owned_jaxpr), prim_names(&expected_jaxpr));
    assert_eq!(prim_names(&op_ref_jaxpr), expected_primitives("add_mul"));

    // Verify equation variable wiring on op_ref_jaxpr
    let eqns = op_ref_jaxpr.eqns().read().unwrap().clone();
    let add_out = eqns[0].outvars().read().unwrap()[0].clone();
    let mul_in0 = match &eqns[1].invars().read().unwrap()[0] {
        Atom::Var(v) => v.clone(),
        other => panic!("expected var, got {other:?}"),
    };
    assert!(add_out.same_identity(&mul_in0));

    let expected_mlir = lower_jaxpr_to_stablehlo("add_mul", &expected_jaxpr).unwrap();
    let op_ref_mlir = lower_jaxpr_to_stablehlo("add_mul", &op_ref_jaxpr).unwrap();
    let op_owned_mlir = lower_jaxpr_to_stablehlo("add_mul", &op_owned_jaxpr).unwrap();

    assert_eq!(op_ref_mlir, expected_mlir);
    assert_eq!(op_owned_mlir, expected_mlir);
}

#[test]
fn traced_all_five_operators_match_jnp_exact() {
    let in_avals = [shaped(&dims("x"), DType::Float32), shaped(&dims("x"), DType::Float32)];

    let expected_jaxpr = make_jaxpr(
        |args| {
            let sum = jnp::add(&args[0], &args[1])?;
            let diff = jnp::subtract(&sum, &args[0])?;
            let quot = jnp::divide(&args[1], &args[0])?;
            let prod = jnp::multiply(&diff, &quot)?;
            Ok(vec![jnp::negative(&prod)?])
        },
        &in_avals,
    )
    .unwrap();

    let op_jaxpr = make_jaxpr(
        |args| {
            let a = jax_val(&args[0]);
            let b = jax_val(&args[1]);
            let out = (-(((&a + &b) - &a) * (&b / &a))).into_core()?;
            Ok(vec![out])
        },
        &in_avals,
    )
    .unwrap();

    assert_eq!(prim_names(&op_jaxpr), prim_names(&expected_jaxpr));
    assert_eq!(prim_names(&op_jaxpr), expected_primitives("five_ops"));

    let expected_mlir = lower_jaxpr_to_stablehlo("all_five", &expected_jaxpr).unwrap();
    let op_mlir = lower_jaxpr_to_stablehlo("all_five", &op_jaxpr).unwrap();
    assert_eq!(op_mlir, expected_mlir);
}

#[test]
fn traced_core_ir_value_interop_and_expr_chaining_match_jnp() {
    let in_avals = [shaped(&dims("x"), DType::Float32), shaped(&dims("x"), DType::Float32)];

    let expected_jaxpr = make_jaxpr(
        |args| {
            let lhs = jnp::add(&args[0], &args[1])?;
            let rhs = jnp::subtract(&args[0], &args[1])?;
            Ok(vec![jnp::multiply(&lhs, &rhs)?])
        },
        &in_avals,
    )
    .unwrap();

    // Mix raw &CoreIrValue on both left and right with JaxValue
    let interop_jaxpr = make_jaxpr(
        |args| {
            let b = jax_val(&args[1]);
            let out = ((&args[0] + &b) * (&args[0] - &b)).into_core()?;
            Ok(vec![out])
        },
        &in_avals,
    )
    .unwrap();

    let expected_mlir = lower_jaxpr_to_stablehlo("interop", &expected_jaxpr).unwrap();
    let interop_mlir = lower_jaxpr_to_stablehlo("interop", &interop_jaxpr).unwrap();
    assert_eq!(interop_mlir, expected_mlir);
}

#[test]
fn traced_broadcasting_matches_jnp_exact() {
    let in_avals = [
        shaped(&dims("matrix"), DType::Float32),
        shaped(&dims("x"), DType::Float32),
    ];

    let expected_jaxpr =
        make_jaxpr(|args| Ok(vec![jnp::add(&args[0], &args[1])?]), &in_avals).unwrap();
    let op_jaxpr = make_jaxpr(
        |args| {
            let a = jax_val(&args[0]);
            let b = jax_val(&args[1]);
            Ok(vec![(&a + &b).into_core()?])
        },
        &in_avals,
    )
    .unwrap();

    assert_eq!(prim_names(&op_jaxpr), expected_primitives("broadcast"));
    assert_eq!(
        lower_jaxpr_to_stablehlo("bcast", &op_jaxpr).unwrap(),
        lower_jaxpr_to_stablehlo("bcast", &expected_jaxpr).unwrap()
    );
}

#[test]
fn traced_scalar_left_and_right_f32_f64_i64() {
    let (offset, factor, bias, divisor) = scalars();
    let (u, v): (f64, f64) = serde_json::from_value(spec()["f64"].clone()).unwrap();
    let (i, j): (i64, i64) = serde_json::from_value(spec()["i64"].clone()).unwrap();
    let (expected_f32, _) = trace_to_jaxpr(
        |args| {
            let s = jnp::add(&args[0], &jnp::lax_numpy::scalar_f32(offset)?)?;
            let p = jnp::multiply(&jnp::lax_numpy::scalar_f32(factor)?, &s)?;
            let d = jnp::subtract(&p, &jnp::lax_numpy::scalar_f32(bias)?)?;
            Ok(vec![jnp::divide(&d, &jnp::lax_numpy::scalar_f32(divisor)?)?])
        },
        &[shaped(&dims("x"), DType::Float32)],
    )
    .unwrap();
    let (jaxpr_f32, consts_f32) = trace_to_jaxpr(
        |args| {
            let x = jax_val(&args[0]);
            let out = ((factor * (&x + offset) - bias) / divisor).into_core()?;
            Ok(vec![out])
        },
        &[shaped(&dims("x"), DType::Float32)],
    )
    .unwrap();
    assert_eq!(consts_f32.len(), spec()["f32"].as_array().unwrap().len());
    assert!(consts_f32.iter().all(|c| {
        c.downcast_ref::<TypedFloat>()
            .is_some_and(|v| v.dtype() == DType::Float32)
    }));
    // JAX promote_shapes leaves rank-0 operands to lax scalar promotion.
    assert_eq!(prim_names(&jaxpr_f32), prim_names(&expected_f32));
    assert_eq!(prim_names(&jaxpr_f32), expected_primitives("f32"));
    let mlir_f32 = lower_jaxpr_to_stablehlo("scalar_f32", &jaxpr_f32).unwrap();
    assert_eq!(
        mlir_f32,
        lower_jaxpr_to_stablehlo("scalar_f32", &expected_f32).unwrap()
    );
    assert!(mlir_f32.contains("stablehlo.add"), "{mlir_f32}");
    assert!(mlir_f32.contains("stablehlo.multiply"), "{mlir_f32}");
    assert!(mlir_f32.contains("stablehlo.subtract"), "{mlir_f32}");
    assert!(mlir_f32.contains("stablehlo.divide"), "{mlir_f32}");

    // Float64 scalar
    let (expected_f64, _) = trace_to_jaxpr(
        |args| {
            let s = jnp::add(&jnp::lax_numpy::scalar_f64(u)?, &args[0])?;
            Ok(vec![jnp::divide(&jnp::lax_numpy::scalar_f64(v)?, &s)?])
        },
        &[shaped(&dims("d"), DType::Float64)],
    )
    .unwrap();
    let (jaxpr_f64, consts_f64) = trace_to_jaxpr(
        |args| {
            let x = jax_val(&args[0]);
            let out = (v / (u + &x)).into_core()?;
            Ok(vec![out])
        },
        &[shaped(&dims("d"), DType::Float64)],
    )
    .unwrap();
    assert_eq!(consts_f64.len(), spec()["f64"].as_array().unwrap().len());
    assert!(consts_f64.iter().all(|c| {
        c.downcast_ref::<TypedFloat>()
            .is_some_and(|v| v.dtype() == DType::Float64)
    }));
    assert_eq!(prim_names(&jaxpr_f64), prim_names(&expected_f64));
    assert_eq!(prim_names(&jaxpr_f64), expected_primitives("f64"));
    let mlir_f64 = lower_jaxpr_to_stablehlo("scalar_f64", &jaxpr_f64).unwrap();
    assert_eq!(
        mlir_f64,
        lower_jaxpr_to_stablehlo("scalar_f64", &expected_f64).unwrap()
    );
    assert!(mlir_f64.contains(&format!("tensor<{}xf64>", data!("d", f64).len())), "{mlir_f64}");

    // Int64 scalar
    let (expected_i64, _) = trace_to_jaxpr(
        |args| {
            let s = jnp::add(&args[0], &jnp::lax_numpy::scalar_i64(j)?)?;
            Ok(vec![jnp::multiply(&jnp::lax_numpy::scalar_i64(i)?, &s)?])
        },
        &[shaped(&dims("k"), DType::Int64)],
    )
    .unwrap();
    let (jaxpr_i64, consts_i64) = trace_to_jaxpr(
        |args| {
            let x = jax_val(&args[0]);
            let out = (i * (&x + j)).into_core()?;
            Ok(vec![out])
        },
        &[shaped(&dims("k"), DType::Int64)],
    )
    .unwrap();
    assert_eq!(consts_i64.len(), spec()["i64"].as_array().unwrap().len());
    assert!(consts_i64.iter().all(|c| {
        c.downcast_ref::<TypedInt>()
            .is_some_and(|v| v.dtype() == DType::Int64)
    }));
    assert_eq!(prim_names(&jaxpr_i64), prim_names(&expected_i64));
    assert_eq!(prim_names(&jaxpr_i64), expected_primitives("i64"));
    let mlir_i64 = lower_jaxpr_to_stablehlo("scalar_i64", &jaxpr_i64).unwrap();
    assert_eq!(
        mlir_i64,
        lower_jaxpr_to_stablehlo("scalar_i64", &expected_i64).unwrap()
    );
    assert!(mlir_i64.contains(&format!("tensor<{}xi64>", data!("k", i64).len())), "{mlir_i64}");
}

#[test]
fn host_jax_value_eager_arithmetic_and_scalars() {
    let (a, b) = (value(data!("x")), value(data!("y")));
    let (p, q, r, s) = scalars();
    let product = ((&a + &b) * &a).unwrap();
    let reference = jnp::multiply(&jnp::add(&a, &b).unwrap(), &a).unwrap();
    assert_eq!(f32_values(&product), f32_values(&reference));
    check("product", &f32_values(&product));
    check("neg_sum", &f32_values(&(-(a.clone() + b.clone())).unwrap()));
    check("difference", &f32_values(&(&b - &a).unwrap()));
    check("quotient", &f32_values(&(&b / &a).unwrap()));
    check("product_diff", &f32_values(&((&a + &b) * (&b - &a)).unwrap()));
    check("scaled", &f32_values(&(q * (&a + p)).unwrap()));
    check("sub_left", &f32_values(&(r - &a).unwrap()));
    check("div_left", &f32_values(&(s / &a).unwrap()));

    let d = value(data!("d", f64));
    let (u, v): (f64, f64) = serde_json::from_value(spec()["f64"].clone()).unwrap();
    let double = jax::Array::from_core(((&d + u) * v).unwrap().into()).unwrap();
    let expected: Vec<f64> = serde_json::from_value(spec()["output"]["double"]["values"].clone()).unwrap();
    assert_eq!(double.as_f64_vec().unwrap(), expected);

    let k = value(data!("k", i64));
    let (i, j): (i64, i64) = serde_json::from_value(spec()["i64"].clone()).unwrap();
    let integer = jax::Array::from_core((-(i * (&k - j))).unwrap().into()).unwrap();
    let expected: Vec<i64> = serde_json::from_value(spec()["output"]["integer"]["values"].clone()).unwrap();
    assert_eq!(integer.as_i64_vec().unwrap(), expected);
}

#[test]
fn array_direct_operators_delegate_to_jnp() {
    let (x, y) = (jnp::array(data!("x")), jnp::array(data!("y")));
    let (p, q, ..) = scalars();
    for (name, out) in [
        ("product", (&x + &y) * &x),
        ("sub_div", (&y - &x) / &x),
        ("neg", -&x),
        ("scaled", q * (&x + p)),
        ("product_diff", (&x + &y) * (&y - &x)),
    ] {
        assert_eq!(serde_json::json!(out.shape()), spec()["output"][name]["shape"]);
        check(name, &out.as_f32_vec().unwrap());
    }
}

#[test]
fn native_array_direct_operators_delegate_to_jnp() {
    let (x, y) = (native(data!("x")), native(data!("y")));
    let (p, q, ..) = scalars();
    for (name, out) in [
        ("product", ((&x + &y) * &x).unwrap()),
        ("sub_div", ((&y - &x) / &x).unwrap()),
        ("neg", (-&x).unwrap()),
        ("scaled", (q * (&x + p)).unwrap()),
        ("product_diff", ((&x + &y) * (&y - &x)).unwrap()),
    ] {
        let actual = if name == "sub_div" {
            jax::device_get::<f32>(&out).unwrap()
        } else {
            out.to_host::<f32>().unwrap()
        };
        assert_eq!(serde_json::json!(actual.shape()), spec()["output"][name]["shape"]);
        check(name, actual.as_slice().unwrap());
    }
}

#[test]
fn dynamic_jaxpr_tracer_direct_operators_match_jnp() {
    let in_avals = [shaped(&dims("x"), DType::Float32), shaped(&dims("x"), DType::Float32)];

    let expected_jaxpr = make_jaxpr(
        |args| {
            let s = jnp::add(&args[0], &args[1])?;
            let p = jnp::multiply(&s, &args[0])?;
            Ok(vec![jnp::negative(&p)?])
        },
        &in_avals,
    )
    .unwrap();

    let tracer_jaxpr = make_jaxpr(
        |args| {
            let t0 = args[0]
                .downcast_ref::<DynamicJaxprTracer>()
                .expect("expected DynamicJaxprTracer")
                .clone();
            let t1 = args[1]
                .downcast_ref::<DynamicJaxprTracer>()
                .expect("expected DynamicJaxprTracer")
                .clone();
            let out = (-((&t0 + &t1) * &t0)).into_result()?;
            Ok(vec![Arc::new(out) as CoreIrValue])
        },
        &in_avals,
    )
    .unwrap();

    assert_eq!(
        lower_jaxpr_to_stablehlo("tracer_direct", &tracer_jaxpr).unwrap(),
        lower_jaxpr_to_stablehlo("tracer_direct", &expected_jaxpr).unwrap()
    );

    let (offset, factor, ..) = scalars();
    let (expected_scalar_jaxpr, _) = trace_to_jaxpr(
        |args| {
            let s = jnp::add(&args[0], &jnp::lax_numpy::scalar_f32(offset)?)?;
            Ok(vec![jnp::multiply(&jnp::lax_numpy::scalar_f32(factor)?, &s)?])
        },
        &[shaped(&dims("x"), DType::Float32)],
    )
    .unwrap();
    let (scalar_jaxpr, consts) = trace_to_jaxpr(
        |args| {
            let t0 = args[0]
                .downcast_ref::<DynamicJaxprTracer>()
                .expect("expected DynamicJaxprTracer")
                .clone();
            let out = (factor * (&t0 + offset)).into_result()?;
            Ok(vec![Arc::new(out) as CoreIrValue])
        },
        &[shaped(&dims("x"), DType::Float32)],
    )
    .unwrap();
    assert_eq!(consts.len(), [offset, factor].len());
    assert!(consts.iter().all(|c| {
        c.downcast_ref::<TypedFloat>()
            .is_some_and(|v| v.dtype() == DType::Float32)
    }));
    assert_eq!(prim_names(&scalar_jaxpr), prim_names(&expected_scalar_jaxpr));
    assert_eq!(prim_names(&scalar_jaxpr), expected_primitives("tracer"));
    assert_eq!(
        lower_jaxpr_to_stablehlo("tracer_scalar", &scalar_jaxpr).unwrap(),
        lower_jaxpr_to_stablehlo("tracer_scalar", &expected_scalar_jaxpr).unwrap()
    );
}

#[test]
fn operator_errors_propagate_cleanly_without_panicking() {
    // Incompatible array shapes
    let (a, b, c) = (value(data!("matrix")), value(data!("bad")), value(data!("other")));
    let (offset, factor, ..) = scalars();
    let err = jnp::add(&a, &b).unwrap_err();
    assert_eq!(err.to_string(), spec()["error"]["message"]);
    assert_eq!(format!("{:?}", err.source_class().unwrap()), spec()["error"]["class"]);

    assert!((&a + &b).is_err());
    assert!(((&a + &b) * &c).is_err());
    assert!((&c * (&a + &b)).is_err());
    assert!((-( &a + &b )).is_err());
    assert!((factor * (&a + &b)).is_err());
    assert!(((&a + &b) + offset).is_err());
    assert!(((&a + &b) * (&a - &b)).is_err());

    // Incompatible Array shapes (public facade and native core Array)
    let (ha, hb) = (jnp::array(data!("matrix")), jnp::array(data!("bad")));
    assert!(ha.try_add(&hb).is_err());

    let (na, nb) = (native(data!("matrix")), native(data!("bad")));
    assert!((&na + &nb).is_err());

    // Incompatible traced shapes
    let traced_err = make_jaxpr(
        |args| {
            let x = jax_val(&args[0]);
            let y = jax_val(&args[1]);
            Ok(vec![((&x + &y) * &x).into_core()?])
        },
        &[
            shaped(&dims("matrix"), DType::Float32),
            shaped(&dims("bad"), DType::Float32),
        ],
    );
    assert!(traced_err.is_err());
}

#[test]
fn jax_value_conversions_deref_and_debug() {
    let v = value(data!("x"));
    let actual = f32_values(&jnp::sin(&v).unwrap());
    let gold: Vec<f32> = serde_json::from_value(spec()["output"]["sin"]["values"].clone()).unwrap();
    assert_eq!(actual.len(), gold.len());
    absmax::check(actual.into_iter().zip(gold).map(|(a,b)| (a.into(), b.into())),
                  spec()["atol"].as_f64(), None).unwrap();

    let scalar = scalars().0;
    let (d, _): (f64, f64) = serde_json::from_value(spec()["f64"].clone()).unwrap();
    let (i, _): (i64, i64) = serde_json::from_value(spec()["i64"].clone()).unwrap();
    assert_eq!(f32_values(&JaxValue::scalar_f32(scalar).unwrap()), [scalar]);
    let double = JaxValue::scalar_f64(d).unwrap();
    let integer = JaxValue::scalar_i64(i).unwrap();
    assert_eq!(jax::Array::from_core(double.into()).unwrap().as_f64_vec().unwrap(), [d]);
    assert_eq!(jax::Array::from_core(integer.into()).unwrap().as_i64_vec().unwrap(), [i]);

    let from_native = JaxValue::from(native(data!("y")));
    assert!(format!("{from_native:?}").contains("JaxValue::Array"));
    assert_eq!(f32_values(&from_native), data!("y").as_slice().unwrap());

    let raw: CoreIrValue = CoreIrValue::from(&v);
    let v2 = JaxValue::from(&raw);
    assert!(format!("{v2:?}").contains("JaxValue::Array"));
    let raw2: CoreIrValue = v2.into();
    assert_eq!(f32_values(&raw2), data!("x").as_slice().unwrap());
}
