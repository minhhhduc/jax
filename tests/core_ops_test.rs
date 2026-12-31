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

fn native_array<T: PjrtElement>(dims: &[usize], data: Vec<T>) -> NativeArray {
    let host = ArrayD::from_shape_vec(IxDyn(dims), data).unwrap();
    jax::_src::api::device_put_default(host.view()).unwrap()
}

fn put<T: PjrtElement>(dims: &[usize], data: Vec<T>) -> CoreIrValue {
    let host = ArrayD::from_shape_vec(IxDyn(dims), data).unwrap();
    jnp::lax_numpy::asarray(jax::device_put_default(host.view()).unwrap()).unwrap()
}

fn array_f32(dims: &[usize], data: Vec<f32>) -> CoreIrValue {
    put(dims, data)
}

fn array_f64(dims: &[usize], data: Vec<f64>) -> CoreIrValue {
    put(dims, data)
}

fn array_i64(dims: &[usize], data: Vec<i64>) -> CoreIrValue {
    put(dims, data)
}

fn f32_values(val: &CoreIrValue) -> Vec<f32> {
    jax::Array::from_core(val.clone())
        .unwrap()
        .as_f32_vec()
        .unwrap()
}

fn f64_values(val: &CoreIrValue) -> Vec<f64> {
    jax::Array::from_core(val.clone())
        .unwrap()
        .as_f64_vec()
        .unwrap()
}

fn i64_values(val: &CoreIrValue) -> Vec<i64> {
    jax::Array::from_core(val.clone())
        .unwrap()
        .as_i64_vec()
        .unwrap()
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
    let in_avals = [shaped(&[4], DType::Float32), shaped(&[4], DType::Float32)];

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
    assert_eq!(prim_names(&op_ref_jaxpr), vec!["add", "mul"]);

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
    let in_avals = [shaped(&[4], DType::Float32), shaped(&[4], DType::Float32)];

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
    assert_eq!(
        prim_names(&op_jaxpr),
        vec!["add", "subtract", "div", "mul", "neg"]
    );

    let expected_mlir = lower_jaxpr_to_stablehlo("all_five", &expected_jaxpr).unwrap();
    let op_mlir = lower_jaxpr_to_stablehlo("all_five", &op_jaxpr).unwrap();
    assert_eq!(op_mlir, expected_mlir);
}

#[test]
fn traced_core_ir_value_interop_and_expr_chaining_match_jnp() {
    let in_avals = [shaped(&[4], DType::Float32), shaped(&[4], DType::Float32)];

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
        shaped(&[2, 3], DType::Float32),
        shaped(&[3], DType::Float32),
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

    assert_eq!(prim_names(&op_jaxpr), vec!["broadcast_in_dim", "add"]);
    assert_eq!(
        lower_jaxpr_to_stablehlo("bcast", &op_jaxpr).unwrap(),
        lower_jaxpr_to_stablehlo("bcast", &expected_jaxpr).unwrap()
    );
}

#[test]
fn traced_scalar_left_and_right_f32_f64_i64() {
    // Float32 scalar on right and left
    let (expected_f32, _) = trace_to_jaxpr(
        |args| {
            let s = jnp::add(&args[0], &jnp::lax_numpy::scalar_f32(1.0)?)?;
            let p = jnp::multiply(&jnp::lax_numpy::scalar_f32(2.0)?, &s)?;
            let d = jnp::subtract(&p, &jnp::lax_numpy::scalar_f32(3.0)?)?;
            Ok(vec![jnp::divide(&d, &jnp::lax_numpy::scalar_f32(4.0)?)?])
        },
        &[shaped(&[4], DType::Float32)],
    )
    .unwrap();
    let (jaxpr_f32, consts_f32) = trace_to_jaxpr(
        |args| {
            let x = jax_val(&args[0]);
            let out = ((2.0_f32 * (&x + 1.0_f32) - 3.0_f32) / 4.0_f32).into_core()?;
            Ok(vec![out])
        },
        &[shaped(&[4], DType::Float32)],
    )
    .unwrap();
    assert_eq!(consts_f32.len(), 4);
    assert!(consts_f32.iter().all(|c| {
        c.downcast_ref::<TypedFloat>()
            .is_some_and(|v| v.dtype() == DType::Float32)
    }));
    // `lax_numpy::binary` currently broadcasts rank-0 scalars explicitly into the trace.
    assert_eq!(prim_names(&jaxpr_f32), prim_names(&expected_f32));
    assert_eq!(
        prim_names(&jaxpr_f32),
        vec![
            "broadcast_in_dim",
            "add",
            "broadcast_in_dim",
            "mul",
            "broadcast_in_dim",
            "subtract",
            "broadcast_in_dim",
            "div",
        ]
    );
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
            let s = jnp::add(&jnp::lax_numpy::scalar_f64(1.0)?, &args[0])?;
            Ok(vec![jnp::divide(&jnp::lax_numpy::scalar_f64(10.0)?, &s)?])
        },
        &[shaped(&[3], DType::Float64)],
    )
    .unwrap();
    let (jaxpr_f64, consts_f64) = trace_to_jaxpr(
        |args| {
            let x = jax_val(&args[0]);
            let out = (10.0_f64 / (1.0_f64 + &x)).into_core()?;
            Ok(vec![out])
        },
        &[shaped(&[3], DType::Float64)],
    )
    .unwrap();
    assert_eq!(consts_f64.len(), 2);
    assert!(consts_f64.iter().all(|c| {
        c.downcast_ref::<TypedFloat>()
            .is_some_and(|v| v.dtype() == DType::Float64)
    }));
    assert_eq!(prim_names(&jaxpr_f64), prim_names(&expected_f64));
    let expected_f64_prims: Vec<&str> = if dtype_config().enable_x64 {
        vec!["broadcast_in_dim", "add", "broadcast_in_dim", "div"]
    } else {
        vec![
            "broadcast_in_dim",
            "add",
            "convert_element_type",
            "convert_element_type",
            "broadcast_in_dim",
            "div",
        ]
    };
    assert_eq!(prim_names(&jaxpr_f64), expected_f64_prims);
    let mlir_f64 = lower_jaxpr_to_stablehlo("scalar_f64", &jaxpr_f64).unwrap();
    assert_eq!(
        mlir_f64,
        lower_jaxpr_to_stablehlo("scalar_f64", &expected_f64).unwrap()
    );
    assert!(mlir_f64.contains("tensor<3xf64>"), "{mlir_f64}");

    // Int64 scalar
    let (expected_i64, _) = trace_to_jaxpr(
        |args| {
            let s = jnp::add(&args[0], &jnp::lax_numpy::scalar_i64(3)?)?;
            Ok(vec![jnp::multiply(&jnp::lax_numpy::scalar_i64(2)?, &s)?])
        },
        &[shaped(&[3], DType::Int64)],
    )
    .unwrap();
    let (jaxpr_i64, consts_i64) = trace_to_jaxpr(
        |args| {
            let x = jax_val(&args[0]);
            let out = (2_i64 * (&x + 3_i64)).into_core()?;
            Ok(vec![out])
        },
        &[shaped(&[3], DType::Int64)],
    )
    .unwrap();
    assert_eq!(consts_i64.len(), 2);
    assert!(consts_i64.iter().all(|c| {
        c.downcast_ref::<TypedInt>()
            .is_some_and(|v| v.dtype() == DType::Int64)
    }));
    assert_eq!(prim_names(&jaxpr_i64), prim_names(&expected_i64));
    assert_eq!(
        prim_names(&jaxpr_i64),
        vec!["broadcast_in_dim", "add", "broadcast_in_dim", "mul"]
    );
    let mlir_i64 = lower_jaxpr_to_stablehlo("scalar_i64", &jaxpr_i64).unwrap();
    assert_eq!(
        mlir_i64,
        lower_jaxpr_to_stablehlo("scalar_i64", &expected_i64).unwrap()
    );
    assert!(mlir_i64.contains("tensor<3xi64>"), "{mlir_i64}");
}

#[test]
fn host_jax_value_eager_arithmetic_and_scalars() {
    let a = JaxValue::from(array_f32(&[4], vec![1.0, 2.0, 3.0, 4.0]));
    let b = JaxValue::from(array_f32(&[4], vec![10.0, 20.0, 30.0, 40.0]));

    // (a + b) * a == jnp::multiply(&jnp::add(&a, &b)?, &a)?
    let op_res = ((&a + &b) * &a).unwrap();
    let jnp_res = jnp::multiply(&jnp::add(&a, &b).unwrap(), &a).unwrap();
    assert_eq!(f32_values(&op_res), f32_values(&jnp_res));
    assert_eq!(f32_values(&op_res), vec![11.0, 44.0, 99.0, 176.0]);

    // Owned chaining and unary negation
    let neg_res = (-(a.clone() + b.clone())).unwrap();
    assert_eq!(f32_values(&neg_res), vec![-11.0, -22.0, -33.0, -44.0]);

    // Subtract, divide, JaxExpr op JaxExpr
    let diff = (&b - &a).unwrap();
    assert_eq!(f32_values(&diff), vec![9.0, 18.0, 27.0, 36.0]);

    let quot = (&b / &a).unwrap();
    assert_eq!(f32_values(&quot), vec![10.0, 10.0, 10.0, 10.0]);

    let prod_diff = ((&a + &b) * (&b - &a)).unwrap();
    assert_eq!(f32_values(&prod_diff), vec![99.0, 396.0, 891.0, 1584.0]);

    // f32 scalars on both sides
    let scaled = (2.0_f32 * (&a + 1.0_f32)).unwrap();
    assert_eq!(f32_values(&scaled), vec![4.0, 6.0, 8.0, 10.0]);

    let sub_left = (10.0_f32 - &a).unwrap();
    assert_eq!(f32_values(&sub_left), vec![9.0, 8.0, 7.0, 6.0]);

    let div_left = (12.0_f32 / &a).unwrap();
    assert_eq!(f32_values(&div_left), vec![12.0, 6.0, 4.0, 3.0]);

    // f64 scalar ops
    let d = JaxValue::from(array_f64(&[2], vec![2.0, 4.0]));
    let d_out = ((&d + 1.0_f64) * 3.0_f64).unwrap();
    assert_eq!(f64_values(&d_out), vec![9.0, 15.0]);

    // i64 scalar ops
    let k = JaxValue::from(array_i64(&[3], vec![2, 5, 10]));
    let k_out = (-(2_i64 * (&k - 1_i64))).unwrap();
    assert_eq!(i64_values(&k_out), vec![-2, -8, -18]);
}

#[test]
fn array_direct_operators_delegate_to_jnp() {
    let x = jnp::array([1.0_f32, 2.0, 3.0, 4.0]);
    let y = jnp::array([10.0_f32, 20.0, 30.0, 40.0]);

    let out = (&x + &y) * &x;
    assert_eq!(out.as_f32_vec().unwrap(), vec![11.0, 44.0, 99.0, 176.0]);

    let sub_div = (&y - &x) / &x;
    assert_eq!(sub_div.as_f32_vec().unwrap(), vec![9.0, 9.0, 9.0, 9.0]);

    let neg = -&x;
    assert_eq!(neg.as_f32_vec().unwrap(), vec![-1.0, -2.0, -3.0, -4.0]);

    let scalar_expr = 2.0_f32 * (&x + 1.0_f32);
    assert_eq!(scalar_expr.as_f32_vec().unwrap(), vec![4.0, 6.0, 8.0, 10.0]);

    let res_res = (&x + &y) * (&y - &x);
    assert_eq!(
        res_res.as_f32_vec().unwrap(),
        vec![99.0, 396.0, 891.0, 1584.0]
    );
}

#[test]
fn native_array_direct_operators_delegate_to_jnp() {
    let x = native_array(&[4], vec![1.0_f32, 2.0, 3.0, 4.0]);
    let y = native_array(&[4], vec![10.0_f32, 20.0, 30.0, 40.0]);

    let out = ((&x + &y) * &x).unwrap();
    assert_eq!(
        out.to_host::<f32>().unwrap(),
        ArrayD::from_shape_vec(IxDyn(&[4]), vec![11.0, 44.0, 99.0, 176.0]).unwrap()
    );

    let sub_div = ((&y - &x) / &x).unwrap();
    assert_eq!(
        jax::device_get::<f32>(&sub_div).unwrap(),
        ArrayD::from_shape_vec(IxDyn(&[4]), vec![9.0, 9.0, 9.0, 9.0]).unwrap()
    );

    let neg = (-&x).unwrap();
    assert_eq!(
        neg.to_host::<f32>().unwrap(),
        ArrayD::from_shape_vec(IxDyn(&[4]), vec![-1.0, -2.0, -3.0, -4.0]).unwrap()
    );

    let scalar_expr = (2.0_f32 * (&x + 1.0_f32)).unwrap();
    assert_eq!(
        scalar_expr.to_host::<f32>().unwrap(),
        ArrayD::from_shape_vec(IxDyn(&[4]), vec![4.0, 6.0, 8.0, 10.0]).unwrap()
    );

    let res_res = ((&x + &y) * (&y - &x)).unwrap();
    assert_eq!(
        res_res.to_host::<f32>().unwrap(),
        ArrayD::from_shape_vec(IxDyn(&[4]), vec![99.0, 396.0, 891.0, 1584.0]).unwrap()
    );
}

#[test]
fn dynamic_jaxpr_tracer_direct_operators_match_jnp() {
    let in_avals = [shaped(&[4], DType::Float32), shaped(&[4], DType::Float32)];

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

    // Direct scalar ops on DynamicJaxprTracer
    let (expected_scalar_jaxpr, _) = trace_to_jaxpr(
        |args| {
            let s = jnp::add(&args[0], &jnp::lax_numpy::scalar_f32(1.0)?)?;
            Ok(vec![jnp::multiply(&jnp::lax_numpy::scalar_f32(2.0)?, &s)?])
        },
        &[shaped(&[4], DType::Float32)],
    )
    .unwrap();
    let (scalar_jaxpr, consts) = trace_to_jaxpr(
        |args| {
            let t0 = args[0]
                .downcast_ref::<DynamicJaxprTracer>()
                .expect("expected DynamicJaxprTracer")
                .clone();
            let out = (2.0_f32 * (&t0 + 1.0_f32)).into_result()?;
            Ok(vec![Arc::new(out) as CoreIrValue])
        },
        &[shaped(&[4], DType::Float32)],
    )
    .unwrap();
    assert_eq!(consts.len(), 2);
    assert!(consts.iter().all(|c| {
        c.downcast_ref::<TypedFloat>()
            .is_some_and(|v| v.dtype() == DType::Float32)
    }));
    assert_eq!(prim_names(&scalar_jaxpr), prim_names(&expected_scalar_jaxpr));
    assert_eq!(
        prim_names(&scalar_jaxpr),
        vec!["broadcast_in_dim", "add", "broadcast_in_dim", "mul"]
    );
    assert_eq!(
        lower_jaxpr_to_stablehlo("tracer_scalar", &scalar_jaxpr).unwrap(),
        lower_jaxpr_to_stablehlo("tracer_scalar", &expected_scalar_jaxpr).unwrap()
    );
}

#[test]
fn operator_errors_propagate_cleanly_without_panicking() {
    // Incompatible array shapes
    let a = JaxValue::from(array_f32(&[2, 3], vec![1.0; 6]));
    let b = JaxValue::from(array_f32(&[4, 5], vec![1.0; 20]));
    let c = JaxValue::from(array_f32(&[2, 3], vec![2.0; 6]));

    assert!((&a + &b).is_err());
    assert!(((&a + &b) * &c).is_err());
    assert!((&c * (&a + &b)).is_err());
    assert!((-( &a + &b )).is_err());
    assert!((2.0_f32 * (&a + &b)).is_err());
    assert!(((&a + &b) + 1.0_f32).is_err());
    assert!(((&a + &b) * (&a - &b)).is_err());

    // Incompatible Array shapes (public facade and native core Array)
    let ha = jnp::array(ArrayD::from_shape_vec(IxDyn(&[2, 3]), vec![1.0_f32; 6]).unwrap());
    let hb = jnp::array(ArrayD::from_shape_vec(IxDyn(&[4, 5]), vec![1.0_f32; 20]).unwrap());
    assert!(ha.try_add(&hb).is_err());

    let na = native_array(&[2, 3], vec![1.0_f32; 6]);
    let nb = native_array(&[4, 5], vec![1.0_f32; 20]);
    assert!((&na + &nb).is_err());

    // Incompatible traced shapes
    let traced_err = make_jaxpr(
        |args| {
            let x = jax_val(&args[0]);
            let y = jax_val(&args[1]);
            Ok(vec![((&x + &y) * &x).into_core()?])
        },
        &[
            shaped(&[2, 3], DType::Float32),
            shaped(&[4, 5], DType::Float32),
        ],
    );
    assert!(traced_err.is_err());
}

#[test]
fn jax_value_conversions_deref_and_debug() {
    let h = array_f32(&[2], vec![0.0, 1.0]);
    let v = JaxValue::from(h);

    // Deref<Target = CoreIrValue> lets &JaxValue pass directly to jnp::*
    let s = jnp::sin(&v).unwrap();
    let vals = f32_values(&s);
    assert!((vals[0] - 0.0).abs() < 1e-6);
    assert!((vals[1] - 1.0_f32.sin()).abs() < 1e-6);

    // Scalar constructors
    let sf = JaxValue::scalar_f32(3.5).unwrap();
    assert_eq!(f32_values(&sf), vec![3.5]);
    let sd = JaxValue::scalar_f64(2.25).unwrap();
    assert_eq!(f64_values(&sd), vec![2.25]);
    let si = JaxValue::scalar_i64(-7).unwrap();
    assert_eq!(i64_values(&si), vec![-7]);

    // Roundtrip conversions & Debug formatting (including From<NativeArray>)
    let from_native = JaxValue::from(native_array(&[2], vec![5.0_f32, 6.0]));
    assert!(format!("{from_native:?}").contains("JaxValue::Array"));
    assert_eq!(f32_values(&from_native), vec![5.0, 6.0]);

    let raw: CoreIrValue = CoreIrValue::from(&v);
    let v2 = JaxValue::from(&raw);
    assert!(format!("{v2:?}").contains("JaxValue::Array"));
    let raw2: CoreIrValue = v2.into();
    assert_eq!(f32_values(&raw2), vec![0.0, 1.0]);
}
