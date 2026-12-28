use std::sync::Arc;

use jax::_src::api::{make_jaxpr, trace_to_jaxpr};
use jax::_src::core::{Atom, CoreIrValue, ShapedArray};
use jax::_src::dtypes::DType;
use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
use jax::_src::interpreters::mlir::lower_jaxpr_to_stablehlo;
use jax::_src::lax::eval::value_as_ndarray_host;
use jax::numpy::{
    abs, add, cos, divide, dot, exp, log, matmul, maximum, minimum, multiply, negative, sin, sqrt,
    subtract, tanh,
};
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

#[test]
fn trace_and_lower_add_closure() {
    let in_avals = [shaped(&[4], DType::Float32), shaped(&[4], DType::Float32)];
    let jaxpr = make_jaxpr(|args| Ok(vec![add(&args[0], &args[1])?]), &in_avals).unwrap();

    let invars = jaxpr.invars().read().unwrap().clone();
    let eqns = jaxpr.eqns().read().unwrap().clone();
    let outvars = jaxpr.outvars().read().unwrap().clone();
    assert_eq!(invars.len(), 2);
    assert_eq!(eqns.len(), 1);
    assert_eq!(eqns[0].primitive().name().unwrap(), "add");
    assert_eq!(outvars.len(), 1);
    let out_cmp = outvars[0].aval().comparison().unwrap();
    assert_eq!(out_cmp.shape, vec![BigInt::from(4)]);
    assert_eq!(out_cmp.dtype, DType::Float32);

    let mlir = lower_jaxpr_to_stablehlo("traced_add", &jaxpr).unwrap();
    assert!(
        mlir.contains("stablehlo.add %arg0, %arg1 : tensor<4xf32>"),
        "{mlir}"
    );
    assert!(mlir.contains("return %v0 : tensor<4xf32>"), "{mlir}");
}

#[test]
fn trace_and_lower_add_then_multiply_closure() {
    let in_avals = [shaped(&[4], DType::Float32), shaped(&[4], DType::Float32)];
    let jaxpr = make_jaxpr(
        |args| {
            let s = add(&args[0], &args[1])?;
            Ok(vec![multiply(&s, &args[0])?])
        },
        &in_avals,
    )
    .unwrap();

    let eqns = jaxpr.eqns().read().unwrap().clone();
    assert_eq!(eqns.len(), 2);
    assert_eq!(eqns[0].primitive().name().unwrap(), "add");
    assert_eq!(eqns[1].primitive().name().unwrap(), "mul");
    let add_out = eqns[0].outvars().read().unwrap()[0].clone();
    let mul_in0 = match &eqns[1].invars().read().unwrap()[0] {
        Atom::Var(v) => v.clone(),
        other => panic!("expected var, got {other:?}"),
    };
    assert!(add_out.same_identity(&mul_in0));

    let out_avals = jaxpr.out_avals();
    assert_eq!(out_avals.len(), 1);
    let out_cmp = out_avals[0].comparison().unwrap();
    assert_eq!(out_cmp.shape, vec![BigInt::from(4)]);
    assert_eq!(out_cmp.dtype, DType::Float32);

    let mlir = lower_jaxpr_to_stablehlo("traced_add_mul", &jaxpr).unwrap();
    assert!(
        mlir.contains("stablehlo.add %arg0, %arg1 : tensor<4xf32>"),
        "{mlir}"
    );
    assert!(
        mlir.contains("stablehlo.multiply %v0, %arg0 : tensor<4xf32>"),
        "{mlir}"
    );
    assert!(mlir.contains("return %v1 : tensor<4xf32>"), "{mlir}");
}

#[test]
fn trace_and_lower_matmul_closure() {
    let in_avals = [
        shaped(&[2, 3], DType::Float32),
        shaped(&[3, 4], DType::Float32),
    ];
    let jaxpr = make_jaxpr(|args| Ok(vec![matmul(&args[0], &args[1])?]), &in_avals).unwrap();

    let eqns = jaxpr.eqns().read().unwrap().clone();
    assert_eq!(eqns.len(), 1);
    assert_eq!(eqns[0].primitive().name().unwrap(), "dot_general");
    let dims = jax::_src::lax::lax::param_dimension_numbers(&eqns[0].params()).unwrap();
    assert_eq!(dims, ((vec![1], vec![0]), (vec![], vec![])));

    let out_avals = jaxpr.out_avals();
    assert_eq!(out_avals.len(), 1);
    let out_cmp = out_avals[0].comparison().unwrap();
    assert_eq!(out_cmp.shape, vec![BigInt::from(2), BigInt::from(4)]);
    assert_eq!(out_cmp.dtype, DType::Float32);

    let mlir = lower_jaxpr_to_stablehlo("traced_matmul", &jaxpr).unwrap();
    assert!(
        mlir.contains(
            "stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] : (tensor<2x3xf32>, tensor<3x4xf32>) -> tensor<2x4xf32>"
        ),
        "{mlir}"
    );
    assert!(mlir.contains("return %v0 : tensor<2x4xf32>"), "{mlir}");
}

#[test]
fn trace_and_lower_unary_binary_ufuncs_and_dot() {
    let in_avals = [shaped(&[3], DType::Float32), shaped(&[3], DType::Float32)];
    let jaxpr = make_jaxpr(
        |args| {
            let a = subtract(&args[0], &args[1])?;
            let b = divide(&a, &args[1])?;
            let c = negative(&b)?;
            let d = abs(&c)?;
            let e = exp(&d)?;
            let f = log(&e)?;
            let g = sin(&f)?;
            let h = cos(&g)?;
            let i = tanh(&h)?;
            let j = sqrt(&abs(&i)?)?;
            let k = maximum(&j, &args[0])?;
            let l = minimum(&k, &args[1])?;
            let scalar = dot(&l, &args[0])?;
            Ok(vec![scalar])
        },
        &in_avals,
    )
    .unwrap();

    let prim_names: Vec<String> = jaxpr
        .eqns()
        .read()
        .unwrap()
        .iter()
        .map(|eqn| eqn.primitive().name().unwrap())
        .collect();
    assert_eq!(
        prim_names,
        vec![
            "subtract",
            "div",
            "neg",
            "abs",
            "exp",
            "log",
            "sin",
            "cos",
            "tanh",
            "abs",
            "sqrt",
            "max",
            "min",
            "dot_general",
        ]
    );
    let out_cmp = jaxpr.out_avals()[0].comparison().unwrap();
    assert!(out_cmp.shape.is_empty());
    assert_eq!(out_cmp.dtype, DType::Float32);

    let mlir = lower_jaxpr_to_stablehlo("traced_ufuncs", &jaxpr).unwrap();
    assert!(mlir.contains("stablehlo.subtract"), "{mlir}");
    assert!(mlir.contains("stablehlo.divide"), "{mlir}");
    assert!(mlir.contains("stablehlo.negate"), "{mlir}");
    assert!(mlir.contains("stablehlo.exponential"), "{mlir}");
    assert!(
        mlir.contains("stablehlo.dot_general %v12, %arg0, contracting_dims = [0] x [0] : (tensor<3xf32>, tensor<3xf32>) -> tensor<f32>"),
        "{mlir}"
    );
}

#[test]
fn trace_broadcasting_and_closed_over_const_and_shape_error() {
    let in_avals = [
        shaped(&[2, 3], DType::Float32),
        shaped(&[3], DType::Float32),
    ];
    let jaxpr = make_jaxpr(|args| Ok(vec![add(&args[0], &args[1])?]), &in_avals).unwrap();
    let prim_names: Vec<String> = jaxpr
        .eqns()
        .read()
        .unwrap()
        .iter()
        .map(|e| e.primitive().name().unwrap())
        .collect();
    assert_eq!(prim_names, vec!["broadcast_in_dim", "add"]);
    let mlir = lower_jaxpr_to_stablehlo("traced_bcast", &jaxpr).unwrap();
    assert!(mlir.contains("stablehlo.broadcast_in_dim"), "{mlir}");
    assert!(mlir.contains("stablehlo.add"), "{mlir}");

    // Closed-over NdArrayValue constant is hoisted into constvars / consts.
    let bias = host_f32(&[4], vec![10.0, 20.0, 30.0, 40.0]);
    let (const_jaxpr, consts) = trace_to_jaxpr(
        |args| Ok(vec![add(&args[0], &bias)?]),
        &[shaped(&[4], DType::Float32)],
    )
    .unwrap();
    assert_eq!(consts.len(), 1);
    assert_eq!(const_jaxpr.constvars().read().unwrap().len(), 1);
    let const_mlir = lower_jaxpr_to_stablehlo("traced_const", &const_jaxpr).unwrap();
    assert!(
        const_mlir.contains("stablehlo.add %arg1, %arg0 : tensor<4xf32>"),
        "{const_mlir}"
    );

    // Invalid matmul shapes fail cleanly during tracing.
    let bad = make_jaxpr(
        |args| Ok(vec![matmul(&args[0], &args[1])?]),
        &[
            shaped(&[2, 3], DType::Float32),
            shaped(&[5, 4], DType::Float32),
        ],
    );
    assert!(bad.is_err());
}

#[test]
fn eager_ndarray_host_ops_remain_exact() {
    let x = host_f32(&[4], vec![1.0, 2.0, 3.0, 4.0]);
    let y = host_f32(&[4], vec![10.0, 20.0, 30.0, 40.0]);

    let sum = add(&x, &y).unwrap();
    assert_eq!(f32_values(&sum), vec![11.0, 22.0, 33.0, 44.0]);

    let prod = multiply(&sum, &x).unwrap();
    assert_eq!(f32_values(&prod), vec![11.0, 44.0, 99.0, 176.0]);

    let diff = subtract(&y, &x).unwrap();
    assert_eq!(f32_values(&diff), vec![9.0, 18.0, 27.0, 36.0]);

    let quot = divide(&y, &x).unwrap();
    assert_eq!(f32_values(&quot), vec![10.0, 10.0, 10.0, 10.0]);

    let neg_x = negative(&x).unwrap();
    assert_eq!(f32_values(&neg_x), vec![-1.0, -2.0, -3.0, -4.0]);

    let a = host_f32(&[2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let b = host_f32(&[3, 2], vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0]);
    let mm = matmul(&a, &b).unwrap();
    let mm_arr = value_as_ndarray_host(&mm).unwrap();
    assert_eq!(mm_arr.shape(), &[2, 2]);
    assert_eq!(f32_values(&mm), vec![58.0, 64.0, 139.0, 154.0]);
}
