use jax::_src::core::{
    AbstractValueRef, Atom, CoreIrValue, Jaxpr, JaxprConstructionRuntime, JaxprEqn,
    JaxprEqnContext, JaxprEqnContextProvider, JaxprParams, ShapedArray, SourceError, Var,
    new_jaxpr_eqn, primitive, primitive_ref,
};
use jax::_src::dtypes::DType;
use jax::_src::effects::Effects;
use jax::_src::interpreters::mlir::{aval_to_ir_type, dtype_to_ir_type, lower_jaxpr_to_stablehlo};
use jax::_src::source_info_util::new_source_info;
use num_bigint::BigInt;

struct Ctx;
impl JaxprEqnContextProvider for Ctx {
    fn current_xla_metadata(&self) -> Result<Option<Vec<(String, CoreIrValue)>>, SourceError> {
        Ok(None)
    }
    fn jaxpr_eqn_ctx_values(&self) -> Result<Vec<CoreIrValue>, SourceError> {
        Ok(Vec::new())
    }
}
impl JaxprConstructionRuntime for Ctx {
    fn enable_checks(&self) -> bool {
        false
    }
}

fn shaped(dims: &[i64], dtype: DType) -> ShapedArray {
    ShapedArray::new(
        dims.iter().copied().map(BigInt::from).collect(),
        dtype,
        false,
    )
}

fn eqn(invars: Vec<Atom>, outvars: Vec<Var>, name: &str) -> JaxprEqn {
    new_jaxpr_eqn(
        invars,
        outvars,
        primitive_ref(&primitive(name)),
        JaxprParams::default(),
        Effects::new(),
        Some(new_source_info()),
        JaxprEqnContext::new(&Ctx).unwrap(),
    )
}

#[test]
fn dtype_and_tensor_type_formatting() {
    assert_eq!(dtype_to_ir_type(DType::Bool).unwrap(), "i1");
    assert_eq!(dtype_to_ir_type(DType::Int32).unwrap(), "i32");
    assert_eq!(dtype_to_ir_type(DType::Float32).unwrap(), "f32");
    assert_eq!(dtype_to_ir_type(DType::Complex64).unwrap(), "complex<f32>");

    let scalar = AbstractValueRef::new(shaped(&[], DType::Float32));
    assert_eq!(aval_to_ir_type(&scalar).unwrap(), "tensor<f32>");

    let matrix = AbstractValueRef::new(shaped(&[2, 3], DType::Float64));
    assert_eq!(aval_to_ir_type(&matrix).unwrap(), "tensor<2x3xf64>");
}

#[test]
fn lowers_simple_add_neg_jaxpr_to_stablehlo() {
    let aval = AbstractValueRef::new(shaped(&[4], DType::Float32));
    let x = Var::new(aval.clone());
    let y = Var::new(aval.clone());
    let z = Var::new(aval.clone());
    let out = Var::new(aval);

    let add_eqn = eqn(vec![Atom::Var(x.clone()), Atom::Var(y.clone())], vec![z.clone()], "add");
    let neg_eqn = eqn(vec![Atom::Var(z)], vec![out.clone()], "neg");

    let jaxpr = Jaxpr::new_normal(
        &Ctx,
        vec![],
        vec![x, y],
        vec![Atom::Var(out)],
        vec![add_eqn, neg_eqn],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();
    let mlir = lower_jaxpr_to_stablehlo("main", &jaxpr).unwrap();
    assert!(mlir.contains("module @main {"), "{mlir}");
    assert!(
        mlir.contains(
            "func.func public @main(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32>"
        ),
        "{mlir}"
    );
    assert!(
        mlir.contains("%v0 = stablehlo.add %arg0, %arg1 : tensor<4xf32>"),
        "{mlir}"
    );
    assert!(
        mlir.contains("%v1 = stablehlo.negate %v0 : tensor<4xf32>"),
        "{mlir}"
    );
    assert!(mlir.contains("return %v1 : tensor<4xf32>"), "{mlir}");
}

#[test]
fn unsupported_primitive_returns_error() {
    let aval = AbstractValueRef::new(shaped(&[2], DType::Float32));
    let x = Var::new(aval.clone());
    let out = Var::new(aval);
    let bad_eqn = eqn(vec![Atom::Var(x.clone())], vec![out.clone()], "nonexistent_op_xyz");
    let jaxpr = Jaxpr::new_normal(
        &Ctx,
        vec![],
        vec![x],
        vec![Atom::Var(out)],
        vec![bad_eqn],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();
    assert!(lower_jaxpr_to_stablehlo("bad", &jaxpr).is_err());
}

#[test]
fn lowers_dot_general_and_iota_to_stablehlo() {
    let a_aval = AbstractValueRef::new(shaped(&[2, 3], DType::Float32));
    let b_aval = AbstractValueRef::new(shaped(&[3, 4], DType::Float32));
    let out_aval = AbstractValueRef::new(shaped(&[2, 4], DType::Float32));
    let a = Var::new(a_aval);
    let b = Var::new(b_aval);
    let out = Var::new(out_aval);
    let dot_eqn = eqn(vec![Atom::Var(a.clone()), Atom::Var(b.clone())], vec![out.clone()], "dot_general");
    let dot_jaxpr = Jaxpr::new_normal(
        &Ctx,
        vec![],
        vec![a, b],
        vec![Atom::Var(out)],
        vec![dot_eqn],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();
    let dot_mlir = lower_jaxpr_to_stablehlo("dot_fn", &dot_jaxpr).unwrap();
    assert!(
        dot_mlir.contains("stablehlo.dot %arg0, %arg1 : (tensor<2x3xf32>, tensor<3x4xf32>) -> tensor<2x4xf32>"),
        "{dot_mlir}"
    );

    let iota_out = Var::new(AbstractValueRef::new(shaped(&[5], DType::Int32)));
    let params = JaxprParams::default();
    params
        .write()
        .unwrap()
        .insert("dimension".to_owned(), std::sync::Arc::new(0i64));
    let iota_eqn = new_jaxpr_eqn(
        vec![],
        vec![iota_out.clone()],
        primitive_ref(&primitive("iota")),
        params,
        Effects::new(),
        Some(new_source_info()),
        JaxprEqnContext::new(&Ctx).unwrap(),
    );
    let iota_jaxpr = Jaxpr::new_normal(
        &Ctx,
        vec![],
        vec![],
        vec![Atom::Var(iota_out)],
        vec![iota_eqn],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();
    let iota_mlir = lower_jaxpr_to_stablehlo("iota_fn", &iota_jaxpr).unwrap();
    assert!(
        iota_mlir.contains("stablehlo.iota dim = 0 : tensor<5xi32>"),
        "{iota_mlir}"
    );
}
