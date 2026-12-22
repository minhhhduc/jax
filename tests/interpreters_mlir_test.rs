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
    eqn_with_params(invars, outvars, name, JaxprParams::default())
}

fn eqn_with_params(
    invars: Vec<Atom>,
    outvars: Vec<Var>,
    name: &str,
    params: JaxprParams,
) -> JaxprEqn {
    new_jaxpr_eqn(
        invars,
        outvars,
        primitive_ref(&primitive(name)),
        params,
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

#[test]
fn lowers_filecheck_math_contracts_to_stablehlo() {
    let float = AbstractValueRef::new(shaped(&[2], DType::Float32));
    let complex = AbstractValueRef::new(shaped(&[2], DType::Complex64));
    let uint = AbstractValueRef::new(shaped(&[2], DType::Uint32));
    let boolean = AbstractValueRef::new(shaped(&[2], DType::Bool));
    let x = Var::new(float.clone());
    let y = Var::new(float.clone());
    let c = Var::new(complex);
    let u = Var::new(uint);
    let acos = Var::new(float.clone());
    let next = Var::new(float.clone());
    let finite = Var::new(boolean);
    let real = Var::new(float.clone());
    let imag = Var::new(float.clone());
    let bitcast = Var::new(float);
    let eqns = vec![
        eqn(vec![Atom::Var(x.clone())], vec![acos.clone()], "acos"),
        eqn(
            vec![Atom::Var(acos), Atom::Var(y.clone())],
            vec![next.clone()],
            "nextafter",
        ),
        eqn(vec![Atom::Var(next)], vec![finite.clone()], "is_finite"),
        eqn(vec![Atom::Var(c.clone())], vec![real.clone()], "real"),
        eqn(vec![Atom::Var(c.clone())], vec![imag.clone()], "imag"),
        eqn(
            vec![Atom::Var(u.clone())],
            vec![bitcast.clone()],
            "bitcast_convert_type",
        ),
    ];
    let jaxpr = Jaxpr::new_normal(
        &Ctx,
        vec![],
        vec![x, y, c, u],
        vec![
            Atom::Var(finite),
            Atom::Var(real),
            Atom::Var(imag),
            Atom::Var(bitcast),
        ],
        eqns,
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();
    let mlir = lower_jaxpr_to_stablehlo("filecheck_math", &jaxpr).unwrap();
    assert!(mlir.contains("chlo.acos"), "{mlir}");
    assert!(mlir.contains("chlo.next_after"), "{mlir}");
    assert!(mlir.contains("stablehlo.is_finite"), "{mlir}");
    assert!(mlir.contains("stablehlo.real"), "{mlir}");
    assert!(mlir.contains("stablehlo.imag"), "{mlir}");
    assert!(mlir.contains("stablehlo.bitcast_convert"), "{mlir}");
}

#[test]
fn lowers_filecheck_array_and_custom_call_contracts() {
    let input = AbstractValueRef::new(shaped(&[2], DType::Float32));
    let joined = AbstractValueRef::new(shaped(&[4], DType::Float32));
    let x = Var::new(input.clone());
    let y = Var::new(input.clone());
    let concat = Var::new(joined.clone());
    let reversed = Var::new(joined.clone());
    let reduced = Var::new(AbstractValueRef::new(shaped(&[], DType::Float32)));
    let custom = Var::new(joined);
    let concat_params = JaxprParams::default();
    concat_params
        .write()
        .unwrap()
        .insert("dimension".to_owned(), std::sync::Arc::new(0i64));
    let rev_params = JaxprParams::default();
    rev_params.write().unwrap().insert(
        "dimensions".to_owned(),
        std::sync::Arc::new(vec![0i64]) as CoreIrValue,
    );
    let reduce_params = JaxprParams::default();
    reduce_params.write().unwrap().insert(
        "axes".to_owned(),
        std::sync::Arc::new(vec![0i64]) as CoreIrValue,
    );
    let custom_params = JaxprParams::default();
    custom_params.write().unwrap().insert(
        "call_target_name".to_owned(),
        std::sync::Arc::new("simple".to_owned()) as CoreIrValue,
    );
    custom_params.write().unwrap().insert(
        "api_version".to_owned(),
        std::sync::Arc::new(2i64) as CoreIrValue,
    );
    let jaxpr = Jaxpr::new_normal(
        &Ctx,
        vec![],
        vec![x.clone(), y.clone()],
        vec![Atom::Var(custom.clone())],
        vec![
            eqn_with_params(
                vec![Atom::Var(x.clone()), Atom::Var(y.clone())],
                vec![concat.clone()],
                "concatenate",
                concat_params,
            ),
            eqn_with_params(
                vec![Atom::Var(concat.clone())],
                vec![reversed.clone()],
                "rev",
                rev_params,
            ),
            eqn_with_params(
                vec![Atom::Var(reversed.clone())],
                vec![reduced.clone()],
                "reduce_sum",
                reduce_params,
            ),
            eqn_with_params(
                vec![Atom::Var(concat)],
                vec![custom.clone()],
                "custom_call",
                custom_params,
            ),
        ],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();
    let mlir = lower_jaxpr_to_stablehlo("filecheck_array", &jaxpr).unwrap();
    assert!(mlir.contains("stablehlo.concatenate"), "{mlir}");
    assert!(mlir.contains("stablehlo.reverse"), "{mlir}");
    assert!(mlir.contains("stablehlo.reduce"), "{mlir}");
    assert!(mlir.contains("stablehlo.custom_call @simple"), "{mlir}");
}

#[test]
fn lowers_filecheck_padding_sort_and_top_k_contracts() {
    let input_aval = AbstractValueRef::new(shaped(&[2], DType::Float32));
    let scalar_aval = AbstractValueRef::new(shaped(&[], DType::Float32));
    let padded_aval = AbstractValueRef::new(shaped(&[4], DType::Float32));
    let index_aval = AbstractValueRef::new(shaped(&[1], DType::Int32));
    let x = Var::new(input_aval);
    let pad_value = Var::new(scalar_aval);
    let padded = Var::new(padded_aval.clone());
    let sorted = Var::new(padded_aval);
    let top_values = Var::new(AbstractValueRef::new(shaped(&[1], DType::Float32)));
    let top_indices = Var::new(index_aval);
    let pad_params = JaxprParams::default();
    for (key, value) in [
        ("padding_low", vec![1i64]),
        ("padding_high", vec![1i64]),
        ("padding_interior", vec![0i64]),
    ] {
        pad_params
            .write()
            .unwrap()
            .insert(key.to_owned(), std::sync::Arc::new(value) as CoreIrValue);
    }
    let sort_params = JaxprParams::default();
    sort_params
        .write()
        .unwrap()
        .insert("dimension".to_owned(), std::sync::Arc::new(0i64));
    sort_params.write().unwrap().insert(
        "is_stable".to_owned(),
        std::sync::Arc::new(true) as CoreIrValue,
    );
    let top_k_params = JaxprParams::default();
    top_k_params
        .write()
        .unwrap()
        .insert("k".to_owned(), std::sync::Arc::new(1i64));
    let jaxpr = Jaxpr::new_normal(
        &Ctx,
        vec![],
        vec![x.clone(), pad_value.clone()],
        vec![
            Atom::Var(padded.clone()),
            Atom::Var(sorted.clone()),
            Atom::Var(top_values.clone()),
            Atom::Var(top_indices.clone()),
        ],
        vec![
            eqn_with_params(
                vec![Atom::Var(x.clone()), Atom::Var(pad_value)],
                vec![padded.clone()],
                "pad",
                pad_params,
            ),
            eqn_with_params(
                vec![Atom::Var(padded.clone())],
                vec![sorted.clone()],
                "sort",
                sort_params,
            ),
            eqn_with_params(
                vec![Atom::Var(sorted)],
                vec![top_values.clone(), top_indices.clone()],
                "top_k",
                top_k_params,
            ),
        ],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();
    let mlir = lower_jaxpr_to_stablehlo("filecheck_shape", &jaxpr).unwrap();
    assert!(mlir.contains("stablehlo.pad"), "{mlir}");
    assert!(mlir.contains("stablehlo.sort"), "{mlir}");
    assert!(mlir.contains("chlo.top_k"), "{mlir}");
}

#[test]
fn filecheck_module_names_are_preserved() {
    let jaxpr = Jaxpr::new_normal(
        &Ctx,
        vec![],
        vec![],
        vec![],
        vec![],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();
    for name in ["jit_neg", "jit_foo"] {
        let mlir = lower_jaxpr_to_stablehlo(name, &jaxpr).unwrap();
        assert!(mlir.starts_with(&format!("module @{name} {{")), "{mlir}");
    }
}

#[test]
fn filecheck_dtype_and_shape_goldens_match_stablehlo_spelling() {
    for (dtype, spelling) in [
        (DType::Bool, "i1"),
        (DType::Int8, "i8"),
        (DType::Int16, "i16"),
        (DType::Int32, "i32"),
        (DType::Int64, "i64"),
        (DType::Uint8, "ui8"),
        (DType::Uint16, "ui16"),
        (DType::Uint32, "ui32"),
        (DType::Uint64, "ui64"),
        (DType::Float16, "f16"),
        (DType::Float32, "f32"),
        (DType::Float64, "f64"),
        (DType::Complex64, "complex<f32>"),
        (DType::Complex128, "complex<f64>"),
    ] {
        assert_eq!(dtype_to_ir_type(dtype).unwrap(), spelling);
    }
    assert_eq!(
        aval_to_ir_type(&AbstractValueRef::new(shaped(&[0], DType::Int16))).unwrap(),
        "tensor<0xi16>"
    );
    assert_eq!(
        aval_to_ir_type(&AbstractValueRef::new(shaped(&[2, 3, 4], DType::Int64))).unwrap(),
        "tensor<2x3x4xi64>"
    );
}
