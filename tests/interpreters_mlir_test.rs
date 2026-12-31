use jax::_src::core::{
    AbstractValueRef, Atom, CoreIrValue, Jaxpr, JaxprConstructionRuntime, JaxprEqn,
    JaxprEqnContext, JaxprEqnContextProvider, JaxprParams, Literal, ShapedArray, SourceError, Var,
    new_jaxpr_eqn, primitive, primitive_ref,
};
use jax::_src::dtypes::DType;
use jax::_src::effects::Effects;
use jax::_src::ndarray_host::{NdArrayValue, NdArrayScalar};
use jax::_src::interpreters::mlir::{
    aval_to_ir_type, dtype_to_ir_type, lower_jaxpr_to_stablehlo,
    lower_jaxpr_to_stablehlo_with_consts,
};
use jax::_src::literals::{TypedComplex, TypedFloat, TypedInt, TypedNdArray};
use jax::_src::source_info_util::new_source_info;
use num_bigint::BigInt;
use std::sync::Arc;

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

#[test]
fn lowers_scalar_and_ndarray_host_literals_to_stablehlo_constant() {
    let f32_aval = AbstractValueRef::new(shaped(&[], DType::Float32));
    let x = Var::new(f32_aval.clone());
    let out = Var::new(f32_aval.clone());
    let two = Literal::new(
        Arc::new(NdArrayValue::scalar(NdArrayScalar::F32(2.0)).unwrap()) as CoreIrValue,
        f32_aval.clone(),
    );
    let jaxpr = Jaxpr::new_normal(
        &Ctx,
        vec![],
        vec![x.clone()],
        vec![Atom::Var(out.clone())],
        vec![eqn(
            vec![Atom::Var(x), Atom::Literal(two)],
            vec![out],
            "mul",
        )],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();
    let mlir = lower_jaxpr_to_stablehlo("lit_mul", &jaxpr).unwrap();
    let const_pos = mlir
        .find("stablehlo.constant dense<2.0> : tensor<f32>")
        .expect(&mlir);
    let mul_pos = mlir.find("stablehlo.multiply").expect(&mlir);
    assert!(const_pos < mul_pos, "{mlir}");

    // Outvar literals, splat NdArrayValue, TypedNdArray, nested small tensor, bool/int/uint/float.
    let splat_aval = AbstractValueRef::new(shaped(&[2, 3], DType::Float32));
    let splat_arr = NdArrayValue::full(vec![2, 3], NdArrayScalar::F32(0.5)).unwrap();
    let small_aval = AbstractValueRef::new(shaped(&[2, 2], DType::Int32));
    let small_arr = NdArrayValue::from_vec_i32(vec![1, -2, 3, 4])
        .reshape(&[2, 2])
        .unwrap();
    let typed_arr = TypedNdArray::new(
        NdArrayValue::from_vec_u8(vec![7, 8, 9]),
        Some(shaped(&[3], DType::Uint8)),
    );
    let empty_aval = AbstractValueRef::new(shaped(&[0], DType::Float32));
    let empty_arr = NdArrayValue::zeros(vec![0], DType::Float32).unwrap();
    let inf_lit = Literal::new(Arc::new(f32::NEG_INFINITY) as CoreIrValue, f32_aval.clone());
    let bool_aval = AbstractValueRef::new(shaped(&[], DType::Bool));
    let uint_aval = AbstractValueRef::new(shaped(&[], DType::Uint64));
    let int_aval = AbstractValueRef::new(shaped(&[], DType::Int32));

    let out_jaxpr = Jaxpr::new_normal(
        &Ctx,
        vec![],
        vec![],
        vec![
            Atom::Literal(Literal::new(Arc::new(splat_arr) as CoreIrValue, splat_aval)),
            Atom::Literal(Literal::new(Arc::new(small_arr) as CoreIrValue, small_aval)),
            Atom::Literal(Literal::new(
                Arc::new(typed_arr) as CoreIrValue,
                AbstractValueRef::new(shaped(&[3], DType::Uint8)),
            )),
            Atom::Literal(Literal::new(Arc::new(empty_arr) as CoreIrValue, empty_aval)),
            Atom::Literal(inf_lit),
            Atom::Literal(Literal::new(Arc::new(true) as CoreIrValue, bool_aval)),
            Atom::Literal(Literal::new(
                Arc::new(TypedInt::new(BigInt::from(42), DType::Uint64)) as CoreIrValue,
                uint_aval,
            )),
            Atom::Literal(Literal::new(
                Arc::new(TypedFloat::new(0.25, DType::Float32)) as CoreIrValue,
                f32_aval.clone(),
            )),
            Atom::Literal(Literal::new(Arc::new(-5_i32) as CoreIrValue, int_aval)),
        ],
        vec![],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();
    let out_mlir = lower_jaxpr_to_stablehlo("lit_outs", &out_jaxpr).unwrap();
    assert!(
        out_mlir.contains("stablehlo.constant dense<0.5> : tensor<2x3xf32>"),
        "{out_mlir}"
    );
    assert!(
        out_mlir.contains("stablehlo.constant dense<[[1, -2], [3, 4]]> : tensor<2x2xi32>"),
        "{out_mlir}"
    );
    assert!(
        out_mlir.contains("stablehlo.constant dense<[7, 8, 9]> : tensor<3xui8>"),
        "{out_mlir}"
    );
    assert!(
        out_mlir.contains("stablehlo.constant dense<> : tensor<0xf32>"),
        "{out_mlir}"
    );
    assert!(
        out_mlir.contains("stablehlo.constant dense<0xFF800000> : tensor<f32>"),
        "{out_mlir}"
    );
    assert!(
        out_mlir.contains("stablehlo.constant dense<true> : tensor<i1>"),
        "{out_mlir}"
    );
    assert!(
        out_mlir.contains("stablehlo.constant dense<42> : tensor<ui64>"),
        "{out_mlir}"
    );
    assert!(
        out_mlir.contains("stablehlo.constant dense<0.25> : tensor<f32>"),
        "{out_mlir}"
    );
    assert!(
        out_mlir.contains("stablehlo.constant dense<-5> : tensor<i32>"),
        "{out_mlir}"
    );
}

#[test]
fn unsupported_and_oversized_literals_return_not_implemented() {
    let complex_aval = AbstractValueRef::new(shaped(&[], DType::Complex64));
    let complex_lit = Literal::new(
        Arc::new(TypedComplex::new(1.0, 2.0, DType::Complex64)) as CoreIrValue,
        complex_aval,
    );
    let complex_jaxpr = Jaxpr::new_normal(
        &Ctx,
        vec![],
        vec![],
        vec![Atom::Literal(complex_lit)],
        vec![],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();
    let err = lower_jaxpr_to_stablehlo("bad_complex", &complex_jaxpr).unwrap_err();
    assert!(err.to_string().contains("not yet implemented"), "{err}");

    let big_aval = AbstractValueRef::new(shaped(&[100], DType::Int32));
    let big_arr = NdArrayValue::from_vec_i32((0..100).collect());
    let big_jaxpr = Jaxpr::new_normal(
        &Ctx,
        vec![],
        vec![],
        vec![Atom::Literal(Literal::new(
            Arc::new(big_arr) as CoreIrValue,
            big_aval,
        ))],
        vec![],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();
    let err = lower_jaxpr_to_stablehlo("bad_big", &big_jaxpr).unwrap_err();
    assert!(err.to_string().contains("exceeds inline constant limit"), "{err}");
}

#[test]
fn lowers_inline_constvars_and_returns_remaining_runtime_indices() {
    let scalar_aval = AbstractValueRef::new(shaped(&[], DType::Float32));
    let big_aval = AbstractValueRef::new(shaped(&[100], DType::Float32));
    let c_scalar = Var::new(scalar_aval.clone());
    let c_big = Var::new(big_aval.clone());
    let x = Var::new(big_aval.clone());
    let scaled = Var::new(big_aval.clone());
    let out = Var::new(big_aval.clone());

    let scale_val = Arc::new(NdArrayValue::scalar(NdArrayScalar::F32(2.0)).unwrap()) as CoreIrValue;
    let big_val =
        Arc::new(NdArrayValue::from_vec_f32((0..100).map(|i| i as f32).collect())) as CoreIrValue;

    let jaxpr = Jaxpr::new_normal(
        &Ctx,
        vec![c_scalar.clone(), c_big.clone()],
        vec![x.clone()],
        vec![Atom::Var(out.clone())],
        vec![
            eqn(
                vec![Atom::Var(x), Atom::Var(c_scalar)],
                vec![scaled.clone()],
                "mul",
            ),
            eqn(
                vec![Atom::Var(scaled), Atom::Var(c_big)],
                vec![out],
                "add",
            ),
        ],
        Effects::new(),
        None,
        false,
        Some(vec![scale_val.clone(), big_val.clone()]),
    )
    .unwrap();

    let (mlir, remaining) =
        lower_jaxpr_to_stablehlo_with_consts("inline_consts", &jaxpr, &[scale_val, big_val])
            .unwrap();
    assert_eq!(remaining, vec![1], "{mlir}");
    assert!(
        mlir.contains("func.func public @main(%arg0: tensor<100xf32>, %arg1: tensor<100xf32>) -> tensor<100xf32>"),
        "{mlir}"
    );
    let const_pos = mlir
        .find("    %c0 = stablehlo.constant dense<2.0> : tensor<f32>")
        .expect(&mlir);
    let bcast_pos = mlir
        .find("stablehlo.broadcast_in_dim %c0, dims = [] : (tensor<f32>) -> tensor<100xf32>")
        .expect(&mlir);
    let mul_pos = mlir
        .find("stablehlo.multiply %arg1, %v1 : tensor<100xf32>")
        .expect(&mlir);
    assert!(const_pos < bcast_pos && bcast_pos < mul_pos, "{mlir}");
    assert!(
        mlir.contains("stablehlo.add %v0, %arg0 : tensor<100xf32>"),
        "{mlir}"
    );
}

#[test]
fn dumps_and_checks_four_benchmark_stablehlo_modules() {
    use jax::_src::api::trace_to_jaxpr;
    use jax::numpy as jnp;
    use jax::{JaxCallable, grad, lax, vmap};

    let f32_shaped = |dims: &[i64]| shaped(dims, DType::Float32);

    // 1. polynomial: (a + b) * a + 2.0 on [4194304] f32
    let (poly_jaxpr, poly_consts) = trace_to_jaxpr(
        |args| {
            let s = jnp::add(&args[0], &args[1])?;
            let p = jnp::multiply(&s, &args[0])?;
            Ok(vec![jnp::add(&p, &jnp::scalar_f32(2.0)?)?])
        },
        &[f32_shaped(&[4_194_304]), f32_shaped(&[4_194_304])],
    )
    .expect("trace polynomial");
    let (poly_mlir, poly_rem) =
        lower_jaxpr_to_stablehlo_with_consts("polynomial", &poly_jaxpr, &poly_consts)
            .expect("lower polynomial");

    // 2. vmap_grad_sum_sq: vmap(grad(sum(x * x))) on [2048, 1024] f32
    let sum_sq = |args: &[CoreIrValue]| -> Result<Vec<CoreIrValue>, jax::_src::core::CoreIrError> {
        let sq = jnp::multiply(&args[0], &args[0])?;
        Ok(vec![lax::reduce_sum(&sq, &[0])?])
    };
    let vg = vmap(grad(sum_sq));
    let (vg_jaxpr, vg_consts) =
        trace_to_jaxpr(|args| vg.call_values(args), &[f32_shaped(&[2048, 1024])])
            .expect("trace vmap_grad_sum_sq");
    let (vg_mlir, vg_rem) =
        lower_jaxpr_to_stablehlo_with_consts("vmap_grad_sum_sq", &vg_jaxpr, &vg_consts)
            .expect("lower vmap_grad_sum_sq");

    // 3. matmul_1024: jnp::matmul(a, b) on [1024, 1024] f32
    let (mm_jaxpr, mm_consts) = trace_to_jaxpr(
        |args| Ok(vec![jnp::matmul(&args[0], &args[1])?]),
        &[f32_shaped(&[1024, 1024]), f32_shaped(&[1024, 1024])],
    )
    .expect("trace matmul_1024");
    let (mm_mlir, mm_rem) =
        lower_jaxpr_to_stablehlo_with_consts("matmul_1024", &mm_jaxpr, &mm_consts)
            .expect("lower matmul_1024");

    // 4. mlp_forward_512: h1 = matmul(x, w1) + b1; a1 = (h1 + abs(h1)) * 0.5; matmul(a1, w2)
    let (mlp_jaxpr, mlp_consts) = trace_to_jaxpr(
        |args| {
            let h1 = jnp::add(&jnp::matmul(&args[0], &args[1])?, &args[2])?;
            let a1 = jnp::multiply(&jnp::add(&h1, &jnp::abs(&h1)?)?, &jnp::scalar_f32(0.5)?)?;
            Ok(vec![jnp::matmul(&a1, &args[3])?])
        },
        &[
            f32_shaped(&[512, 512]),
            f32_shaped(&[512, 1024]),
            f32_shaped(&[512, 1024]),
            f32_shaped(&[1024, 512]),
        ],
    )
    .expect("trace mlp_forward_512");
    let (mlp_mlir, mlp_rem) =
        lower_jaxpr_to_stablehlo_with_consts("mlp_forward_512", &mlp_jaxpr, &mlp_consts)
            .expect("lower mlp_forward_512");

    // Dump all 4 modules before asserting so any failure shows full MLIR.
    for (name, mlir, rem) in [
        ("polynomial", &poly_mlir, &poly_rem),
        ("vmap_grad_sum_sq", &vg_mlir, &vg_rem),
        ("matmul_1024", &mm_mlir, &mm_rem),
        ("mlp_forward_512", &mlp_mlir, &mlp_rem),
    ] {
        eprintln!("=== {name} (remaining_const_indices = {rem:?}) ===\n{mlir}\n");
    }

    for (name, mlir, rem) in [
        ("polynomial", &poly_mlir, &poly_rem),
        ("vmap_grad_sum_sq", &vg_mlir, &vg_rem),
        ("matmul_1024", &mm_mlir, &mm_rem),
        ("mlp_forward_512", &mlp_mlir, &mlp_rem),
    ] {
        assert!(
            rem.is_empty(),
            "{name} leaked runtime consts: {rem:?}\n{mlir}"
        );
        assert!(
            !mlir.contains("reducer ="),
            "{name} emitted invalid legacy reducer attr:\n{mlir}"
        );
        assert!(
            mlir.contains("func.func public @main("),
            "{name} missing @main:\n{mlir}"
        );
    }

    assert!(
        poly_mlir.contains("stablehlo.constant dense<2.0> : tensor<f32>")
            && poly_mlir.contains(
                "stablehlo.broadcast_in_dim %c0, dims = [] : (tensor<f32>) -> tensor<4194304xf32>"
            ),
        "{poly_mlir}"
    );
    assert!(
        mlp_mlir.contains("stablehlo.constant dense<0.5> : tensor<f32>")
            && mlp_mlir.contains(
                "stablehlo.broadcast_in_dim %c0, dims = [] : (tensor<f32>) -> tensor<512x1024xf32>"
            ),
        "{mlp_mlir}"
    );
    assert!(
        mm_mlir.contains("stablehlo.dot_general") && mm_mlir.contains("contracting_dims = [1] x [0]"),
        "{mm_mlir}"
    );
    assert!(
        mlp_mlir.contains("stablehlo.dot_general")
            && mlp_mlir.contains("contracting_dims = [1] x [0]"),
        "{mlp_mlir}"
    );
    assert!(
        vg_mlir.contains("stablehlo.constant dense<1.0> : tensor<f32>")
            && vg_mlir.contains("stablehlo.broadcast_in_dim"),
        "{vg_mlir}"
    );
}

#[test]
fn lowers_binary_elementwise_with_scalar_and_shape_broadcast() {
    let vec_aval = AbstractValueRef::new(shaped(&[4], DType::Float32));
    let scalar_aval = AbstractValueRef::new(shaped(&[], DType::Float32));
    let mat_aval = AbstractValueRef::new(shaped(&[2, 4], DType::Float32));
    let row_aval = AbstractValueRef::new(shaped(&[1, 4], DType::Float32));
    let col_aval = AbstractValueRef::new(shaped(&[2, 1], DType::Float32));
    let bool_mat_aval = AbstractValueRef::new(shaped(&[2, 4], DType::Bool));

    let x = Var::new(vec_aval.clone());
    let s = Var::new(scalar_aval.clone());
    let add_out = Var::new(vec_aval);
    let r = Var::new(row_aval);
    let c = Var::new(col_aval);
    let mul_out = Var::new(mat_aval);
    let cmp_out = Var::new(bool_mat_aval);
    let s_val = Arc::new(NdArrayValue::scalar(NdArrayScalar::F32(2.0)).unwrap()) as CoreIrValue;

    let jaxpr = Jaxpr::new_normal(
        &Ctx,
        vec![s.clone()],
        vec![x.clone(), r.clone(), c.clone()],
        vec![Atom::Var(add_out.clone()), Atom::Var(cmp_out.clone())],
        vec![
            eqn(
                vec![Atom::Var(x), Atom::Var(s)],
                vec![add_out],
                "add",
            ),
            eqn(
                vec![Atom::Var(r.clone()), Atom::Var(c.clone())],
                vec![mul_out.clone()],
                "mul",
            ),
            eqn(
                vec![Atom::Var(mul_out), Atom::Var(r)],
                vec![cmp_out],
                "gt",
            ),
        ],
        Effects::new(),
        None,
        false,
        Some(vec![s_val.clone()]),
    )
    .unwrap();

    let (mlir, rem) =
        lower_jaxpr_to_stablehlo_with_consts("bcast_bin", &jaxpr, &[s_val]).unwrap();
    assert!(rem.is_empty(), "{rem:?}\n{mlir}");
    let const_pos = mlir
        .find("%c0 = stablehlo.constant dense<2.0> : tensor<f32>")
        .expect(&mlir);
    let bcast_scalar_pos = mlir
        .find("stablehlo.broadcast_in_dim %c0, dims = [] : (tensor<f32>) -> tensor<4xf32>")
        .expect(&mlir);
    let add_pos = mlir.find("stablehlo.add %arg0, ").expect(&mlir);
    assert!(const_pos < bcast_scalar_pos && bcast_scalar_pos < add_pos, "{mlir}");
    assert!(
        mlir.contains(
            "stablehlo.broadcast_in_dim %arg1, dims = [0, 1] : (tensor<1x4xf32>) -> tensor<2x4xf32>"
        ),
        "{mlir}"
    );
    assert!(
        mlir.contains(
            "stablehlo.broadcast_in_dim %arg2, dims = [0, 1] : (tensor<2x1xf32>) -> tensor<2x4xf32>"
        ),
        "{mlir}"
    );
    assert!(
        mlir.contains("stablehlo.compare GT, "),
        "{mlir}"
    );
    assert!(
        mlir.contains("-> tensor<2x4xi1>"),
        "{mlir}"
    );
}

#[test]
fn validates_reduction_identities_and_literal_bounds() {
    let reduce_jaxpr = |dtype: DType, prim: &str| {
        let in_aval = AbstractValueRef::new(shaped(&[4], dtype));
        let out_aval = AbstractValueRef::new(shaped(&[], dtype));
        let x = Var::new(in_aval);
        let out = Var::new(out_aval);
        let params = JaxprParams::default();
        params.write().unwrap().insert(
            "axes".to_owned(),
            Arc::new(vec![0i64]) as CoreIrValue,
        );
        Jaxpr::new_normal(
            &Ctx,
            vec![],
            vec![x.clone()],
            vec![Atom::Var(out.clone())],
            vec![eqn_with_params(vec![Atom::Var(x)], vec![out], prim, params)],
            Effects::new(),
            None,
            false,
            None,
        )
        .unwrap()
    };

    // Unsigned reduce_and emits max unsigned literal (never -1).
    for (dtype, expected) in [
        (DType::Uint8, "dense<255> : tensor<ui8>"),
        (DType::Uint16, "dense<65535> : tensor<ui16>"),
        (DType::Uint32, "dense<4294967295> : tensor<ui32>"),
        (DType::Uint64, "dense<18446744073709551615> : tensor<ui64>"),
        (DType::Int8, "dense<-1> : tensor<i8>"),
        (DType::Bool, "dense<true> : tensor<i1>"),
    ] {
        let mlir = lower_jaxpr_to_stablehlo("r_and", &reduce_jaxpr(dtype, "reduce_and")).unwrap();
        assert!(mlir.contains(expected), "{dtype:?}: {mlir}");
    }

    // Bool sum/prod/or/xor use false/true.
    let i1_sum = lower_jaxpr_to_stablehlo("i1_sum", &reduce_jaxpr(DType::Bool, "reduce_sum")).unwrap();
    assert!(i1_sum.contains("dense<false> : tensor<i1>"), "{i1_sum}");
    let i1_prod = lower_jaxpr_to_stablehlo("i1_prod", &reduce_jaxpr(DType::Bool, "reduce_prod")).unwrap();
    assert!(i1_prod.contains("dense<true> : tensor<i1>"), "{i1_prod}");

    // Bitwise reductions reject floats; sum/prod reject complex.
    assert!(lower_jaxpr_to_stablehlo("f_and", &reduce_jaxpr(DType::Float32, "reduce_and")).is_err());
    assert!(lower_jaxpr_to_stablehlo("f_or", &reduce_jaxpr(DType::Float32, "reduce_or")).is_err());
    assert!(lower_jaxpr_to_stablehlo("c_sum", &reduce_jaxpr(DType::Complex64, "reduce_sum")).is_err());
    assert!(lower_jaxpr_to_stablehlo("c_prod", &reduce_jaxpr(DType::Complex64, "reduce_prod")).is_err());

    // Overflowing finite f16/bf16 literals narrow to canonical +-inf hex.
    let lit_jaxpr = |val: CoreIrValue, dtype: DType| {
        Jaxpr::new_normal(
            &Ctx,
            vec![],
            vec![],
            vec![Atom::Literal(Literal::new(
                val,
                AbstractValueRef::new(shaped(&[], dtype)),
            ))],
            vec![],
            Effects::new(),
            None,
            false,
            None,
        )
        .unwrap()
    };
    let f16_ovf = lower_jaxpr_to_stablehlo("f16_ovf", &lit_jaxpr(Arc::new(1e5_f64), DType::Float16)).unwrap();
    assert!(f16_ovf.contains("dense<0x7C00> : tensor<f16>"), "{f16_ovf}");
    let bf16_novf = lower_jaxpr_to_stablehlo("bf16_novf", &lit_jaxpr(Arc::new(-1e50_f64), DType::Bfloat16)).unwrap();
    assert!(bf16_novf.contains("dense<0xFF80> : tensor<bf16>"), "{bf16_novf}");

    // Out-of-range integer literals return ValueError; valid Int2/Uint2 succeed.
    assert!(lower_jaxpr_to_stablehlo("i8_ovf", &lit_jaxpr(Arc::new(1000_i64), DType::Int8)).is_err());
    assert!(lower_jaxpr_to_stablehlo("u8_ovf", &lit_jaxpr(Arc::new(256_i64), DType::Uint8)).is_err());
    assert!(lower_jaxpr_to_stablehlo("i2_ovf", &lit_jaxpr(Arc::new(2_i64), DType::Int2)).is_err());
    let u2_ok = lower_jaxpr_to_stablehlo("u2_ok", &lit_jaxpr(Arc::new(3_i64), DType::Uint2)).unwrap();
    assert!(u2_ok.contains("dense<3> : tensor<ui2>"), "{u2_ok}");

    // Int1 maps to i1 (false/true); out-of-range Int1 errors; Uint1 stays decimal ui1.
    let i1_zero = lower_jaxpr_to_stablehlo("i1_0", &lit_jaxpr(Arc::new(0_i64), DType::Int1)).unwrap();
    assert!(i1_zero.contains("dense<false> : tensor<i1>"), "{i1_zero}");
    let i1_one = lower_jaxpr_to_stablehlo("i1_1", &lit_jaxpr(Arc::new(1_i64), DType::Int1)).unwrap();
    assert!(i1_one.contains("dense<true> : tensor<i1>"), "{i1_one}");
    let i1_neg = lower_jaxpr_to_stablehlo("i1_m1", &lit_jaxpr(Arc::new(-1_i64), DType::Int1)).unwrap();
    assert!(i1_neg.contains("dense<true> : tensor<i1>"), "{i1_neg}");
    assert!(lower_jaxpr_to_stablehlo("i1_ovf", &lit_jaxpr(Arc::new(2_i64), DType::Int1)).is_err());
    let u1_ok = lower_jaxpr_to_stablehlo("u1_1", &lit_jaxpr(Arc::new(1_i64), DType::Uint1)).unwrap();
    assert!(u1_ok.contains("dense<1> : tensor<ui1>"), "{u1_ok}");
}

#[test]
fn lowers_valid_select_n_pad_rev_sort_and_integer_pow() {
    use jax::_src::tree_util::RustTreeTuple;

    // select_n bool (valid syntax without `->`) and integer `which` (compare LT tree).
    let b_aval = AbstractValueRef::new(shaped(&[], DType::Bool));
    let i_aval = AbstractValueRef::new(shaped(&[], DType::Int32));
    let f_aval = AbstractValueRef::new(shaped(&[4], DType::Float32));
    let p_b = Var::new(b_aval);
    let p_i = Var::new(i_aval);
    let c0 = Var::new(f_aval.clone());
    let c1 = Var::new(f_aval.clone());
    let c2 = Var::new(f_aval.clone());
    let o_b = Var::new(f_aval.clone());
    let o_i = Var::new(f_aval.clone());
    let sel_jaxpr = Jaxpr::new_normal(
        &Ctx,
        vec![],
        vec![p_b.clone(), p_i.clone(), c0.clone(), c1.clone(), c2.clone()],
        vec![Atom::Var(o_b.clone()), Atom::Var(o_i.clone())],
        vec![
            eqn(
                vec![Atom::Var(p_b), Atom::Var(c0.clone()), Atom::Var(c1.clone())],
                vec![o_b],
                "select_n",
            ),
            eqn(
                vec![Atom::Var(p_i), Atom::Var(c0), Atom::Var(c1), Atom::Var(c2)],
                vec![o_i],
                "select_n",
            ),
        ],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();
    let sel_mlir = lower_jaxpr_to_stablehlo("sel_test", &sel_jaxpr).unwrap();
    assert!(
        sel_mlir.contains("stablehlo.select %arg0, %arg3, %arg2 : tensor<i1>, tensor<4xf32>"),
        "{sel_mlir}"
    );
    assert!(!sel_mlir.contains("tensor<4xf32> -> tensor<4xf32>"), "{sel_mlir}");
    assert!(sel_mlir.contains("stablehlo.compare LT,"), "{sel_mlir}");

    // pad with padding_config triples emits array<i64: ...> (not dense<[...]>).
    let x_pad = Var::new(AbstractValueRef::new(shaped(&[2], DType::Float32)));
    let pv = Var::new(AbstractValueRef::new(shaped(&[], DType::Float32)));
    let y_pad = Var::new(AbstractValueRef::new(shaped(&[5], DType::Float32)));
    let pad_params = JaxprParams::default();
    let triple = Arc::new(RustTreeTuple(vec![
        Arc::new(BigInt::from(1)) as CoreIrValue,
        Arc::new(BigInt::from(1)) as CoreIrValue,
        Arc::new(BigInt::from(1)) as CoreIrValue,
    ])) as CoreIrValue;
    pad_params.write().unwrap().insert(
        "padding_config".to_owned(),
        Arc::new(RustTreeTuple(vec![triple])) as CoreIrValue,
    );
    let pad_jaxpr = Jaxpr::new_normal(
        &Ctx,
        vec![],
        vec![x_pad.clone(), pv.clone()],
        vec![Atom::Var(y_pad.clone())],
        vec![eqn_with_params(
            vec![Atom::Var(x_pad), Atom::Var(pv)],
            vec![y_pad],
            "pad",
            pad_params,
        )],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();
    let pad_mlir = lower_jaxpr_to_stablehlo("pad_cfg", &pad_jaxpr).unwrap();
    assert!(
        pad_mlir.contains("edge_padding_low = array<i64: 1>, edge_padding_high = array<i64: 1>, interior_padding = array<i64: 1>"),
        "{pad_mlir}"
    );

    // rev emits array<i64: ...>; sort emits mandatory comparator region.
    let xr = Var::new(f_aval.clone());
    let yr = Var::new(f_aval.clone());
    let ys = Var::new(f_aval.clone());
    let rev_params = JaxprParams::default();
    rev_params
        .write()
        .unwrap()
        .insert("dimensions".to_owned(), Arc::new(vec![0i64]) as CoreIrValue);
    let sort_params = JaxprParams::default();
    sort_params
        .write()
        .unwrap()
        .insert("dimension".to_owned(), Arc::new(0i64) as CoreIrValue);
    let rs_jaxpr = Jaxpr::new_normal(
        &Ctx,
        vec![],
        vec![xr.clone()],
        vec![Atom::Var(ys.clone())],
        vec![
            eqn_with_params(vec![Atom::Var(xr)], vec![yr.clone()], "rev", rev_params),
            eqn_with_params(vec![Atom::Var(yr)], vec![ys], "sort", sort_params),
        ],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();
    let rs_mlir = lower_jaxpr_to_stablehlo("rev_sort", &rs_jaxpr).unwrap();
    assert!(rs_mlir.contains("dimensions = array<i64: 0>"), "{rs_mlir}");
    assert!(
        rs_mlir.contains("^bb0(%sort_lhs0: tensor<f32>, %sort_rhs0: tensor<f32>):"),
        "{rs_mlir}"
    );
    assert!(rs_mlir.contains("stablehlo.return %sort_cmp : tensor<i1>"), "{rs_mlir}");

    // Bool (i1) sort comparator uses UNSIGNED compare type.
    let xb = Var::new(AbstractValueRef::new(shaped(&[4], DType::Bool)));
    let yb = Var::new(AbstractValueRef::new(shaped(&[4], DType::Bool)));
    let b_sort_params = JaxprParams::default();
    b_sort_params
        .write()
        .unwrap()
        .insert("dimension".to_owned(), Arc::new(0i64) as CoreIrValue);
    let b_sort_jaxpr = Jaxpr::new_normal(
        &Ctx,
        vec![],
        vec![xb.clone()],
        vec![Atom::Var(yb.clone())],
        vec![eqn_with_params(vec![Atom::Var(xb)], vec![yb], "sort", b_sort_params)],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();
    let b_sort_mlir = lower_jaxpr_to_stablehlo("bool_sort", &b_sort_jaxpr).unwrap();
    assert!(
        b_sort_mlir.contains(
            "stablehlo.compare LT, %sort_lhs0, %sort_rhs0, UNSIGNED : (tensor<i1>, tensor<i1>) -> tensor<i1>"
        ),
        "{b_sort_mlir}"
    );

    // integer_pow supports y == 0 and negative float exponents.
    let xp = Var::new(f_aval.clone());
    let p0 = Var::new(f_aval.clone());
    let pm2 = Var::new(f_aval);
    let mk_pow = |y: i64| {
        let p = JaxprParams::default();
        p.write().unwrap().insert("y".to_owned(), Arc::new(y) as CoreIrValue);
        p
    };
    let pow_jaxpr = Jaxpr::new_normal(
        &Ctx,
        vec![],
        vec![xp.clone()],
        vec![Atom::Var(p0.clone()), Atom::Var(pm2.clone())],
        vec![
            eqn_with_params(vec![Atom::Var(xp.clone())], vec![p0], "integer_pow", mk_pow(0)),
            eqn_with_params(vec![Atom::Var(xp)], vec![pm2], "integer_pow", mk_pow(-2)),
        ],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();
    let pow_mlir = lower_jaxpr_to_stablehlo("ipow", &pow_jaxpr).unwrap();
    assert!(pow_mlir.contains("stablehlo.constant dense<1.0> : tensor<4xf32>"), "{pow_mlir}");
    assert!(pow_mlir.contains("stablehlo.divide"), "{pow_mlir}");
}

/// One-operand cond/while region body: `neg x` for `"neg"`, otherwise `x op x`.
fn region_branch_jaxpr(op: &str, dims: &[i64]) -> Jaxpr {
    let aval = AbstractValueRef::new(shaped(dims, DType::Float32));
    let x = Var::new(aval.clone());
    let out = Var::new(aval);
    let args = if op == "neg" {
        vec![Atom::Var(x.clone())]
    } else {
        vec![Atom::Var(x.clone()), Atom::Var(x.clone())]
    };
    Jaxpr::new_normal(
        &Ctx,
        vec![],
        vec![x],
        vec![Atom::Var(out.clone())],
        vec![eqn(args, vec![out], op)],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap()
}

/// `cond` params carrying the branch jaxprs exactly as `lax::cond_on` stores them.
fn cond_eqn_params(branches: &[Jaxpr]) -> JaxprParams {
    use jax::_src::tree_util::RustTreeList;

    let params = JaxprParams::default();
    params.write().unwrap().insert(
        "branches".to_owned(),
        Arc::new(RustTreeList(
            branches
                .iter()
                .map(|branch| Arc::new(branch.clone()) as CoreIrValue)
                .collect(),
        )) as CoreIrValue,
    );
    params
}

fn region_return_lines(mlir: &str) -> Vec<&str> {
    mlir.lines()
        .filter(|line| line.contains("\"stablehlo.return\""))
        .collect()
}

#[test]
fn multi_branch_cond_lowers_to_stablehlo_case_with_one_region_per_branch() {
    let branches = [
        region_branch_jaxpr("neg", &[2]),
        region_branch_jaxpr("add", &[2]),
        region_branch_jaxpr("mul", &[2]),
    ];
    let index = Var::new(AbstractValueRef::new(shaped(&[], DType::Int32)));
    let x = Var::new(AbstractValueRef::new(shaped(&[2], DType::Float32)));
    let out = Var::new(AbstractValueRef::new(shaped(&[2], DType::Float32)));
    let jaxpr = Jaxpr::new_normal(
        &Ctx,
        vec![],
        vec![index.clone(), x.clone()],
        vec![Atom::Var(out.clone())],
        vec![eqn_with_params(
            vec![Atom::Var(index), Atom::Var(x)],
            vec![out],
            "cond",
            cond_eqn_params(&branches),
        )],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();
    let mlir = lower_jaxpr_to_stablehlo("case3", &jaxpr).unwrap();

    // `cond_p` takes the branch index as its first operand and the branch operands after it.
    assert!(mlir.contains("\"stablehlo.case\"(%arg0)"), "{mlir}");
    assert!(mlir.contains(": (tensor<i32>) -> tensor<2xf32>"), "{mlir}");
    assert!(!mlir.contains("stablehlo.if"), "{mlir}");

    // One `^bb0` region per branch, each returning the branch result type.
    assert_eq!(mlir.matches("^bb0:").count(), 3, "{mlir}");
    let returns = region_return_lines(&mlir);
    assert_eq!(returns.len(), 3, "{mlir}");
    for ret in returns {
        assert!(ret.trim_end().ends_with(": (tensor<2xf32>) -> ()"), "{mlir}");
    }

    // The three regions are genuinely distinct branch bodies.
    assert!(mlir.contains("stablehlo.negate"), "{mlir}");
    assert!(mlir.contains("stablehlo.add"), "{mlir}");
    assert!(mlir.contains("stablehlo.multiply"), "{mlir}");
}

#[test]
fn two_branch_cond_lowers_to_stablehlo_if_not_case() {
    let branches = [region_branch_jaxpr("neg", &[2]), region_branch_jaxpr("add", &[2])];
    let index = Var::new(AbstractValueRef::new(shaped(&[], DType::Int32)));
    let x = Var::new(AbstractValueRef::new(shaped(&[2], DType::Float32)));
    let out = Var::new(AbstractValueRef::new(shaped(&[2], DType::Float32)));
    let jaxpr = Jaxpr::new_normal(
        &Ctx,
        vec![],
        vec![index.clone(), x.clone()],
        vec![Atom::Var(out.clone())],
        vec![eqn_with_params(
            vec![Atom::Var(index), Atom::Var(x)],
            vec![out],
            "cond",
            cond_eqn_params(&branches),
        )],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();
    let mlir = lower_jaxpr_to_stablehlo("if2", &jaxpr).unwrap();

    assert!(mlir.contains("\"stablehlo.if\""), "{mlir}");
    assert!(!mlir.contains("stablehlo.case"), "{mlir}");
    // The branch index is compared against zero to build the i1 predicate.
    assert!(mlir.contains("stablehlo.constant dense<0> : tensor<i32>"), "{mlir}");
    assert!(mlir.contains("stablehlo.compare EQ, %arg0,"), "{mlir}");
    assert!(mlir.contains(": (tensor<i1>) -> tensor<2xf32>"), "{mlir}");

    assert_eq!(mlir.matches("^bb0:").count(), 2, "{mlir}");
    let returns = region_return_lines(&mlir);
    assert_eq!(returns.len(), 2, "{mlir}");
    for ret in returns {
        assert!(ret.trim_end().ends_with(": (tensor<2xf32>) -> ()"), "{mlir}");
    }
    assert!(mlir.contains("stablehlo.negate"), "{mlir}");
    assert!(mlir.contains("stablehlo.add"), "{mlir}");
}

#[test]
fn while_loop_lowers_to_stablehlo_while_with_cond_and_body_regions() {
    // cond: x < 5.0
    let x = Var::new(AbstractValueRef::new(shaped(&[], DType::Float32)));
    let pred = Var::new(AbstractValueRef::new(shaped(&[], DType::Bool)));
    let five = Literal::new(
        Arc::new(NdArrayValue::scalar(NdArrayScalar::F32(5.0)).unwrap()) as CoreIrValue,
        AbstractValueRef::new(shaped(&[], DType::Float32)),
    );
    let cond_jaxpr = Jaxpr::new_normal(
        &Ctx,
        vec![],
        vec![x.clone()],
        vec![Atom::Var(pred.clone())],
        vec![eqn(vec![Atom::Var(x), Atom::Literal(five)], vec![pred], "lt")],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();
    // body: x + x
    let body_jaxpr = region_branch_jaxpr("add", &[]);

    let x0 = Var::new(AbstractValueRef::new(shaped(&[], DType::Float32)));
    let out = Var::new(AbstractValueRef::new(shaped(&[], DType::Float32)));
    let params = JaxprParams::default();
    {
        let mut guard = params.write().unwrap();
        guard.insert("cond_jaxpr".to_owned(), Arc::new(cond_jaxpr) as CoreIrValue);
        guard.insert("body_jaxpr".to_owned(), Arc::new(body_jaxpr) as CoreIrValue);
        guard.insert("cond_nconsts".to_owned(), Arc::new(0_i64) as CoreIrValue);
        guard.insert("body_nconsts".to_owned(), Arc::new(0_i64) as CoreIrValue);
    }
    let jaxpr = Jaxpr::new_normal(
        &Ctx,
        vec![],
        vec![x0.clone()],
        vec![Atom::Var(out.clone())],
        vec![eqn_with_params(
            vec![Atom::Var(x0)],
            vec![out],
            "while",
            params,
        )],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();
    let mlir = lower_jaxpr_to_stablehlo("while_mlir", &jaxpr).unwrap();

    assert!(mlir.contains("\"stablehlo.while\"(%arg0)"), "{mlir}");
    // Carry arguments are threaded through the cond (`^bb0`) and body (`^bb1`) regions.
    assert!(mlir.contains("^bb0(%w0: tensor<f32>):"), "{mlir}");
    assert!(mlir.contains("^bb1(%w0: tensor<f32>):"), "{mlir}");
    assert!(mlir.contains("stablehlo.compare LT,"), "{mlir}");
    assert!(mlir.contains(": (tensor<f32>) -> (tensor<f32>)"), "{mlir}");

    let returns = region_return_lines(&mlir);
    assert_eq!(returns.len(), 2, "{mlir}");
    assert!(
        returns
            .iter()
            .any(|ret| ret.trim_end().ends_with(": (tensor<i1>) -> ()")),
        "{mlir}"
    );
    assert!(
        returns
            .iter()
            .any(|ret| ret.trim_end().ends_with(": (tensor<f32>) -> ()")),
        "{mlir}"
    );
}

#[test]
fn select_predicate_broadcasts_only_for_non_scalar_shape_mismatch() {
    let f_aval = AbstractValueRef::new(shaped(&[4], DType::Float32));
    let select_jaxpr = |pred_dims: &[i64]| {
        let pred = Var::new(AbstractValueRef::new(shaped(pred_dims, DType::Bool)));
        let on_false = Var::new(f_aval.clone());
        let on_true = Var::new(f_aval.clone());
        let out = Var::new(f_aval.clone());
        Jaxpr::new_normal(
            &Ctx,
            vec![],
            vec![pred.clone(), on_false.clone(), on_true.clone()],
            vec![Atom::Var(out.clone())],
            vec![eqn(
                vec![Atom::Var(pred), Atom::Var(on_false), Atom::Var(on_true)],
                vec![out],
                "select_n",
            )],
            Effects::new(),
            None,
            false,
            None,
        )
        .unwrap()
    };

    // A scalar predicate is used as-is; nothing needs broadcasting.
    let scalar = lower_jaxpr_to_stablehlo("sel_scalar_pred", &select_jaxpr(&[])).unwrap();
    assert!(
        scalar.contains("stablehlo.select %arg0, %arg2, %arg1 : tensor<i1>, tensor<4xf32>"),
        "{scalar}"
    );
    assert!(!scalar.contains("broadcast_in_dim"), "{scalar}");

    // A rank-1 predicate with a mismatched size is broadcast to the case shape.
    let vector = lower_jaxpr_to_stablehlo("sel_vector_pred", &select_jaxpr(&[1])).unwrap();
    assert!(
        vector.contains(
            "stablehlo.broadcast_in_dim %arg0, dims = [0] : (tensor<1xi1>) -> tensor<4xi1>"
        ),
        "{vector}"
    );
    assert!(vector.contains("stablehlo.select"), "{vector}");
    assert!(vector.contains(": tensor<4xi1>, tensor<4xf32>"), "{vector}");
    assert!(!vector.contains(": tensor<i1>, tensor<4xf32>"), "{vector}");
}

/// `jax/_src/lax/lax.py:_exp2_lower`: `exp2_p` lowers to `hlo.exp2` for the
/// pinned jaxlib (`xla_version >= 80`), so `lax.exp2` (and `jnp.logaddexp2`,
/// which composes it) must emit `stablehlo.exp2`.
#[test]
fn lowers_exp2_to_stablehlo_exp2() {
    let aval = AbstractValueRef::new(shaped(&[2], DType::Float32));
    let x = Var::new(aval.clone());
    let out = Var::new(aval);
    let exp2_eqn = eqn(vec![Atom::Var(x.clone())], vec![out.clone()], "exp2");
    let jaxpr = Jaxpr::new_normal(
        &Ctx,
        vec![],
        vec![x],
        vec![Atom::Var(out)],
        vec![exp2_eqn],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();
    let mlir = lower_jaxpr_to_stablehlo("exp2_fn", &jaxpr).unwrap();
    assert!(
        mlir.contains("stablehlo.exp2 %arg0 : tensor<2xf32>"),
        "{mlir}"
    );
    assert!(mlir.contains("return %v0 : tensor<2xf32>"), "{mlir}");
}
