//! Tests for the host-array execution provider of translated lax primitives.

use std::sync::Arc;

use indexmap::IndexMap;
use num_bigint::BigInt;
use num_complex::Complex32;

use jax::_src::core::{
    AbstractValueRef, Atom, CoreIrValue, Effects, Jaxpr, JaxprConstructionRuntime, JaxprEqnContext,
    JaxprEqnContextProvider, JaxprParams, PrimitiveRef, ShapedArray, SourceError, Var, eval_jaxpr,
    new_jaxpr_eqn, primitive,
};
use jax::_src::dtypes::DType;
use jax::_src::ndarray_host::NdArrayValue;
use jax::_src::lax::eval::{NdArrayEvalProvider, value_as_ndarray_host};
use jax::_src::lax::eval_jaxpr::eval_jaxpr_p;
use jax::_src::source_info_util::new_source_info;
use jax::_src::tree_util::RustTreeTuple;

struct EmptyCtxProvider;

impl JaxprEqnContextProvider for EmptyCtxProvider {
    fn current_xla_metadata(&self) -> Result<Option<Vec<(String, CoreIrValue)>>, SourceError> {
        Ok(None)
    }
    fn jaxpr_eqn_ctx_values(&self) -> Result<Vec<CoreIrValue>, SourceError> {
        Ok(Vec::new())
    }
}

impl JaxprConstructionRuntime for EmptyCtxProvider {
    fn enable_checks(&self) -> bool {
        false
    }
}

fn ctx() -> JaxprEqnContext {
    JaxprEqnContext::new(&EmptyCtxProvider).unwrap()
}

fn aval(shape: &[i64], dtype: DType) -> AbstractValueRef {
    AbstractValueRef::new(ShapedArray::new(
        shape.iter().map(|dim| BigInt::from(*dim)).collect(),
        dtype,
        false,
    ))
}

fn primitive_ref(name: &str) -> PrimitiveRef {
    PrimitiveRef::from(&primitive(name))
}

fn params(entries: Vec<(&str, CoreIrValue)>) -> JaxprParams {
    let map: IndexMap<String, CoreIrValue> = entries
        .into_iter()
        .map(|(key, value)| (key.to_owned(), value))
        .collect();
    Arc::new(std::sync::RwLock::new(map))
}

fn tuple_value(values: &[i64]) -> CoreIrValue {
    Arc::new(RustTreeTuple(
        values
            .iter()
            .map(|value| Arc::new(BigInt::from(*value)) as CoreIrValue)
            .collect(),
    )) as CoreIrValue
}

#[test]
fn eval_jaxpr_call_primitive_registers_contract_and_abstract_eval() {
    let input = Var::new(aval(&[], DType::Float32));
    let call_jaxpr = Jaxpr::new_normal(
        &EmptyCtxProvider,
        Vec::new(),
        vec![input.clone()],
        vec![Atom::Var(input)],
        Vec::new(),
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();
    let primitive = eval_jaxpr_p();
    assert!(primitive.multiple_results());

    let result = primitive
        .abstract_eval(
            &[Arc::new(aval(&[], DType::Float32)) as CoreIrValue],
            &params(vec![("call_jaxpr", Arc::new(call_jaxpr) as CoreIrValue)]),
        )
        .unwrap();
    let pair = result.downcast_ref::<jax::_src::core::JaxprTuple>().unwrap();
    let items = pair.items();
    assert_eq!(items.len(), 2);
    let outputs = items[0].downcast_ref::<jax::_src::core::JaxprTuple>().unwrap();
    assert_eq!(outputs.items().len(), 1);
    assert!(outputs.items()[0].downcast_ref::<AbstractValueRef>().is_some());
    assert!(items[1].downcast_ref::<Effects>().unwrap().is_empty());
}

fn run_binary(name: &str, lhs: f32, rhs: f32) -> f32 {
    let x = Var::new(aval(&[], DType::Float32));
    let y = Var::new(aval(&[], DType::Float32));
    let out = Var::new(aval(&[], DType::Float32));
    let jaxpr = Jaxpr::new_normal(
        &EmptyCtxProvider,
        Vec::new(),
        vec![x.clone(), y.clone()],
        vec![Atom::Var(out.clone())],
        vec![new_jaxpr_eqn(
            vec![Atom::Var(x), Atom::Var(y)],
            vec![out],
            primitive_ref(name),
            IndexMap::new(),
            Effects::new(),
            Some(new_source_info()),
            ctx(),
        )],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();
    let args = [
        Arc::new(NdArrayValue::from_vec_f32(vec![lhs])) as CoreIrValue,
        Arc::new(NdArrayValue::from_vec_f32(vec![rhs])) as CoreIrValue,
    ];
    let mut provider = NdArrayEvalProvider;
    let results = eval_jaxpr(&jaxpr, &[], &args, false, &mut provider).unwrap();
    let array = value_as_ndarray_host(&results[0]).unwrap();
    array
        .scalar_value()
        .map(|value| match value {
            jax::_src::ndarray_host::NdArrayScalar::F32(value) => value,
            other => panic!("unexpected scalar {other:?}"),
        })
        .unwrap()
}

fn run_unary(name: &str, value: f32) -> f32 {
    let x = Var::new(aval(&[1], DType::Float32));
    let out = Var::new(aval(&[1], DType::Float32));
    let jaxpr = Jaxpr::new_normal(
        &EmptyCtxProvider,
        Vec::new(),
        vec![x.clone()],
        vec![Atom::Var(out.clone())],
        vec![new_jaxpr_eqn(
            vec![Atom::Var(x)],
            vec![out],
            primitive_ref(name),
            IndexMap::new(),
            Effects::new(),
            Some(new_source_info()),
            ctx(),
        )],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();
    let args = [Arc::new(NdArrayValue::from_vec_f32(vec![value])) as CoreIrValue];
    let mut provider = NdArrayEvalProvider;
    let results = eval_jaxpr(&jaxpr, &[], &args, false, &mut provider).unwrap();
    match value_as_ndarray_host(&results[0])
        .unwrap()
        .scalar_value()
        .unwrap()
    {
        jax::_src::ndarray_host::NdArrayScalar::F32(value) => value,
        other => panic!("unexpected scalar {other:?}"),
    }
}

fn run_binary_typed(name: &str, dtype: DType, args: [CoreIrValue; 2]) -> NdArrayValue {
    let x = Var::new(aval(&[1], dtype));
    let y = Var::new(aval(&[1], dtype));
    let out = Var::new(aval(&[1], dtype));
    let jaxpr = Jaxpr::new_normal(
        &EmptyCtxProvider,
        Vec::new(),
        vec![x.clone(), y.clone()],
        vec![Atom::Var(out.clone())],
        vec![new_jaxpr_eqn(
            vec![Atom::Var(x), Atom::Var(y)],
            vec![out],
            primitive_ref(name),
            IndexMap::new(),
            Effects::new(),
            Some(new_source_info()),
            ctx(),
        )],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();
    let mut provider = NdArrayEvalProvider;
    let results = eval_jaxpr(&jaxpr, &[], &args, false, &mut provider).unwrap();
    value_as_ndarray_host(&results[0]).unwrap()
}

fn run_unary_typed(name: &str, dtype: DType, arg: CoreIrValue) -> NdArrayValue {
    let x = Var::new(aval(&[1], dtype));
    let out = Var::new(aval(&[1], dtype));
    let jaxpr = Jaxpr::new_normal(
        &EmptyCtxProvider,
        Vec::new(),
        vec![x.clone()],
        vec![Atom::Var(out.clone())],
        vec![new_jaxpr_eqn(
            vec![Atom::Var(x)],
            vec![out],
            primitive_ref(name),
            IndexMap::new(),
            Effects::new(),
            Some(new_source_info()),
            ctx(),
        )],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();
    let mut provider = NdArrayEvalProvider;
    let results = eval_jaxpr(&jaxpr, &[], &[arg], false, &mut provider).unwrap();
    value_as_ndarray_host(&results[0]).unwrap()
}

#[test]
fn arithmetic_and_unary_primitives_execute() {
    assert_eq!(run_binary("add", 3.0, 4.0), 7.0);
    assert_eq!(run_binary("subtract", 3.0, 4.0), -1.0);
    assert_eq!(run_binary("mul", 3.0, 4.0), 12.0);
    assert_eq!(run_binary("div", 7.0, 2.0), 3.5);
    assert_eq!(run_binary("max", 3.0, 4.0), 4.0);
    assert_eq!(run_binary("min", 3.0, 4.0), 3.0);
}

#[test]
fn bitwise_integer_and_boolean_primitives_execute() {
    let six = || Arc::new(NdArrayValue::from_vec_i32(vec![6])) as CoreIrValue;
    let three = || Arc::new(NdArrayValue::from_vec_i32(vec![3])) as CoreIrValue;
    match run_binary_typed("and", DType::Int32, [six(), three()]).storage() {
        jax::_src::ndarray_host::NdArrayStorage::I32(values) => assert_eq!(values, &vec![2]),
        other => panic!("unexpected storage {:?}", other.dtype()),
    }
    match run_binary_typed("or", DType::Int32, [six(), three()]).storage() {
        jax::_src::ndarray_host::NdArrayStorage::I32(values) => assert_eq!(values, &vec![7]),
        other => panic!("unexpected storage {:?}", other.dtype()),
    }
    match run_unary_typed("not", DType::Int32, six()).storage() {
        jax::_src::ndarray_host::NdArrayStorage::I32(values) => assert_eq!(values, &vec![-7]),
        other => panic!("unexpected storage {:?}", other.dtype()),
    }

    let yes = || Arc::new(NdArrayValue::from_vec_bool(vec![true])) as CoreIrValue;
    let no = || Arc::new(NdArrayValue::from_vec_bool(vec![false])) as CoreIrValue;
    match run_binary_typed("and", DType::Bool, [yes(), no()]).storage() {
        jax::_src::ndarray_host::NdArrayStorage::Bool(values) => assert_eq!(values, &vec![false]),
        other => panic!("unexpected storage {:?}", other.dtype()),
    }
    match run_binary_typed("or", DType::Bool, [yes(), no()]).storage() {
        jax::_src::ndarray_host::NdArrayStorage::Bool(values) => assert_eq!(values, &vec![true]),
        other => panic!("unexpected storage {:?}", other.dtype()),
    }
    match run_unary_typed("not", DType::Bool, yes()).storage() {
        jax::_src::ndarray_host::NdArrayStorage::Bool(values) => assert_eq!(values, &vec![false]),
        other => panic!("unexpected storage {:?}", other.dtype()),
    }
}

#[test]
fn integer_division_truncates_toward_zero() {
    let run = |lhs, rhs| {
        jax::_src::lax_reference::div(
            &NdArrayValue::from_vec_i32(vec![lhs]),
            &NdArrayValue::from_vec_i32(vec![rhs]),
        )
        .unwrap()
    };
    for (lhs, rhs, expected) in [(-7, 2, -3), (7, -2, -3)] {
        match run(lhs, rhs).storage() {
            jax::_src::ndarray_host::NdArrayStorage::I32(values) => assert_eq!(values, &vec![expected]),
            other => panic!("unexpected storage {:?}", other.dtype()),
        }
    }
}

#[test]
fn pad_preserves_integer_precision_and_complex_values() {
    let integer = jax::_src::lax_reference::pad(
        &NdArrayValue::from_vec_i64(vec![1]),
        jax::_src::ndarray_host::NdArrayScalar::I64(i64::MAX),
        &[(1, 1, 0)],
    )
    .unwrap();
    match integer.storage() {
        jax::_src::ndarray_host::NdArrayStorage::I64(values) => {
            assert_eq!(values, &vec![i64::MAX, 1, i64::MAX])
        }
        other => panic!("unexpected storage {:?}", other.dtype()),
    }

    let complex = jax::_src::lax_reference::pad(
        &NdArrayValue::from_vec_c64(vec![Complex32::new(3.0, 4.0)]),
        jax::_src::ndarray_host::NdArrayScalar::C64(Complex32::new(1.0, 2.0)),
        &[(1, 1, 0)],
    )
    .unwrap();
    match complex.storage() {
        jax::_src::ndarray_host::NdArrayStorage::C64(values) => {
            assert_eq!(
                values,
                &vec![
                    Complex32::new(1.0, 2.0),
                    Complex32::new(3.0, 4.0),
                    Complex32::new(1.0, 2.0)
                ]
            )
        }
        other => panic!("unexpected storage {:?}", other.dtype()),
    }
}

#[test]
fn reference_math_primitives_execute_through_provider() {
    assert_eq!(run_binary("pow", 2.0, 3.0), 8.0);
    assert_eq!(run_unary("exp2", 1.0), 2.0);
    assert!((run_unary("expm1", 1.0) - (std::f32::consts::E - 1.0)).abs() < 1e-6);
    assert!((run_unary("log1p", 1.0) - 2.0_f32.ln()).abs() < 1e-6);
    assert_eq!(run_unary("log2", 2.0), 1.0);
    assert!((run_unary("cbrt", 8.0) - 2.0).abs() < 1e-6);
}

#[test]
fn conversions_and_shape_primitives_execute() {
    let x = Var::new(aval(&[2], DType::Float32));
    let converted = Var::new(aval(&[2], DType::Int32));
    let reshaped = Var::new(aval(&[1, 2], DType::Int32));
    let jaxpr = Jaxpr::new_normal(
        &EmptyCtxProvider,
        Vec::new(),
        vec![x.clone()],
        vec![Atom::Var(reshaped.clone())],
        vec![
            new_jaxpr_eqn(
                vec![Atom::Var(x)],
                vec![converted.clone()],
                primitive_ref("convert_element_type"),
                params(vec![
                    ("new_dtype", Arc::new(DType::Int32) as CoreIrValue),
                    ("weak_type", Arc::new(false) as CoreIrValue),
                ]),
                Effects::new(),
                Some(new_source_info()),
                ctx(),
            ),
            new_jaxpr_eqn(
                vec![Atom::Var(converted)],
                vec![reshaped],
                primitive_ref("reshape"),
                params(vec![
                    ("new_sizes", tuple_value(&[1, 2])),
                    (
                        "dimensions",
                        Arc::new(jax::_src::tree_util::RustTreeNone) as CoreIrValue,
                    ),
                ]),
                Effects::new(),
                Some(new_source_info()),
                ctx(),
            ),
        ],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();
    let args = [Arc::new(NdArrayValue::from_vec_f32(vec![1.9, 2.1])) as CoreIrValue];
    let mut provider = NdArrayEvalProvider;
    let results = eval_jaxpr(&jaxpr, &[], &args, false, &mut provider).unwrap();
    let array = value_as_ndarray_host(&results[0]).unwrap();
    assert_eq!(array.shape(), &[1, 2]);
    assert_eq!(array.dtype(), DType::Int32);
}

#[test]
fn split_and_iota_execute() {
    let x = Var::new(aval(&[4], DType::Float32));
    let a = Var::new(aval(&[1], DType::Float32));
    let b = Var::new(aval(&[3], DType::Float32));
    let jaxpr = Jaxpr::new_normal(
        &EmptyCtxProvider,
        Vec::new(),
        vec![x.clone()],
        vec![Atom::Var(a.clone()), Atom::Var(b.clone())],
        vec![new_jaxpr_eqn(
            vec![Atom::Var(x)],
            vec![a, b],
            jax::_src::lax::lax::split_p().clone(),
            params(vec![
                ("sizes", tuple_value(&[1, 3])),
                ("axis", Arc::new(BigInt::from(0)) as CoreIrValue),
            ]),
            Effects::new(),
            Some(new_source_info()),
            ctx(),
        )],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();
    let args = [Arc::new(NdArrayValue::from_vec_f32(vec![1.0, 2.0, 3.0, 4.0])) as CoreIrValue];
    let mut provider = NdArrayEvalProvider;
    let results = eval_jaxpr(&jaxpr, &[], &args, false, &mut provider).unwrap();
    assert_eq!(results.len(), 2);
    assert_eq!(value_as_ndarray_host(&results[0]).unwrap().shape(), &[1]);
    assert_eq!(value_as_ndarray_host(&results[1]).unwrap().shape(), &[3]);

    let out = Var::new(aval(&[3], DType::Int32));
    let jaxpr = Jaxpr::new_normal(
        &EmptyCtxProvider,
        Vec::new(),
        Vec::new(),
        vec![Atom::Var(out.clone())],
        vec![new_jaxpr_eqn(
            Vec::new(),
            vec![out],
            primitive_ref("iota"),
            params(vec![
                ("shape", tuple_value(&[3])),
                ("dtype", Arc::new(DType::Int32) as CoreIrValue),
                ("dimension", Arc::new(BigInt::from(0)) as CoreIrValue),
            ]),
            Effects::new(),
            Some(new_source_info()),
            ctx(),
        )],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();
    let mut provider = NdArrayEvalProvider;
    let results = eval_jaxpr(&jaxpr, &[], &[], false, &mut provider).unwrap();
    let array = value_as_ndarray_host(&results[0]).unwrap();
    match array.storage() {
        jax::_src::ndarray_host::NdArrayStorage::I32(values) => assert_eq!(values, &vec![0, 1, 2]),
        other => panic!("unexpected storage {:?}", other.dtype()),
    }
}

#[test]
fn unsupported_primitives_report_provider_errors() {
    let x = Var::new(aval(&[2], DType::Float32));
    let out = Var::new(aval(&[2], DType::Float32));
    let jaxpr = Jaxpr::new_normal(
        &EmptyCtxProvider,
        Vec::new(),
        vec![x.clone()],
        vec![Atom::Var(out)],
        vec![new_jaxpr_eqn(
            vec![Atom::Var(x)],
            vec![Var::new(aval(&[2], DType::Float32))],
            primitive_ref("reduce"),
            IndexMap::new(),
            Effects::new(),
            Some(new_source_info()),
            ctx(),
        )],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();
    let args = [Arc::new(NdArrayValue::from_vec_f32(vec![1.0, 2.0])) as CoreIrValue];
    let mut provider = NdArrayEvalProvider;
    let error = eval_jaxpr(&jaxpr, &[], &args, false, &mut provider).unwrap_err();
    assert!(error.to_string().contains("no host execution path"));
}

#[test]
fn group_c_regressions_select_n_rem_reduce_bitwise_and_shifts() {
    use jax::_src::ndarray_host::NdArrayStorage;

    // select_n(true, 10.0, 20.0) == 20.0 (not inverted).
    let pred = Var::new(aval(&[], DType::Bool));
    let c0 = Var::new(aval(&[], DType::Float32));
    let c1 = Var::new(aval(&[], DType::Float32));
    let out = Var::new(aval(&[], DType::Float32));
    let jaxpr = Jaxpr::new_normal(
        &EmptyCtxProvider,
        Vec::new(),
        vec![pred.clone(), c0.clone(), c1.clone()],
        vec![Atom::Var(out.clone())],
        vec![new_jaxpr_eqn(
            vec![Atom::Var(pred), Atom::Var(c0), Atom::Var(c1)],
            vec![out],
            primitive_ref("select_n"),
            IndexMap::new(),
            Effects::new(),
            Some(new_source_info()),
            ctx(),
        )],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();
    let mut provider = NdArrayEvalProvider;
    let res = eval_jaxpr(
        &jaxpr,
        &[],
        &[
            Arc::new(NdArrayValue::from_storage(vec![], NdArrayStorage::Bool(vec![true])).unwrap()),
            Arc::new(NdArrayValue::from_storage(vec![], NdArrayStorage::F32(vec![10.0])).unwrap()),
            Arc::new(NdArrayValue::from_storage(vec![], NdArrayStorage::F32(vec![20.0])).unwrap()),
        ],
        false,
        &mut provider,
    )
    .unwrap();
    assert_eq!(
        value_as_ndarray_host(&res[0]).unwrap().storage(),
        &NdArrayStorage::F32(vec![20.0])
    );

    // select_n(99, 10.0, 20.0, 30.0) clamps to last case 30.0; -5 clamps to 10.0.
    let wi = Var::new(aval(&[], DType::Int32));
    let c0 = Var::new(aval(&[], DType::Float32));
    let c1 = Var::new(aval(&[], DType::Float32));
    let c2 = Var::new(aval(&[], DType::Float32));
    let out = Var::new(aval(&[], DType::Float32));
    let jaxpr_i = Jaxpr::new_normal(
        &EmptyCtxProvider,
        Vec::new(),
        vec![wi.clone(), c0.clone(), c1.clone(), c2.clone()],
        vec![Atom::Var(out.clone())],
        vec![new_jaxpr_eqn(
            vec![Atom::Var(wi), Atom::Var(c0), Atom::Var(c1), Atom::Var(c2)],
            vec![out],
            primitive_ref("select_n"),
            IndexMap::new(),
            Effects::new(),
            Some(new_source_info()),
            ctx(),
        )],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();
    for (idx, expected) in [(-5_i32, 10.0_f32), (1, 20.0), (99, 30.0)] {
        let res = eval_jaxpr(
            &jaxpr_i,
            &[],
            &[
                Arc::new(NdArrayValue::from_storage(vec![], NdArrayStorage::I32(vec![idx])).unwrap()),
                Arc::new(NdArrayValue::from_storage(vec![], NdArrayStorage::F32(vec![10.0])).unwrap()),
                Arc::new(NdArrayValue::from_storage(vec![], NdArrayStorage::F32(vec![20.0])).unwrap()),
                Arc::new(NdArrayValue::from_storage(vec![], NdArrayStorage::F32(vec![30.0])).unwrap()),
            ],
            false,
            &mut provider,
        )
        .unwrap();
        assert_eq!(
            value_as_ndarray_host(&res[0]).unwrap().storage(),
            &NdArrayStorage::F32(vec![expected]),
            "idx={idx}"
        );
    }

    // lax.rem(-7, 3) == -1 (truncated C/XLA remainder).
    let rem = run_binary_typed(
        "rem",
        DType::Int32,
        [
            Arc::new(NdArrayValue::from_vec_i32(vec![-7])),
            Arc::new(NdArrayValue::from_vec_i32(vec![3])),
        ],
    );
    assert_eq!(rem.storage(), &NdArrayStorage::I32(vec![-1]));

    // reduce_and(i32[3, 7]) == 3; reduce_xor(i32[3, 5]) == 6.
    let run_red = |op: &str, vals: Vec<i32>| -> Vec<i32> {
        let x = Var::new(aval(&[vals.len() as i64], DType::Int32));
        let out = Var::new(aval(&[], DType::Int32));
        let jaxpr = Jaxpr::new_normal(
            &EmptyCtxProvider,
            Vec::new(),
            vec![x.clone()],
            vec![Atom::Var(out.clone())],
            vec![new_jaxpr_eqn(
                vec![Atom::Var(x)],
                vec![out],
                primitive_ref(op),
                params(vec![("axes", tuple_value(&[0]))]),
                Effects::new(),
                Some(new_source_info()),
                ctx(),
            )],
            Effects::new(),
            None,
            false,
            None,
        )
        .unwrap();
        let mut provider = NdArrayEvalProvider;
        let res = eval_jaxpr(
            &jaxpr,
            &[],
            &[Arc::new(NdArrayValue::from_vec_i32(vals))],
            false,
            &mut provider,
        )
        .unwrap();
        match value_as_ndarray_host(&res[0]).unwrap().storage() {
            NdArrayStorage::I32(v) => v.clone(),
            other => panic!("unexpected {other:?}"),
        }
    };
    assert_eq!(run_red("reduce_and", vec![3, 7]), vec![3]);
    assert_eq!(run_red("reduce_xor", vec![3, 5]), vec![6]);

    // shift_left(1, 32) == 0; shift_right_logical(-1, 28) == 15.
    let shl = run_binary_typed(
        "shift_left",
        DType::Int32,
        [
            Arc::new(NdArrayValue::from_vec_i32(vec![1])),
            Arc::new(NdArrayValue::from_vec_i32(vec![32])),
        ],
    );
    assert_eq!(shl.storage(), &NdArrayStorage::I32(vec![0]));
    let srl = run_binary_typed(
        "shift_right_logical",
        DType::Int32,
        [
            Arc::new(NdArrayValue::from_vec_i32(vec![-1])),
            Arc::new(NdArrayValue::from_vec_i32(vec![28])),
        ],
    );
    assert_eq!(srl.storage(), &NdArrayStorage::I32(vec![15]));
}
