//! Tests for the host-array execution provider of translated lax primitives.

use std::sync::Arc;

use indexmap::IndexMap;
use num_bigint::BigInt;

use jax::_src::core::{
    AbstractValueRef, Atom, CoreIrValue, Effects, Jaxpr, JaxprConstructionRuntime, JaxprEqnContext,
    JaxprEqnContextProvider, JaxprParams, PrimitiveRef, ShapedArray, SourceError, Var, eval_jaxpr,
    new_jaxpr_eqn, primitive,
};
use jax::_src::dtypes::DType;
use jax::_src::host_array::HostArray;
use jax::_src::lax::eval::{HostArrayEvalProvider, value_as_host_array};
use jax::_src::source_info_util::new_source_info;
use jax::_src::tree_util::PyTreeTuple;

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
    Arc::new(PyTreeTuple(
        values
            .iter()
            .map(|value| Arc::new(BigInt::from(*value)) as CoreIrValue)
            .collect(),
    )) as CoreIrValue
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
        Arc::new(HostArray::from_vec_f32(vec![lhs])) as CoreIrValue,
        Arc::new(HostArray::from_vec_f32(vec![rhs])) as CoreIrValue,
    ];
    let mut provider = HostArrayEvalProvider;
    let results = eval_jaxpr(&jaxpr, &[], &args, false, &mut provider).unwrap();
    let array = value_as_host_array(&results[0]).unwrap();
    array
        .scalar_value()
        .map(|value| match value {
            jax::_src::host_array::HostScalar::F32(value) => value,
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
    let args = [Arc::new(HostArray::from_vec_f32(vec![value])) as CoreIrValue];
    let mut provider = HostArrayEvalProvider;
    let results = eval_jaxpr(&jaxpr, &[], &args, false, &mut provider).unwrap();
    match value_as_host_array(&results[0])
        .unwrap()
        .scalar_value()
        .unwrap()
    {
        jax::_src::host_array::HostScalar::F32(value) => value,
        other => panic!("unexpected scalar {other:?}"),
    }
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
                        Arc::new(jax::_src::tree_util::PyTreeNone) as CoreIrValue,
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
    let args = [Arc::new(HostArray::from_vec_f32(vec![1.9, 2.1])) as CoreIrValue];
    let mut provider = HostArrayEvalProvider;
    let results = eval_jaxpr(&jaxpr, &[], &args, false, &mut provider).unwrap();
    let array = value_as_host_array(&results[0]).unwrap();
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
    let args = [Arc::new(HostArray::from_vec_f32(vec![1.0, 2.0, 3.0, 4.0])) as CoreIrValue];
    let mut provider = HostArrayEvalProvider;
    let results = eval_jaxpr(&jaxpr, &[], &args, false, &mut provider).unwrap();
    assert_eq!(results.len(), 2);
    assert_eq!(value_as_host_array(&results[0]).unwrap().shape(), &[1]);
    assert_eq!(value_as_host_array(&results[1]).unwrap().shape(), &[3]);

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
    let mut provider = HostArrayEvalProvider;
    let results = eval_jaxpr(&jaxpr, &[], &[], false, &mut provider).unwrap();
    let array = value_as_host_array(&results[0]).unwrap();
    match array.storage() {
        jax::_src::host_array::HostStorage::I32(values) => assert_eq!(values, &vec![0, 1, 2]),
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
            primitive_ref("gather"),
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
    let args = [Arc::new(HostArray::from_vec_f32(vec![1.0, 2.0])) as CoreIrValue];
    let mut provider = HostArrayEvalProvider;
    let error = eval_jaxpr(&jaxpr, &[], &args, false, &mut provider).unwrap_err();
    assert!(error.to_string().contains("no host execution path"));
}
