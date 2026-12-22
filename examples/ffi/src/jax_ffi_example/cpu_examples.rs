//! Frontend contract for `cpu_examples.py`; the preserved C++ handlers stay native.

use std::collections::BTreeMap;

use jax::_src::core::CoreIrError;
use jax::_src::dtypes::DType;

use super::{make_call, register_targets, value_error, ArraySpec, Attribute, FfiExampleCall};

pub const REGISTRATIONS: &[&str] = &["array_attr", "dictionary_attr", "counter", "aliasing"];

pub fn register() {
    register_targets(REGISTRATIONS, "cpu");
}

pub fn array_attr(num: i64) -> Result<FfiExampleCall, CoreIrError> {
    let values = if num > 0 {
        (0..num).map(i32::try_from).collect::<Result<Vec<_>, _>>().map_err(|_| {
            value_error("array_attr requires a range representable as int32")
        })?
    } else {
        Vec::new()
    };
    let mut attributes = BTreeMap::new();
    attributes.insert("array".to_owned(), Attribute::I32Array(values));
    make_call(
        "array_attr",
        "cpu",
        0,
        1,
        None,
        Vec::new(),
        attributes,
        vec![ArraySpec::new([], DType::Int32)],
    )
}

pub fn dictionary_attr(attributes: &BTreeMap<String, Attribute>) -> Result<FfiExampleCall, CoreIrError> {
    match attributes.get("secret") {
        Some(Attribute::I32(_)) => {}
        Some(_) => return Err(value_error("Wrong attribute type")),
        None => return Err(value_error("Unexpected attribute: missing required 'secret'")),
    }
    if attributes.values().any(|value| !matches!(value, Attribute::I32(_) | Attribute::String(_))) {
        return Err(value_error("Wrong attribute type"));
    }
    make_call(
        "dictionary_attr",
        "cpu",
        0,
        2,
        None,
        Vec::new(),
        attributes.clone(),
        vec![ArraySpec::new([], DType::Int32); 2],
    )
}

pub fn counter(index: i64) -> Result<FfiExampleCall, CoreIrError> {
    let mut attributes = BTreeMap::new();
    attributes.insert("index".to_owned(), Attribute::I64(index));
    make_call(
        "counter",
        "cpu",
        0,
        1,
        None,
        Vec::new(),
        attributes,
        vec![ArraySpec::new([], DType::Int32)],
    )
}

pub fn aliasing(x: &ArraySpec) -> Result<FfiExampleCall, CoreIrError> {
    make_call(
        "aliasing",
        "cpu",
        1,
        1,
        None,
        vec![(0, 0)],
        BTreeMap::new(),
        vec![x.clone()],
    )
}
