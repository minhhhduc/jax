//! Golden-backed contracts for `jax._src.lax.{other,scaled_dot,utils}`.

#[path = "common/numeric.rs"]
mod numeric;

use std::collections::BTreeSet;

use jax::_src::core::{AbstractValueRef, CoreIrError, ShapedArray, abstract_token};
use jax::_src::dtypes::DType;
use jax::_src::lax::{scaled_dot, utils};
use jax::_src::partition_spec::{PartitionInput, PartitionSpec};
use num_bigint::BigInt;
use numeric::{case, check_error, dims, names, operand, run_group};
use serde_json::{Value, from_value};

fn dtype(name: &str) -> DType {
    DType::parse(name).unwrap_or_else(|| panic!("unknown dtype {name}"))
}

fn aval(spec: &Value) -> AbstractValueRef {
    if spec.as_str() == Some("token") {
        return abstract_token();
    }
    let shape = from_value::<Vec<u64>>(spec["shape"].clone())
        .unwrap()
        .into_iter()
        .map(BigInt::from)
        .collect();
    AbstractValueRef::new(ShapedArray::new(
        shape,
        dtype(spec["dtype"].as_str().unwrap()),
        spec["weak_type"].as_bool().unwrap(),
    ))
}

#[test]
fn lax_utility_contract_batch_preserves_stable_math_and_validation() {
    run_group("lax_util_logaddexp_", |x, s| {
        jax::lax::logaddexp(x, &operand(s, "y"))
    });

    for name in names("lax_util_scaled_dot_") {
        let s = case(name);
        let lhs_scale: Option<Vec<usize>> = from_value(s["lhs_scale_shape"].clone()).unwrap();
        let rhs_scale: Option<Vec<usize>> = from_value(s["rhs_scale_shape"].clone()).unwrap();
        let dnums = from_value(s["dimension_numbers"].clone()).unwrap();
        let result = scaled_dot::scaled_dot_validate_inputs(
            &dims(s, "lhs_shape"),
            &dims(s, "rhs_shape"),
            lhs_scale.as_deref(),
            rhs_scale.as_deref(),
            &dnums,
        );
        if s.get("error").is_some() {
            check_error(s, result.unwrap_err());
        } else {
            result.unwrap();
        }
    }
}

#[test]
fn lax_utils_dtype_shape_and_partition_contracts_match_source() {
    for name in names("lax_util_int_dtype_dim_") {
        let s = case(name);
        let dim = BigInt::from(s["dim"].as_u64().unwrap());
        let signed = s["signed"].as_bool().unwrap();
        assert_eq!(
            utils::int_dtype_for_dim(&dim, signed),
            dtype(s["expected"].as_str().unwrap()),
            "{name}"
        );
    }

    for name in names("lax_util_int_dtype_shape_") {
        let s = case(name);
        let shape: Vec<BigInt> = from_value::<Vec<u64>>(s["shape"].clone())
            .unwrap()
            .into_iter()
            .map(BigInt::from)
            .collect();
        let signed = s["signed"].as_bool().unwrap();
        assert_eq!(
            utils::int_dtype_for_shape(&shape, signed),
            dtype(s["expected"].as_str().unwrap()),
            "{name}"
        );
    }

    for name in names("lax_util_index_dtype_") {
        let s = case(name);
        let indices = dtype(s["indices_dtype"].as_str().unwrap());
        let axis_size = BigInt::from(s["axis_size"].as_u64().unwrap());
        let wrap = s["wrap_negative_indices"].as_bool().unwrap();
        assert_eq!(
            utils::index_dtype_for_axis_size(indices, &axis_size, wrap),
            dtype(s["expected"].as_str().unwrap()),
            "{name}"
        );
    }

    for name in names("lax_util_input_dtype_") {
        let s = case(name);
        let input = aval(&s["aval"]);
        let out_dtype = s["out_dtype"].as_str().map(dtype);
        assert_eq!(
            utils::input_dtype(&input, out_dtype).unwrap(),
            dtype(s["expected"].as_str().unwrap()),
            "{name}"
        );
    }

    for name in names("lax_util_argnum_weak_") {
        let s = case(name);
        let avals: Vec<AbstractValueRef> = s["avals"]
            .as_array()
            .unwrap()
            .iter()
            .map(aval)
            .collect();
        let refs: Vec<&AbstractValueRef> = avals.iter().collect();
        assert_eq!(
            utils::argnum_weak_type(&dims(s, "argnums"), &refs).unwrap(),
            s["expected"].as_bool().unwrap(),
            "{name}"
        );
    }

    for name in names("lax_util_ensure_shaped_") {
        let s = case(name);
        let avals: Vec<AbstractValueRef> = s["avals"]
            .as_array()
            .unwrap()
            .iter()
            .map(aval)
            .collect();
        let refs: Vec<&AbstractValueRef> = avals.iter().collect();
        let result = utils::ensure_shaped(&refs);
        if s.get("error").is_some() {
            check_error(s, CoreIrError::Source(result.unwrap_err()));
        } else {
            let shaped = result.unwrap();
            assert_eq!(shaped.len(), refs.len(), "{name}");
            for (actual, expected) in shaped.iter().zip(refs.iter()) {
                assert!(actual.ptr_eq(expected), "{name}");
            }
        }
    }

    for name in names("lax_util_axis_pos_") {
        let s = case(name);
        let partitions = s["partitions"]
            .as_array()
            .unwrap()
            .iter()
            .map(|entry| match entry {
                Value::Null => PartitionInput::None,
                Value::String(axis) => PartitionInput::Axis(axis.clone()),
                Value::Array(_) => PartitionInput::Axes(from_value(entry.clone()).unwrap()),
                other => panic!("unexpected partition entry {other}"),
            })
            .collect();
        let spec = PartitionSpec::new(partitions, BTreeSet::new(), BTreeSet::new(), None).unwrap();
        let expected: Option<(usize, Vec<String>)> = from_value(s["expected"].clone()).unwrap();
        assert_eq!(
            utils::axis_pos(&spec, s["axis"].as_str().unwrap()),
            expected,
            "{name}"
        );
    }
}
