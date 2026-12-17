//! Remat policy decisions from `jax/_src/ad_checkpoint.py`.

use std::sync::{Arc, RwLock};

use indexmap::IndexMap;
use num_bigint::BigInt;

use jax::_src::ad_checkpoint::{
    PolicyCall, dots_saveable, dots_with_no_batch_dims_saveable, everything_saveable,
    nothing_saveable, offload_dot_with_no_batch_dims, save_and_offload_only_these_names,
    save_any_names_but_these, save_from_both_policies, save_only_these_names,
    try_save_from_both_policies,
};
use jax::_src::core::{CoreIrValue, JaxprParams, PrimitiveRef, primitive};
use jax::_src::interpreters::partial_eval::{RematCases, RematPolicyResult};
use jax::_src::tree_util::PyTreeTuple;

fn params(entries: Vec<(&str, CoreIrValue)>) -> JaxprParams {
    let map: IndexMap<String, CoreIrValue> = entries
        .into_iter()
        .map(|(key, value)| (key.to_owned(), value))
        .collect();
    Arc::new(RwLock::new(map))
}

fn ints(values: &[i64]) -> CoreIrValue {
    Arc::new(PyTreeTuple(
        values
            .iter()
            .map(|value| Arc::new(BigInt::from(*value)) as CoreIrValue)
            .collect(),
    )) as CoreIrValue
}

fn dimension_numbers(lhs_batch: &[i64], rhs_batch: &[i64]) -> CoreIrValue {
    Arc::new(PyTreeTuple(vec![
        Arc::new(PyTreeTuple(vec![ints(&[1]), ints(&[0])])) as CoreIrValue,
        Arc::new(PyTreeTuple(vec![ints(lhs_batch), ints(rhs_batch)])) as CoreIrValue,
    ])) as CoreIrValue
}

fn name_param(name: &str) -> JaxprParams {
    params(vec![("name", Arc::new(name.to_owned()) as CoreIrValue)])
}

#[test]
fn constant_policies_and_dot_policies() {
    let prim = PrimitiveRef::from(&primitive("dot_general"));
    let add = PrimitiveRef::from(&primitive("add"));
    let no_params = JaxprParams::default();
    let call = PolicyCall {
        primitive: &prim,
        avals: &[],
        params: &no_params,
    };
    assert_eq!(everything_saveable()(&call), RematPolicyResult::Bool(true));
    assert_eq!(nothing_saveable()(&call), RematPolicyResult::Bool(false));
    assert_eq!(dots_saveable()(&call), RematPolicyResult::Bool(true));
    let add_call = PolicyCall {
        primitive: &add,
        avals: &[],
        params: &no_params,
    };
    assert_eq!(dots_saveable()(&add_call), RematPolicyResult::Bool(false));
}

#[test]
fn batch_dimension_policies_inspect_dimension_numbers() {
    let prim = PrimitiveRef::from(&primitive("dot_general"));
    let unbatched = params(vec![("dimension_numbers", dimension_numbers(&[], &[]))]);
    let batched = params(vec![("dimension_numbers", dimension_numbers(&[0], &[0]))]);
    let call = |params| PolicyCall {
        primitive: &prim,
        avals: &[],
        params,
    };
    assert_eq!(
        dots_with_no_batch_dims_saveable()(&call(&unbatched)),
        RematPolicyResult::Bool(true)
    );
    assert_eq!(
        dots_with_no_batch_dims_saveable()(&call(&batched)),
        RematPolicyResult::Bool(false)
    );
    assert_eq!(
        (offload_dot_with_no_batch_dims("cpu", "tpu"))(&call(&unbatched)),
        RematPolicyResult::Cases(RematCases::Offloadable {
            src: "cpu".to_owned(),
            dst: "tpu".to_owned(),
        })
    );
    assert_eq!(
        (offload_dot_with_no_batch_dims("cpu", "tpu"))(&call(&batched)),
        RematPolicyResult::Cases(RematCases::Recompute)
    );
}

#[test]
fn named_policies_select_by_name_param() {
    let name_prim = PrimitiveRef::from(&primitive("name"));
    let kept = name_param("keep");
    let dropped = name_param("drop");

    let call = |params| PolicyCall {
        primitive: &name_prim,
        avals: &[],
        params,
    };
    let only_keep = save_only_these_names(&["keep"]);
    assert_eq!(only_keep(&call(&kept)), RematPolicyResult::Bool(true));
    assert_eq!(only_keep(&call(&dropped)), RematPolicyResult::Bool(false));

    let any_but_drop = save_any_names_but_these(&["drop"]);
    assert_eq!(any_but_drop(&call(&kept)), RematPolicyResult::Bool(true));
    assert_eq!(
        any_but_drop(&call(&dropped)),
        RematPolicyResult::Bool(false)
    );

    // Unsaved primitives never match a named policy.
    let add = PrimitiveRef::from(&primitive("add"));
    let no_params = JaxprParams::default();
    assert_eq!(
        only_keep(&PolicyCall {
            primitive: &add,
            avals: &[],
            params: &no_params,
        }),
        RematPolicyResult::Bool(false)
    );
}

#[test]
fn save_and_offload_policy_and_combination_errors() {
    let err = match save_and_offload_only_these_names(&["x"], &["x"], "cpu", "tpu") {
        Ok(_) => panic!("intersecting name lists must be rejected"),
        Err(err) => err,
    };
    assert!(err.to_string().contains("should be exclusive"), "{err}");

    let policy = save_and_offload_only_these_names(&["save"], &["offload"], "cpu", "tpu").unwrap();
    let name_prim = PrimitiveRef::from(&primitive("name"));
    let save_params = name_param("save");
    let offload_params = name_param("offload");
    let other_params = name_param("other");
    assert_eq!(
        policy(&PolicyCall {
            primitive: &name_prim,
            avals: &[],
            params: &save_params
        }),
        RematPolicyResult::Cases(RematCases::Saveable)
    );
    assert_eq!(
        policy(&PolicyCall {
            primitive: &name_prim,
            avals: &[],
            params: &offload_params
        }),
        RematPolicyResult::Cases(RematCases::Offloadable {
            src: "cpu".to_owned(),
            dst: "tpu".to_owned(),
        })
    );
    assert_eq!(
        policy(&PolicyCall {
            primitive: &name_prim,
            avals: &[],
            params: &other_params
        }),
        RematPolicyResult::Cases(RematCases::Recompute)
    );

    let combined = save_from_both_policies(nothing_saveable(), save_only_these_names(&["keep"]));
    assert_eq!(
        combined(&PolicyCall {
            primitive: &name_prim,
            avals: &[],
            params: &name_param("keep"),
        }),
        RematPolicyResult::Bool(true)
    );

    let non_boolean = save_and_offload_only_these_names(&["save"], &[], "cpu", "tpu").unwrap();
    let save_params = name_param("save");
    let err = try_save_from_both_policies(
        &non_boolean,
        &everything_saveable(),
        &PolicyCall {
            primitive: &name_prim,
            avals: &[],
            params: &save_params,
        },
    )
    .unwrap_err();
    assert!(
        err.to_string()
            .contains("The return value of the policies should be a boolean"),
        "{err}"
    );
}
