//! Remat policy decisions from `jax/_src/ad_checkpoint.py`.

use std::any::Any;
use std::sync::{Arc, RwLock};

use indexmap::IndexMap;
use num_bigint::BigInt;

use jax::_src::ad_checkpoint::{
    PolicyCall, checkpoint_dots, checkpoint_dots_with_no_batch_dims, checkpoint_name,
    checkpoint_name3, checkpoint_name_fwd, dots_saveable, dots_with_no_batch_dims_saveable,
    everything_saveable, install_name_rules, name_p, nothing_saveable,
    offload_dot_with_no_batch_dims, remat_partial_eval_custom_params_updater,
    save_and_offload_only_these_names, save_any_names_but_these, save_from_both_policies,
    save_only_these_names, try_save_from_both_policies,
};
use jax::_src::core::{
    AbstractValueRef, CoreIrValue, JaxprParams, PrimitiveRef, ShapedArray, primitive,
};
use jax::_src::dtypes::DType;
use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
use jax::_src::interpreters::partial_eval::{RematCases, RematPolicyResult};
use jax::_src::tree_util::RustTreeTuple;

fn params(entries: Vec<(&str, CoreIrValue)>) -> JaxprParams {
    let map: IndexMap<String, CoreIrValue> = entries
        .into_iter()
        .map(|(key, value)| (key.to_owned(), value))
        .collect();
    Arc::new(RwLock::new(map))
}

fn ints(values: &[i64]) -> CoreIrValue {
    Arc::new(RustTreeTuple(
        values
            .iter()
            .map(|value| Arc::new(BigInt::from(*value)) as CoreIrValue)
            .collect(),
    )) as CoreIrValue
}

fn dimension_numbers(lhs_batch: &[i64], rhs_batch: &[i64]) -> CoreIrValue {
    Arc::new(RustTreeTuple(vec![
        Arc::new(RustTreeTuple(vec![ints(&[1]), ints(&[0])])) as CoreIrValue,
        Arc::new(RustTreeTuple(vec![ints(lhs_batch), ints(rhs_batch)])) as CoreIrValue,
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
fn checkpoint_policy_aliases_and_name3_match_source_surface() {
    let dot = PrimitiveRef::from(&primitive("dot_general"));
    let add = PrimitiveRef::from(&primitive("add"));
    let params = JaxprParams::default();
    let dot_call = PolicyCall {
        primitive: &dot,
        avals: &[],
        params: &params,
    };
    let add_call = PolicyCall {
        primitive: &add,
        avals: &[],
        params: &params,
    };
    assert_eq!(checkpoint_dots()(&dot_call), dots_saveable()(&dot_call));
    assert_eq!(
        checkpoint_dots_with_no_batch_dims()(&add_call),
        dots_with_no_batch_dims_saveable()(&add_call)
    );

    let value: CoreIrValue = Arc::new(NdArrayValue::from_vec_i32(vec![7]));
    let named = checkpoint_name3("alias", &value).unwrap();
    let forwarded = checkpoint_name_fwd(&value, "alias").unwrap();
    assert_eq!(
        (&*named as &dyn Any)
            .downcast_ref::<NdArrayValue>()
            .unwrap()
            .storage(),
        (&*forwarded as &dyn Any)
            .downcast_ref::<NdArrayValue>()
            .unwrap()
            .storage()
    );
    let namespace_policy = jax::_src::ad_checkpoint::checkpoint_policies::checkpoint_dots();
    assert_eq!(namespace_policy(&dot_call), RematPolicyResult::Bool(true));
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

#[test]
fn checkpoint_name_is_identity_and_names_follow_policies() {
    let array: CoreIrValue = Arc::new(
        NdArrayValue::from_vec_f32(vec![1.0, 2.0, 3.0])
            .reshape(&[3])
            .unwrap(),
    );
    let named = checkpoint_name(&array, "my_intermediate").unwrap();
    let host = named.downcast_ref::<NdArrayValue>().unwrap();
    assert_eq!(host.shape(), &[3]);
    match host.storage() {
        NdArrayStorage::F32(values) => assert_eq!(values, &vec![1.0, 2.0, 3.0]),
        other => panic!("expected f32 storage, got {other:?}"),
    }
    let forwarded = checkpoint_name_fwd(&array, "my_intermediate").unwrap();
    assert_eq!(
        (&*forwarded as &dyn std::any::Any)
            .downcast_ref::<NdArrayValue>()
            .unwrap()
            .shape(),
        &[3]
    );

    // The abstract rule preserves the operand aval.
    let aval = AbstractValueRef::new(ShapedArray::new(
        vec![BigInt::from(3)],
        DType::Float32,
        false,
    ));
    let out = name_p()
        .as_primitive()
        .unwrap()
        .abstract_eval(
            &[Arc::new(aval) as CoreIrValue],
            &params(vec![("name", Arc::new("x".to_owned()) as CoreIrValue)]),
        )
        .unwrap();
    let pair = out
        .downcast_ref::<jax::_src::core::JaxprTuple>()
        .expect("abstract eval returns an (aval, effects) pair");
    let items = pair.items().to_vec();
    let out_aval = items[0].downcast_ref::<AbstractValueRef>().unwrap();
    assert_eq!(out_aval.comparison().unwrap().shape, vec![BigInt::from(3)]);

    // Policies see the name parameter through the same call shape.
    let policy = save_only_these_names(&["my_intermediate"]);
    let decision = policy(&PolicyCall {
        primitive: name_p(),
        avals: &[],
        params: &params(vec![(
            "name",
            Arc::new("my_intermediate".to_owned()) as CoreIrValue,
        )]),
    });
    assert_eq!(decision, RematPolicyResult::Bool(true));

    // Rule installation is idempotent.
    install_name_rules();
    install_name_rules();
}

#[test]
fn remat_primitive_exposes_jaxpr_avals_and_runs_the_jaxpr() {
    use jax::_src::ad_checkpoint::remat_p;
    use jax::_src::core::{
        Atom, Effects, Jaxpr, JaxprConstructionRuntime, JaxprEqnContext, JaxprEqnContextProvider,
        JaxprTuple, ShapedArray, Var, new_jaxpr_eqn, primitive_ref,
    };
    use jax::_src::interpreters::mlir::lower_jaxpr_to_stablehlo;
    use jax::_src::source_info_util::new_source_info;

    struct Ctx;
    impl JaxprEqnContextProvider for Ctx {
        fn current_xla_metadata(
            &self,
        ) -> Result<Option<Vec<(String, CoreIrValue)>>, jax::_src::core::SourceError> {
            Ok(None)
        }
        fn jaxpr_eqn_ctx_values(&self) -> Result<Vec<CoreIrValue>, jax::_src::core::SourceError> {
            Ok(Vec::new())
        }
    }
    impl JaxprConstructionRuntime for Ctx {
        fn enable_checks(&self) -> bool {
            false
        }
    }

    let aval = AbstractValueRef::new(ShapedArray::new(vec![], DType::Float32, false));
    let x = Var::new(aval.clone());
    let y = Var::new(aval.clone());
    let jaxpr = Jaxpr::new_normal(
        &Ctx,
        vec![],
        vec![x.clone()],
        vec![Atom::Var(y.clone())],
        vec![new_jaxpr_eqn(
            vec![Atom::Var(x.clone()), Atom::Var(x)],
            vec![y],
            primitive_ref(&primitive("mul")),
            JaxprParams::default(),
            Effects::new(),
            Some(new_source_info()),
            JaxprEqnContext::new(&Ctx).unwrap(),
        )],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();

    let mut map = IndexMap::new();
    map.insert("jaxpr".to_owned(), Arc::new(jaxpr.clone()) as CoreIrValue);
    let remat_params = Arc::new(RwLock::new(map));

    // Abstract evaluation exposes the jaxpr output avals and positional effects.
    let out = remat_p()
        .as_primitive()
        .unwrap()
        .abstract_eval(&[Arc::new(aval.clone()) as CoreIrValue], &remat_params)
        .unwrap();
    let pair = out.downcast_ref::<JaxprTuple>().unwrap();
    let items = pair.items().to_vec();
    let avals = items[0].downcast_ref::<Vec<AbstractValueRef>>().unwrap();
    assert_eq!(avals.len(), 1);
    assert_eq!(avals[0].comparison().unwrap().shape, Vec::<BigInt>::new());
    let effects = items[1].downcast_ref::<Effects>().unwrap();
    assert!(effects.is_empty());

    // StableHLO lowering inlines the stored jaxpr (`jax/_src/ad_checkpoint.py:821-851`).
    let outer_x = Var::new(aval.clone());
    let outer_y = Var::new(aval.clone());
    let outer_jaxpr = Jaxpr::new_normal(
        &Ctx,
        vec![],
        vec![outer_x.clone()],
        vec![Atom::Var(outer_y.clone())],
        vec![new_jaxpr_eqn(
            vec![Atom::Var(outer_x)],
            vec![outer_y],
            remat_p().clone(),
            remat_params.read().unwrap().clone(),
            Effects::new(),
            Some(new_source_info()),
            JaxprEqnContext::new(&Ctx).unwrap(),
        )],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();
    let mlir = lower_jaxpr_to_stablehlo("remat_eval", &outer_jaxpr).unwrap();
    assert!(mlir.contains("stablehlo.multiply"), "{mlir}");

    // When a PJRT backend is configured, execute through StableHLO/PJRT.
    let plugin_configured = ["PJRT_CPU_PLUGIN_PATH", "JAX_PJRT_PLUGIN_PATH"]
        .into_iter()
        .filter_map(std::env::var_os)
        .any(|path| !path.is_empty() && std::path::Path::new(&path).exists());
    if plugin_configured {
        let backend = jax::_src::api::default_cpu_backend().unwrap();
        let compiled =
            jax::_src::api::jit_compile_jaxpr(&backend.client, "remat_eval", &outer_jaxpr, &[])
                .unwrap();
        let input = jax::_src::api::device_put_default(
            &jax::numpy::array(3.0_f32).to_host().unwrap(),
        )
        .unwrap();
        let outs = compiled.call(&[&input], None).unwrap();
        assert_eq!(outs.len(), 1);
        assert_eq!(outs[0].as_f32_vec().unwrap(), vec![9.0]);
    } else {
        assert!(jax::_src::api::default_cpu_backend().is_err());
    }
}

#[test]
fn remat_params_updater_partitions_prevent_cse_and_marks_staged() {
    let flags: CoreIrValue = Arc::new(RustTreeTuple(vec![
        Arc::new(true) as CoreIrValue,
        Arc::new(false) as CoreIrValue,
        Arc::new(true) as CoreIrValue,
    ]));
    let known = params(vec![
        ("jaxpr", Arc::new(0_u8) as CoreIrValue),
        ("prevent_cse", flags.clone()),
    ]);
    let staged = params(vec![
        ("jaxpr", Arc::new(1_u8) as CoreIrValue),
        ("prevent_cse", flags),
    ]);
    let (known, staged) = remat_partial_eval_custom_params_updater(
        &[false, true, false],
        &[true, true, false],
        &[false, false, false],
        &[true, true, true],
        0,
        known,
        staged,
    )
    .unwrap();
    let known_flags = known.read().unwrap().get("prevent_cse").unwrap().clone();
    let known_flags = known_flags.downcast_ref::<RustTreeTuple>().unwrap();
    assert_eq!(known_flags.0.len(), 2);
    assert_eq!(known_flags.0[0].downcast_ref::<bool>(), Some(&true));
    assert_eq!(known_flags.0[1].downcast_ref::<bool>(), Some(&true));
    let staged_flags = staged.read().unwrap().get("prevent_cse").unwrap().clone();
    let staged_flags = staged_flags.downcast_ref::<RustTreeTuple>().unwrap();
    assert_eq!(staged_flags.0.len(), 2);
    assert_eq!(staged_flags.0[0].downcast_ref::<bool>(), Some(&true));
    assert_eq!(staged_flags.0[1].downcast_ref::<bool>(), Some(&false));
    let differentiated = staged
        .read()
        .unwrap()
        .get("differentiated")
        .cloned()
        .unwrap();
    assert_eq!(differentiated.downcast_ref::<bool>(), Some(&true));

    // A boolean prevent_cse passes through unchanged and still marks staged.
    let known = params(vec![("prevent_cse", Arc::new(true) as CoreIrValue)]);
    let staged = params(vec![("prevent_cse", Arc::new(true) as CoreIrValue)]);
    let (known, staged) =
        remat_partial_eval_custom_params_updater(&[true], &[true], &[], &[], 0, known, staged)
            .unwrap();
    assert_eq!(
        known
            .read()
            .unwrap()
            .get("prevent_cse")
            .unwrap()
            .downcast_ref::<bool>(),
        Some(&true)
    );
    assert_eq!(
        staged
            .read()
            .unwrap()
            .get("differentiated")
            .unwrap()
            .downcast_ref::<bool>(),
        Some(&true)
    );
}
