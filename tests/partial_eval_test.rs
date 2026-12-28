use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};

use indexmap::IndexMap;
use jax::_src::core::{
    AbstractValue, AbstractValueRef, Atom, CoreIrError, CoreIrValue, Jaxpr,
    JaxprConstructionRuntime, JaxprEqnContext, JaxprEqnContextProvider, JaxprError, JaxprParams,
    JaxprTuple, Literal, PrimitiveCallback, SourceError, SourceErrorClass, TraceTag, Var,
    new_jaxpr_eqn, primitive, primitive_ref,
};
use jax::_src::effects::{
    Effect, EffectValue, Effects, JaxprInputEffectClass, partial_eval_kept_effects,
};
use jax::_src::interpreters::partial_eval::{
    BoolOrMask, DceProvider, DefaultDceProvider, DynamicJaxprTrace, DynamicJaxprValue,
    DynamicPrimitiveEvalOutput, Instantiate, JaxprTrace, JaxprTracer, JaxprTracerRecipe,
    JaxprValue, PartialEvalRuntime, PartialEvalValueProvider, PartialVal, PrimitiveEvalOutput,
    call_partial_eval_custom_rule, close_jaxpr, convert_constvars_jaxpr, dce_jaxpr,
    dce_jaxpr_closed_call_rule, dce_jaxpr_consts, dedup_jaxpr_outputs, default_process_primitive,
    dynamic_default_process_primitive, dynamic_new_arg, dynamic_to_jaxpr_tracer, has_effects,
    identity_params_updater, instantiate_const, make_jaxpr_effects, move_binders_to_back,
    move_binders_to_front, move_envvars, new_eqn_recipe, partial_eval_jaxpr_custom,
    partition_pvals, prune_jaxpr_outputs, separate_consts, to_jaxpr_tracer, trace_to_jaxpr_dynamic,
    trace_to_jaxpr_nocache, trace_to_jaxpr_nounits, trace_to_subjaxpr_nounits_fwd,
    tracers_to_jaxpr,
};
use jax::_src::linear_util::{DebugInfo, ResultPaths};
use jax::_src::source_info_util::{NameStack, SourceInfo, new_name_stack_with_name};
use jax::_src::util::{ToposortNode, toposort};
use num_bigint::BigInt;

#[derive(Clone)]
struct ScalarAval {
    label: &'static str,
    high: bool,
}

impl ScalarAval {
    fn new(label: &'static str) -> Self {
        Self { label, high: false }
    }

    fn high(label: &'static str) -> Self {
        Self { label, high: true }
    }
}

impl AbstractValue for ScalarAval {
    fn is_high(&self) -> bool {
        self.high
    }

    fn source_repr(&self) -> Result<String, SourceError> {
        Ok(self.label.to_owned())
    }
}

#[derive(Debug, Clone)]
struct NdArrayScalar {
    value: i64,
    literalable: bool,
}

#[derive(Debug, Clone)]
struct InvalidHost;

struct TestValueProvider;

impl PartialEvalValueProvider for TestValueProvider {
    fn typeof_val(&self, val: &CoreIrValue) -> Result<AbstractValueRef, CoreIrError> {
        if val.downcast_ref::<NdArrayScalar>().is_some() {
            Ok(AbstractValueRef::new(ScalarAval::new("i64[]")))
        } else {
            Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                "unsupported host value",
            )))
        }
    }

    fn valid_jaxtype(&self, val: &CoreIrValue) -> bool {
        val.downcast_ref::<NdArrayScalar>()
            .is_some_and(|scalar| scalar.value != i64::MIN)
            || val.downcast_ref::<InvalidHost>().is_none()
    }

    fn is_literalable(&self, val: &CoreIrValue) -> bool {
        val.downcast_ref::<NdArrayScalar>()
            .is_some_and(|scalar| scalar.literalable)
    }
}

struct EmptyCtxProvider;

impl JaxprEqnContextProvider for EmptyCtxProvider {
    fn current_xla_metadata(&self) -> Result<Option<Vec<(String, CoreIrValue)>>, SourceError> {
        Ok(None)
    }

    fn jaxpr_eqn_ctx_values(&self) -> Result<Vec<CoreIrValue>, SourceError> {
        Ok(Vec::new())
    }
}

struct TestRuntime {
    checks: bool,
    name_stack: NameStack,
    check_calls: Arc<AtomicUsize>,
}

impl TestRuntime {
    fn new(checks: bool) -> Self {
        Self {
            checks,
            name_stack: NameStack::new(),
            check_calls: Arc::new(AtomicUsize::new(0)),
        }
    }
}

impl JaxprConstructionRuntime for TestRuntime {
    fn enable_checks(&self) -> bool {
        self.checks
    }
}

impl PartialEvalRuntime for TestRuntime {
    fn current_jaxpr_eqn_context(&self) -> Result<JaxprEqnContext, SourceError> {
        JaxprEqnContext::new(&EmptyCtxProvider)
    }

    fn current_source_info(&self) -> SourceInfo {
        SourceInfo::new(None, self.name_stack.clone())
    }

    fn check_jaxpr(&self, _jaxpr: &jax::_src::core::Jaxpr) -> Result<(), SourceError> {
        self.check_calls.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
}

fn empty_params() -> JaxprParams {
    Arc::new(RwLock::new(IndexMap::new()))
}

fn test_debug_info(arg_names: Option<Vec<String>>, result_paths: ResultPaths) -> DebugInfo {
    DebugInfo::new("test", "f test.py:1", arg_names, result_paths)
}

#[derive(Clone)]
struct DagNode {
    id: &'static str,
    parents: Vec<DagNode>,
}

impl ToposortNode for DagNode {
    type Id = &'static str;

    fn toposort_id(&self) -> Self::Id {
        self.id
    }

    fn toposort_parents(&self) -> Vec<Self> {
        self.parents.clone()
    }
}

#[test]
fn toposort_matches_jaxlib_diamond_order_and_macro_forward() {
    let empty: Vec<DagNode> = Vec::new();
    assert!(toposort(empty).is_empty());

    let root = DagNode {
        id: "root",
        parents: vec![],
    };
    let left = DagNode {
        id: "left",
        parents: vec![root.clone()],
    };
    let right = DagNode {
        id: "right",
        parents: vec![root],
    };
    let sink = DagNode {
        id: "sink",
        parents: vec![left, right],
    };

    let ordered: Vec<&str> = toposort([sink.clone(), sink.clone()])
        .into_iter()
        .map(|node| node.id)
        .collect();
    assert_eq!(ordered, vec!["root", "left", "right", "sink"]);

    let macro_ordered: Vec<&str> = jax::macros::_src::util::toposort!([sink])
        .into_iter()
        .map(|node| node.id)
        .collect();
    assert_eq!(macro_ordered, ordered);
}

#[test]
fn partial_val_enforces_invariants_and_partitions() {
    let runtime_checked = TestRuntime::new(true);
    let runtime_unchecked = TestRuntime::new(false);
    let provider = TestValueProvider;
    let scalar: CoreIrValue = Arc::new(NdArrayScalar {
        value: 7,
        literalable: true,
    });
    let invalid: CoreIrValue = Arc::new(InvalidHost);

    assert!(PartialVal::new(None, None, None, None).is_err());
    assert!(
        PartialVal::new(
            Some(AbstractValueRef::new(ScalarAval::new("i64[]"))),
            Some(Arc::clone(&scalar)),
            None,
            None,
        )
        .is_err()
    );
    assert!(
        PartialVal::new(
            None,
            Some(Arc::clone(&invalid)),
            Some(&runtime_checked),
            Some(&provider),
        )
        .is_err()
    );
    assert!(
        PartialVal::new(
            None,
            Some(invalid),
            Some(&runtime_unchecked),
            Some(&provider),
        )
        .is_ok()
    );

    let known = PartialVal::known(Arc::clone(&scalar));
    let unknown = PartialVal::unknown(ScalarAval::new("f32[]"));
    assert!(known.is_known());
    assert!(!unknown.is_known());
    assert_eq!(
        known
            .get_aval(&provider)
            .unwrap()
            .str_short(false, false)
            .unwrap(),
        "i64[]"
    );
    assert_eq!(
        unknown
            .get_aval(&provider)
            .unwrap()
            .str_short(false, false)
            .unwrap(),
        "f32[]"
    );

    let (knowns, avals, consts) = partition_pvals(&[known, unknown]);
    assert_eq!(knowns, vec![true, false]);
    assert_eq!(avals.len(), 1);
    assert_eq!(consts.len(), 1);
    assert!(Arc::ptr_eq(&consts[0], &scalar));

    let (m_knowns, m_avals, m_consts) = jax::macros::_src::interpreters::partial_eval::partition_pvals!(
        &[PartialVal::known(scalar)]
    );
    assert_eq!(m_knowns, vec![true]);
    assert!(m_avals.is_empty());
    assert_eq!(m_consts.len(), 1);
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct KeptTestEffect;

impl Effect for KeptTestEffect {
    fn value_eq(&self, other: &dyn Effect) -> bool {
        (other as &dyn std::any::Any)
            .downcast_ref::<Self>()
            .is_some()
    }

    fn value_hash(&self) -> Option<u64> {
        Some(101)
    }
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct TestVarInputEffect {
    var: Var,
}

impl Effect for TestVarInputEffect {
    fn value_eq(&self, other: &dyn Effect) -> bool {
        (other as &dyn std::any::Any)
            .downcast_ref::<Self>()
            .is_some_and(|other| self.var == other.var)
    }

    fn value_hash(&self) -> Option<u64> {
        Some(self.var.allocation_id() as u64)
    }

    fn jaxpr_input_effect_var(&self) -> Option<&dyn JaxprInputEffectClass<Input = Var>> {
        Some(self)
    }
}

impl JaxprInputEffectClass for TestVarInputEffect {
    type Input = Var;

    fn source_class_id(&self) -> std::any::TypeId {
        std::any::TypeId::of::<Self>()
    }

    fn input(&self) -> &Self::Input {
        &self.var
    }

    fn replace_input(&self, input: Self::Input) -> Self {
        Self { var: input }
    }
}

#[test]
fn jaxpr_trace_staging_truncation_and_primitive_dispatch() {
    let outer_tag = TraceTag::new();
    let parent_stack = new_name_stack_with_name("outer");
    let full_stack = parent_stack.clone() + new_name_stack_with_name("inner");

    let outer_trace = JaxprTrace::new(None, parent_stack.clone(), outer_tag.clone());
    assert!(!outer_trace.requires_low());
    let inner_trace = JaxprTrace::new(None, parent_stack.clone(), outer_tag);
    let foreign_trace = JaxprTrace::new(None, NameStack::new(), TraceTag::new());

    let provider = TestValueProvider;
    let mut runtime = TestRuntime::new(false);
    runtime.name_stack = full_stack;

    let truncated = inner_trace
        .owner()
        .current_truncated_name_stack(&runtime.name_stack);
    assert_eq!(truncated.to_string(), "inner");

    let outer_tracer = JaxprTracer::new_unknown(
        outer_trace.clone(),
        ScalarAval::new("f32[]"),
        Some(JaxprTracerRecipe::LambdaBinding),
    );
    let same_trace = to_jaxpr_tracer(
        &outer_trace,
        JaxprValue::Tracer(outer_tracer.clone()),
        &provider,
    )
    .unwrap();
    assert!(same_trace.same_identity(&outer_tracer));

    let free_var_tracer = to_jaxpr_tracer(
        &inner_trace,
        JaxprValue::Tracer(outer_tracer.clone()),
        &provider,
    )
    .unwrap();
    assert!(matches!(
        free_var_tracer.recipe(),
        Some(JaxprTracerRecipe::FreeVar(ref fv)) if fv.val.same_identity(&outer_tracer)
    ));

    let foreign_const = to_jaxpr_tracer(
        &foreign_trace,
        JaxprValue::Tracer(outer_tracer.clone()),
        &provider,
    )
    .unwrap();
    assert!(foreign_const.is_known());

    // instantiate_const: literalable vs constvar
    let lit_const: CoreIrValue = Arc::new(NdArrayScalar {
        value: 3,
        literalable: true,
    });
    let arr_const: CoreIrValue = Arc::new(NdArrayScalar {
        value: 4,
        literalable: false,
    });
    let lit_tracer =
        to_jaxpr_tracer(&inner_trace, JaxprValue::Known(lit_const), &provider).unwrap();
    let arr_tracer =
        to_jaxpr_tracer(&inner_trace, JaxprValue::Known(arr_const), &provider).unwrap();
    let inst_lit = instantiate_const(&inner_trace, &lit_tracer, &provider).unwrap();
    let inst_arr = instantiate_const(&inner_trace, &arr_tracer, &provider).unwrap();
    assert!(matches!(
        inst_lit.recipe(),
        Some(JaxprTracerRecipe::Literal(_))
    ));
    assert!(matches!(
        inst_arr.recipe(),
        Some(JaxprTracerRecipe::ConstVar(_))
    ));

    // All-known primitive fast path skips abstract_eval and uses bind_known.
    let add = primitive("add");
    let bind_called = Arc::new(AtomicBool::new(false));
    let bind_flag = Arc::clone(&bind_called);
    let a: CoreIrValue = Arc::new(NdArrayScalar {
        value: 1,
        literalable: true,
    });
    let b: CoreIrValue = Arc::new(NdArrayScalar {
        value: 2,
        literalable: true,
    });
    let known_out = default_process_primitive(
        &inner_trace,
        &add,
        vec![JaxprValue::Known(a), JaxprValue::Known(b)],
        empty_params(),
        &provider,
        &runtime,
        |_, consts, _, _| {
            bind_flag.store(true, Ordering::SeqCst);
            assert_eq!(consts.len(), 2);
            Ok(PrimitiveEvalOutput::Single(JaxprValue::Known(Arc::new(
                NdArrayScalar {
                    value: 3,
                    literalable: true,
                },
            ))))
        },
    )
    .unwrap();
    assert!(bind_called.load(Ordering::SeqCst));
    assert!(matches!(
        known_out,
        PrimitiveEvalOutput::Single(JaxprValue::Known(_))
    ));

    // Unknown single-result effect-free primitive stages a JaxprEqnRecipe.
    let sin = primitive("sin");
    let sin_cb: PrimitiveCallback = Arc::new(|args, _| Ok(Arc::clone(&args[0])));
    sin.def_abstract_eval(sin_cb);
    let x = JaxprTracer::new_unknown(
        inner_trace.clone(),
        ScalarAval::new("f32[]"),
        Some(JaxprTracerRecipe::LambdaBinding),
    );
    let sin_out = default_process_primitive(
        &inner_trace,
        &sin,
        vec![JaxprValue::Tracer(x.clone())],
        empty_params(),
        &provider,
        &runtime,
        |_, _, _, _| unreachable!("unknown input should stage"),
    )
    .unwrap();
    let PrimitiveEvalOutput::Single(JaxprValue::Tracer(y)) = sin_out else {
        panic!("expected staged tracer");
    };
    let Some(JaxprTracerRecipe::JaxprEqnRecipe(recipe)) = y.recipe() else {
        panic!("expected JaxprEqnRecipe");
    };
    assert_eq!(recipe.source_info.name_stack().to_string(), "inner");

    // Multi-result generic-effectful + kept effect records an EffectHandle.
    partial_eval_kept_effects.add_type::<KeptTestEffect>();
    let split = primitive("split_kept");
    split.set_multiple_results(true);
    let split_cb: PrimitiveCallback = Arc::new(|args, _| {
        let mut effs = Effects::new();
        effs.insert(KeptTestEffect);
        let avals: Vec<AbstractValueRef> = vec![
            args[0].downcast_ref::<AbstractValueRef>().unwrap().clone(),
            args[0].downcast_ref::<AbstractValueRef>().unwrap().clone(),
        ];
        Ok(Arc::new(JaxprTuple::new(vec![
            Arc::new(avals) as CoreIrValue,
            Arc::new(effs) as CoreIrValue,
        ])))
    });
    split.def_effectful_abstract_eval(split_cb);
    let multi = default_process_primitive(
        &inner_trace,
        &split,
        vec![JaxprValue::Tracer(x)],
        empty_params(),
        &provider,
        &runtime,
        |_, _, _, _| unreachable!(),
    )
    .unwrap();
    let PrimitiveEvalOutput::Multiple(outs) = multi else {
        panic!("expected multiple outputs");
    };
    assert_eq!(outs.len(), 2);
    assert_eq!(inner_trace.owner().effect_handles().len(), 1);
}

#[test]
fn tracers_to_jaxpr_handles_dropvar_const_dedup_freevar_effects_and_escapes() {
    let trace = JaxprTrace::new(None, NameStack::new(), TraceTag::new());
    let provider = TestValueProvider;
    let runtime = TestRuntime::new(true);

    let x = JaxprTracer::new_unknown(
        trace.clone(),
        ScalarAval::new("f32[]"),
        Some(JaxprTracerRecipe::LambdaBinding),
    );
    let shared_const: CoreIrValue = Arc::new(NdArrayScalar {
        value: 9,
        literalable: false,
    });
    let c1 = JaxprTracer::new_unknown(
        trace.clone(),
        ScalarAval::new("i64[]"),
        Some(JaxprTracerRecipe::ConstVar(
            jax::_src::interpreters::partial_eval::ConstVar {
                val: Arc::clone(&shared_const),
            },
        )),
    );
    let c2 = JaxprTracer::new_unknown(
        trace.clone(),
        ScalarAval::new("i64[]"),
        Some(JaxprTracerRecipe::ConstVar(
            jax::_src::interpreters::partial_eval::ConstVar {
                val: Arc::clone(&shared_const),
            },
        )),
    );
    let outer = JaxprTracer::new_unknown(
        JaxprTrace::new(None, NameStack::new(), TraceTag::new()),
        ScalarAval::new("f32[]"),
        Some(JaxprTracerRecipe::LambdaBinding),
    );
    let fv = JaxprTracer::new_unknown(
        trace.clone(),
        ScalarAval::new("f32[]"),
        Some(JaxprTracerRecipe::FreeVar(
            jax::_src::interpreters::partial_eval::FreeVar { val: outer.clone() },
        )),
    );

    // Multi-output equation where first output is dropped (weak ref expires).
    let live_out = JaxprTracer::new_unknown(trace.clone(), ScalarAval::new("f32[]"), None);
    let dead_out = JaxprTracer::new_unknown(trace.clone(), ScalarAval::new("f32[]"), None);
    let high_prim = primitive("high_pair");
    let recipe = new_eqn_recipe(
        &trace,
        vec![x.clone(), c1.clone(), c2.clone(), fv.clone()],
        &[dead_out.clone(), live_out.clone()],
        primitive_ref(&high_prim),
        empty_params(),
        Effects::new(),
        runtime.current_source_info(),
        None,
        &runtime,
    )
    .unwrap();
    live_out.set_recipe(Some(JaxprTracerRecipe::JaxprEqnRecipe(Arc::clone(&recipe))));
    drop(dead_out);

    let (jaxpr, const_vals, env_vals) = tracers_to_jaxpr(
        std::slice::from_ref(&x),
        &[live_out],
        &[],
        test_debug_info(None, ResultPaths::Unknown),
        &runtime,
    )
    .unwrap();
    assert_eq!(runtime.check_calls.load(Ordering::SeqCst), 1);
    // Deduped consts: 1 constvar, 1 envvar + 1 input = 2 invars.
    assert_eq!(const_vals.len(), 1);
    assert!(Arc::ptr_eq(&const_vals[0], &shared_const));
    assert_eq!(env_vals.len(), 1);
    assert!(env_vals[0].same_identity(&outer));
    assert_eq!(jaxpr.constvars().read().unwrap().len(), 0);
    assert_eq!(jaxpr.all_invars().read().unwrap().len(), 3);
    assert_eq!(jaxpr.invars().read().unwrap().len(), 3);
    let eqns = jaxpr.eqns();
    let eqns_guard = eqns.read().unwrap();
    assert_eq!(eqns_guard.len(), 1);
    let eqn_outvars = eqns_guard[0].outvars();
    let eqn_outvars_guard = eqn_outvars.read().unwrap();
    assert!(eqn_outvars_guard[0].is_drop_var());
    assert!(!eqn_outvars_guard[1].is_drop_var());

    // Escaped LambdaBinding raises UnexpectedTracerError.
    let escaped = JaxprTracer::new_unknown(
        trace.clone(),
        ScalarAval::new("f32[]"),
        Some(JaxprTracerRecipe::LambdaBinding),
    );
    let err = tracers_to_jaxpr(
        &[],
        &[escaped],
        &[],
        test_debug_info(None, ResultPaths::Unknown),
        &runtime,
    )
    .unwrap_err();
    assert_eq!(
        err.source_class(),
        Some(SourceErrorClass::UnexpectedTracerError)
    );

    // is_high propagation from aval.
    let high_in = JaxprTracer::new_unknown(
        trace,
        ScalarAval::high("hi[]"),
        Some(JaxprTracerRecipe::LambdaBinding),
    );
    let (hi_jaxpr, _, _) = tracers_to_jaxpr(
        std::slice::from_ref(&high_in),
        std::slice::from_ref(&high_in),
        &[],
        test_debug_info(None, ResultPaths::Unknown),
        &runtime,
    )
    .unwrap();
    assert!(hi_jaxpr.is_high());

    // make_jaxpr_effects suppresses ref_allocating local mutable arrays and errors on unbound input effects.
    let alloc_prim = primitive("new_ref");
    alloc_prim.set_ref_allocating(true);
    let ref_var = Var::new(ScalarAval::new("Ref{f32[]}"));
    let ctx = runtime.current_jaxpr_eqn_context().unwrap();
    let mut alloc_effs = Effects::new();
    alloc_effs.insert(TestVarInputEffect {
        var: ref_var.clone(),
    });
    let alloc_eqn = new_jaxpr_eqn(
        vec![],
        vec![ref_var.clone()],
        primitive_ref(&alloc_prim),
        empty_params(),
        Effects::new(),
        None,
        ctx.clone(),
    );
    let read_eqn = new_jaxpr_eqn(
        vec![Atom::Var(ref_var.clone())],
        vec![],
        primitive_ref(&primitive("read_ref")),
        empty_params(),
        alloc_effs.clone(),
        None,
        ctx.clone(),
    );
    let effs = make_jaxpr_effects(&[], &[], &[], &[alloc_eqn, read_eqn.clone()]).unwrap();
    assert!(effs.is_empty());

    let err = make_jaxpr_effects(&[], &[], &[], &[read_eqn]).unwrap_err();
    assert_eq!(err.source_class(), Some(SourceErrorClass::ValueError));
    assert!(err.to_string().contains("`JaxprInputEffect`"));
    assert!(
        err.to_string()
            .contains("does not have a corresponding jaxpr input.")
    );
    let _ = provider;
}

#[test]
fn envvar_const_transforms_and_nounits_tracing_work() {
    let runtime = TestRuntime::new(false);
    let provider = TestValueProvider;

    let const_val: CoreIrValue = Arc::new(NdArrayScalar {
        value: 11,
        literalable: false,
    });
    let const_in: CoreIrValue = Arc::new(NdArrayScalar {
        value: 22,
        literalable: false,
    });
    let unknown_aval = AbstractValueRef::new(ScalarAval::new("f32[]"));

    let (jaxpr, out_pvals, consts) = trace_to_jaxpr_nounits(
        |trace, args| {
            assert_eq!(args.len(), 2);
            let out_tracer =
                to_jaxpr_tracer(trace, JaxprValue::Known(Arc::clone(&const_val)), &provider)
                    .map_err(JaxprError::Core)?;
            Ok(vec![args[0].clone(), JaxprValue::Tracer(out_tracer)])
        },
        &[
            PartialVal::unknown(unknown_aval.clone()),
            PartialVal::known(Arc::clone(&const_in)),
        ],
        Instantiate::PerOutput(vec![false, true]),
        test_debug_info(None, ResultPaths::Unknown),
        &provider,
        &runtime,
    )
    .unwrap();
    assert_eq!(out_pvals.len(), 2);
    assert!(!out_pvals[0].is_known());
    assert!(!out_pvals[1].is_known());
    assert_eq!(consts.len(), 1);
    assert!(Arc::ptr_eq(&consts[0], &const_val));

    // Attach constants, test separate_consts and convert_constvars_jaxpr.
    assert!(convert_constvars_jaxpr(&jaxpr).unwrap() == jaxpr);
    let attached = jaxpr.with_consts(consts.clone()).unwrap();
    let (detached, sep_consts) = separate_consts(&attached).unwrap();
    assert_eq!(detached.num_consts(), 0);
    assert_eq!(sep_consts.len(), 1);
    assert!(Arc::ptr_eq(&sep_consts[0], &const_val));

    // move_envvars moves leading selected invars after unselected ones.
    let v0 = Var::new(ScalarAval::new("v0"));
    let v1 = Var::new(ScalarAval::new("v1"));
    let v2 = Var::new(ScalarAval::new("v2"));
    let base_jaxpr = jax::_src::core::Jaxpr::new_normal(
        &runtime,
        vec![],
        vec![v0.clone(), v1.clone(), v2.clone()],
        vec![Atom::Var(v0.clone())],
        vec![],
        Effects::new(),
        Some(test_debug_info(None, ResultPaths::Unknown)),
        false,
        None,
    )
    .unwrap();
    let moved = move_envvars(&runtime, &base_jaxpr, &[true, false]).unwrap();
    let moved_invars = moved.invars().read().unwrap().clone();
    assert_eq!(moved_invars, vec![v1.clone(), v0.clone(), v2.clone()]);

    // close_jaxpr is the 0.12.1 identity now that Jaxpr carries its consts.
    assert!(close_jaxpr(base_jaxpr.clone()) == base_jaxpr);

    // move_binders_to_front / back permute invars and keep arg-name metadata.
    let front = move_binders_to_front(&runtime, &base_jaxpr, &[false, true, false]).unwrap();
    assert_eq!(
        front.invars().read().unwrap().clone(),
        vec![v1.clone(), v0.clone(), v2.clone()]
    );
    assert!(front.debug_info().arg_names().is_none());
    let named = base_jaxpr
        .replace(
            &runtime,
            jax::_src::core::JaxprReplacement {
                debug_info: Some(test_debug_info(
                    Some(vec!["a".to_owned(), "b".to_owned(), "c".to_owned()]),
                    ResultPaths::Unknown,
                )),
                ..jax::_src::core::JaxprReplacement::default()
            },
        )
        .unwrap();
    let named_front = move_binders_to_front(&runtime, &named, &[true, false, false]).unwrap();
    assert_eq!(
        named_front.debug_info().arg_names().unwrap().as_ref(),
        ["a".to_owned(), "b".to_owned(), "c".to_owned()]
    );
    let named_back = move_binders_to_back(&runtime, &named, &[true, false, false]).unwrap();
    assert_eq!(
        named_back.debug_info().arg_names().unwrap().as_ref(),
        ["b".to_owned(), "c".to_owned(), "a".to_owned()]
    );
    // prune_jaxpr_outputs and dedup_jaxpr_outputs keep the first occurrence map.
    let dup_base = Jaxpr::new_normal(
        &runtime,
        vec![],
        vec![v0.clone(), v1.clone(), v2.clone()],
        vec![
            Atom::Var(v0.clone()),
            Atom::Var(v0.clone()),
            Atom::Var(v1.clone()),
        ],
        vec![],
        Effects::new(),
        Some(test_debug_info(None, ResultPaths::Unknown)),
        false,
        None,
    )
    .unwrap();
    let pruned = prune_jaxpr_outputs(&runtime, &dup_base, &[true, false, true]).unwrap();
    assert_eq!(
        pruned.outvars().read().unwrap().clone(),
        vec![Atom::Var(v0.clone()), Atom::Var(v1.clone())]
    );
    let (deduped, out_fwd) = dedup_jaxpr_outputs(&runtime, &dup_base, 1, None).unwrap();
    assert_eq!(out_fwd, vec![None, Some(0), None]);
    assert_eq!(
        deduped.outvars().read().unwrap().clone(),
        vec![Atom::Var(v0.clone()), Atom::Var(v1.clone())]
    );
    let (_, out_fwd_unfwdable) =
        dedup_jaxpr_outputs(&runtime, &dup_base, 1, Some(&[false])).unwrap();
    assert_eq!(out_fwd_unfwdable, vec![None, None, None]);
    let dup_rest = Jaxpr::new_normal(
        &runtime,
        vec![],
        vec![v0.clone(), v1.clone(), v2.clone()],
        vec![
            Atom::Var(v0.clone()),
            Atom::Var(v1.clone()),
            Atom::Var(v1.clone()),
        ],
        vec![],
        Effects::new(),
        Some(test_debug_info(None, ResultPaths::Unknown)),
        false,
        None,
    )
    .unwrap();
    let (dedup_rest, out_fwd_rest) = dedup_jaxpr_outputs(&runtime, &dup_rest, 1, None).unwrap();
    assert_eq!(out_fwd_rest, vec![None, None, Some(1)]);
    assert_eq!(
        dedup_rest.outvars().read().unwrap().clone(),
        vec![Atom::Var(v0.clone()), Atom::Var(v1.clone())]
    );

    let back = move_binders_to_back(&runtime, &base_jaxpr, &[true, false]).unwrap();
    assert_eq!(
        back.invars().read().unwrap().clone(),
        vec![v1.clone(), v2.clone(), v0.clone()]
    );

    // trace_to_subjaxpr_nounits_fwd identifies forwarded input constants by object identity.
    let fwd_res = trace_to_subjaxpr_nounits_fwd(
        |_trace, args| {
            Ok(vec![
                args[0].clone(),
                JaxprValue::Known(Arc::clone(&const_val)),
            ])
        },
        TraceTag::new(),
        test_debug_info(None, ResultPaths::Unknown),
        Instantiate::All(true),
        &[PartialVal::known(Arc::clone(&const_in))],
        &provider,
        &runtime,
    )
    .unwrap();
    assert_eq!(fwd_res.fwds, vec![Some(0), None]);
    assert_eq!(fwd_res.pruned_consts.len(), 1);
    assert!(Arc::ptr_eq(&fwd_res.pruned_consts[0], &const_val));

    // Verify remaining Slice D macro forwards share the same core behavior.
    let (m_detached, m_sep_consts) =
        jax::macros::_src::interpreters::partial_eval::separate_consts!(&attached).unwrap();
    assert_eq!(m_detached.num_consts(), 0);
    assert_eq!(m_sep_consts.len(), 1);
    assert!(
        jax::macros::_src::interpreters::partial_eval::convert_constvars_jaxpr!(&jaxpr).unwrap()
            == jaxpr
    );
    let m_moved = jax::macros::_src::interpreters::partial_eval::move_envvars!(
        &runtime,
        &base_jaxpr,
        &[true, false]
    )
    .unwrap();
    assert_eq!(
        m_moved.invars().read().unwrap().len(),
        base_jaxpr.invars().read().unwrap().len()
    );
    let m_effs =
        jax::macros::_src::interpreters::partial_eval::make_jaxpr_effects!(&[], &[], &[], &[])
            .unwrap();
    assert!(m_effs.is_empty());

    let m_trace = JaxprTrace::new(None, NameStack::new(), TraceTag::new());
    let m_in = JaxprTracer::new_unknown(
        m_trace.clone(),
        ScalarAval::new("f32[]"),
        Some(JaxprTracerRecipe::LambdaBinding),
    );
    let m_out = JaxprTracer::new_unknown(m_trace.clone(), ScalarAval::new("f32[]"), None);
    let m_recipe = jax::macros::_src::interpreters::partial_eval::new_eqn_recipe!(
        &m_trace,
        vec![m_in.clone()],
        std::slice::from_ref(&m_out),
        primitive_ref(&primitive("id")),
        empty_params(),
        Effects::new(),
        runtime.current_source_info(),
        None,
        &runtime,
    )
    .unwrap();
    m_out.set_recipe(Some(JaxprTracerRecipe::JaxprEqnRecipe(m_recipe)));
    let (m_jaxpr, _, _) = jax::macros::_src::interpreters::partial_eval::tracers_to_jaxpr!(
        &[m_in],
        &[m_out],
        &[],
        test_debug_info(None, ResultPaths::Unknown),
        &runtime,
    )
    .unwrap();
    assert_eq!(m_jaxpr.eqns().read().unwrap().len(), 1);

    let (mn_jaxpr, mn_pvals, mn_consts) =
        jax::macros::_src::interpreters::partial_eval::trace_to_jaxpr_nounits!(
            |_trace, args| Ok(args),
            &[PartialVal::unknown(unknown_aval)],
            Instantiate::All(false),
            test_debug_info(None, ResultPaths::Unknown),
            &provider,
            &runtime,
        )
        .unwrap();
    assert!(mn_jaxpr.eqns().read().unwrap().is_empty());
    assert_eq!(mn_pvals.len(), 1);
    assert!(mn_consts.is_empty());
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct DceableTestEffect;

impl Effect for DceableTestEffect {
    fn value_eq(&self, other: &dyn Effect) -> bool {
        (other as &dyn std::any::Any)
            .downcast_ref::<Self>()
            .is_some()
    }

    fn value_hash(&self) -> Option<u64> {
        Some(202)
    }
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct NonDceableTestEffect;

impl Effect for NonDceableTestEffect {
    fn value_eq(&self, other: &dyn Effect) -> bool {
        (other as &dyn std::any::Any)
            .downcast_ref::<Self>()
            .is_some()
    }

    fn value_hash(&self) -> Option<u64> {
        Some(303)
    }
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct TestRefEffect {
    var: Var,
}

impl Effect for TestRefEffect {
    fn value_eq(&self, other: &dyn Effect) -> bool {
        (other as &dyn std::any::Any)
            .downcast_ref::<Self>()
            .is_some_and(|other| self.var == other.var)
    }

    fn value_hash(&self) -> Option<u64> {
        Some(self.var.allocation_id() as u64)
    }

    fn jaxpr_input_effect_var(&self) -> Option<&dyn JaxprInputEffectClass<Input = Var>> {
        Some(self)
    }
}

impl JaxprInputEffectClass for TestRefEffect {
    type Input = Var;

    fn source_class_id(&self) -> std::any::TypeId {
        std::any::TypeId::of::<Self>()
    }

    fn input(&self) -> &Self::Input {
        &self.var
    }

    fn replace_input(&self, input: Self::Input) -> Self {
        Self { var: input }
    }
}

#[derive(Clone)]
struct AbstractRefAval;

impl AbstractValue for AbstractRefAval {
    fn source_repr(&self) -> Result<String, SourceError> {
        Ok("Ref{f32[]}".to_owned())
    }
}

struct TestDceProvider;

impl DceProvider for TestDceProvider {
    fn is_abstract_ref(&self, aval: &AbstractValueRef) -> bool {
        aval.str_short(false, false)
            .is_ok_and(|repr| repr.starts_with("Ref{"))
    }

    fn is_ref_effect_for(&self, effect: &EffectValue, var: &Var) -> bool {
        effect
            .downcast_ref::<TestRefEffect>()
            .is_some_and(|ref_eff| &ref_eff.var == var)
    }

    fn is_dceable_effect(&self, effect: &EffectValue) -> bool {
        effect.downcast_ref::<DceableTestEffect>().is_some()
            || jax::_src::interpreters::partial_eval::dceable_effects.contains(effect)
    }
}

#[test]
fn dce_jaxpr_prunes_dead_eqns_preserves_effects_identity_and_debug_info() {
    let runtime = TestRuntime::new(true);
    let ctx = runtime.current_jaxpr_eqn_context().unwrap();

    let x0 = Var::new(ScalarAval::new("f32[]"));
    let x1 = Var::new(ScalarAval::new("f32[]"));
    let mid = Var::new(ScalarAval::new("f32[]"));
    let y0 = Var::new(ScalarAval::new("f32[]"));
    let y1 = Var::new(ScalarAval::new("f32[]"));

    let e0 = new_jaxpr_eqn(
        vec![Atom::Var(x0.clone())],
        vec![mid.clone()],
        primitive_ref(&primitive("step0")),
        empty_params(),
        Effects::new(),
        None,
        ctx.clone(),
    );
    let e1 = new_jaxpr_eqn(
        vec![Atom::Var(mid)],
        vec![y0.clone()],
        primitive_ref(&primitive("step1")),
        empty_params(),
        Effects::new(),
        None,
        ctx.clone(),
    );
    let e2 = new_jaxpr_eqn(
        vec![Atom::Var(x1.clone())],
        vec![y1.clone()],
        primitive_ref(&primitive("dead_branch")),
        empty_params(),
        Effects::new(),
        None,
        ctx.clone(),
    );

    let dbg = test_debug_info(
        Some(vec!["x0".to_owned(), "x1".to_owned()]),
        ResultPaths::known(vec!["result[0]".to_owned(), "result[1]".to_owned()]),
    );
    let jaxpr = Jaxpr::new_normal(
        &runtime,
        vec![],
        vec![x0.clone(), x1.clone()],
        vec![Atom::Var(y0.clone()), Atom::Var(y1)],
        vec![e0, e1, e2],
        Effects::new(),
        Some(dbg),
        false,
        None,
    )
    .unwrap();

    // No-op DCE preserves exact Jaxpr identity.
    let (same, all_used) = dce_jaxpr(
        &jaxpr,
        BoolOrMask::All(true),
        BoolOrMask::All(false),
        BoolOrMask::All(true),
        &DefaultDceProvider,
        &runtime,
    )
    .unwrap();
    assert_eq!(same, jaxpr);
    assert_eq!(all_used, vec![true, true]);

    // Pruning second output drops e2, keeps transitive e0 -> e1, and filters DebugInfo.
    let (pruned, used_ins) = dce_jaxpr(
        &jaxpr,
        BoolOrMask::Mask(vec![true, false]),
        BoolOrMask::All(false),
        BoolOrMask::All(true),
        &DefaultDceProvider,
        &runtime,
    )
    .unwrap();
    assert_eq!(used_ins, vec![true, false]);
    assert_eq!(
        pruned.invars().read().unwrap().as_slice(),
        std::slice::from_ref(&x0)
    );
    assert_eq!(
        pruned.outvars().read().unwrap().as_slice(),
        &[Atom::Var(y0)]
    );
    assert_eq!(pruned.eqns().read().unwrap().len(), 2);
    assert_eq!(
        pruned.debug_info().arg_names().unwrap().as_ref(),
        &["x0".to_owned()]
    );
    assert_eq!(
        pruned.debug_info().safe_result_paths(1),
        vec!["result[0]".to_owned()]
    );

    // instantiate forces unused input to remain.
    let (inst_jaxpr, inst_used_ins) = dce_jaxpr(
        &jaxpr,
        BoolOrMask::Mask(vec![true, false]),
        BoolOrMask::Mask(vec![false, true]),
        BoolOrMask::All(true),
        &DefaultDceProvider,
        &runtime,
    )
    .unwrap();
    assert_eq!(inst_used_ins, vec![true, true]);
    assert_eq!(inst_jaxpr.invars().read().unwrap().as_slice(), &[x0, x1]);

    // Effects: non-dceable retained; dceable dropped; dead-Ref dropped when live_inputs=false.
    let r = Var::new(AbstractRefAval);
    let r_out = Var::new(ScalarAval::new("f32[]"));
    let mut non_dce_effs = Effects::new();
    non_dce_effs.insert(NonDceableTestEffect);
    let non_dce_eqn = new_jaxpr_eqn(
        vec![],
        vec![r_out.clone()],
        primitive_ref(&primitive("impure")),
        empty_params(),
        non_dce_effs.clone(),
        None,
        ctx.clone(),
    );
    let mut dce_effs = Effects::new();
    dce_effs.insert(DceableTestEffect);
    let dce_eqn = new_jaxpr_eqn(
        vec![],
        vec![Var::new(ScalarAval::new("f32[]"))],
        primitive_ref(&primitive("dceable_eff")),
        empty_params(),
        dce_effs,
        None,
        ctx.clone(),
    );
    let mut ref_effs = Effects::new();
    ref_effs.insert(TestRefEffect { var: r.clone() });
    let ref_write_eqn = new_jaxpr_eqn(
        vec![Atom::Var(r.clone())],
        vec![],
        primitive_ref(&primitive("write_ref")),
        empty_params(),
        ref_effs,
        None,
        ctx,
    );
    let dce_provider = TestDceProvider;
    assert!(has_effects(&non_dce_eqn, None, &dce_provider));
    assert!(!has_effects(&dce_eqn, None, &dce_provider));
    assert!(has_effects(&ref_write_eqn, Some(&[true]), &dce_provider));
    assert!(!has_effects(&ref_write_eqn, Some(&[false]), &dce_provider));
    assert!(
        !jax::macros::_src::interpreters::partial_eval::has_effects!(
            &ref_write_eqn,
            Some(&[false]),
            &dce_provider
        )
    );

    let eff_jaxpr = Jaxpr::new_normal(
        &runtime,
        vec![],
        vec![r],
        vec![Atom::Var(r_out)],
        vec![non_dce_eqn, dce_eqn, ref_write_eqn],
        non_dce_effs,
        Some(test_debug_info(None, ResultPaths::Unknown)),
        false,
        None,
    )
    .unwrap();
    let (eff_pruned, eff_used_ins) = jax::macros::_src::interpreters::partial_eval::dce_jaxpr!(
        &eff_jaxpr,
        BoolOrMask::Mask(vec![false]),
        BoolOrMask::All(false),
        BoolOrMask::Mask(vec![false]),
        &dce_provider,
        &runtime,
    )
    .unwrap();
    // Only non_dce_eqn survives; dce_eqn and ref_write_eqn (with dead ref input) are eliminated.
    assert_eq!(eff_used_ins, vec![false]);
    assert_eq!(eff_pruned.eqns().read().unwrap().len(), 1);
}

#[test]
fn dce_jaxpr_consts_and_closed_call_rule_work() {
    let runtime = TestRuntime::new(true);
    let ctx = runtime.current_jaxpr_eqn_context().unwrap();

    let c0 = Var::new(ScalarAval::new("i64[]"));
    let c1 = Var::new(ScalarAval::new("i64[]"));
    let x = Var::new(ScalarAval::new("f32[]"));
    let y0 = Var::new(ScalarAval::new("f32[]"));
    let y1 = Var::new(ScalarAval::new("f32[]"));

    let e0 = new_jaxpr_eqn(
        vec![Atom::Var(c0.clone()), Atom::Var(x.clone())],
        vec![y0.clone()],
        primitive_ref(&primitive("use_c0")),
        empty_params(),
        Effects::new(),
        None,
        ctx.clone(),
    );
    let e1 = new_jaxpr_eqn(
        vec![Atom::Var(c1.clone())],
        vec![y1.clone()],
        primitive_ref(&primitive("use_c1")),
        empty_params(),
        Effects::new(),
        None,
        ctx.clone(),
    );

    let val0: CoreIrValue = Arc::new(NdArrayScalar {
        value: 10,
        literalable: false,
    });
    let val1: CoreIrValue = Arc::new(NdArrayScalar {
        value: 20,
        literalable: false,
    });
    let inner = Jaxpr::new_normal(
        &runtime,
        vec![c0, c1],
        vec![x.clone()],
        vec![Atom::Var(y0.clone()), Atom::Var(y1)],
        vec![e0, e1],
        Effects::new(),
        Some(test_debug_info(None, ResultPaths::Unknown)),
        false,
        Some(vec![Arc::clone(&val0), val1]),
    )
    .unwrap();

    let (pruned_consts_jaxpr, used_consts, used_inputs) =
        jax::macros::_src::interpreters::partial_eval::dce_jaxpr_consts!(
            &inner,
            &[true, false],
            BoolOrMask::All(false),
            &DefaultDceProvider,
            &runtime,
        )
        .unwrap();
    assert_eq!(used_consts, vec![true, false]);
    assert_eq!(used_inputs, vec![true]);
    assert_eq!(pruned_consts_jaxpr.num_consts(), 1);
    assert!(Arc::ptr_eq(
        &pruned_consts_jaxpr.consts().read().unwrap()[0],
        &val0
    ));
    assert_eq!(pruned_consts_jaxpr.eqns().read().unwrap().len(), 1);

    let (direct_pruned, direct_uc, direct_ui) = dce_jaxpr_consts(
        &inner,
        &[true, false],
        BoolOrMask::All(false),
        &DefaultDceProvider,
        &runtime,
    )
    .unwrap();
    assert_eq!(direct_uc, used_consts);
    assert_eq!(direct_ui, used_inputs);
    assert_eq!(direct_pruned.num_consts(), 1);

    // closed_call rule: unchanged returns exact eqn identity; partial outputs shrink call_jaxpr.
    let detached = convert_constvars_jaxpr(&inner).unwrap();
    let call_a = Var::new(ScalarAval::new("i64[]"));
    let call_b = Var::new(ScalarAval::new("i64[]"));
    let call_x = Var::new(ScalarAval::new("f32[]"));
    let out_a = Var::new(ScalarAval::new("f32[]"));
    let out_b = Var::new(ScalarAval::new("f32[]"));
    let mut call_params = IndexMap::new();
    call_params.insert("call_jaxpr".to_owned(), Arc::new(detached) as CoreIrValue);
    let call_eqn = new_jaxpr_eqn(
        vec![
            Atom::Var(call_a.clone()),
            Atom::Var(call_b),
            Atom::Var(call_x.clone()),
        ],
        vec![out_a.clone(), out_b],
        primitive_ref(&primitive("closed_call")),
        call_params,
        Effects::new(),
        None,
        ctx,
    );

    let (unchanged_ins, unchanged_eqn) = dce_jaxpr_closed_call_rule(
        &[true, true],
        &[true, true, true],
        &call_eqn,
        &DefaultDceProvider,
        &runtime,
    )
    .unwrap();
    assert_eq!(unchanged_ins, vec![true, true, true]);
    assert!(unchanged_eqn.unwrap().is_same(&call_eqn));

    let (shrunk_ins, shrunk_eqn) = dce_jaxpr_closed_call_rule(
        &[true, false],
        &[true, true, true],
        &call_eqn,
        &DefaultDceProvider,
        &runtime,
    )
    .unwrap();
    assert_eq!(shrunk_ins, vec![true, false, true]);
    let shrunk_eqn = shrunk_eqn.expect("shrunk call eqn");
    assert_eq!(
        shrunk_eqn.invars().read().unwrap().as_slice(),
        &[Atom::Var(call_a), Atom::Var(call_x)]
    );
    assert_eq!(shrunk_eqn.outvars().read().unwrap().as_slice(), &[out_a]);
    let inner_shrunk = shrunk_eqn
        .params()
        .read()
        .unwrap()
        .get("call_jaxpr")
        .unwrap()
        .downcast_ref::<Jaxpr>()
        .unwrap()
        .clone();
    assert_eq!(inner_shrunk.eqns().read().unwrap().len(), 1);
}

#[test]
fn dynamic_jaxpr_trace_auto_dce_const_finalization_and_progenitors() {
    let runtime = TestRuntime::new(true);
    let provider = TestValueProvider;

    let pure_prim = primitive("dyn_pure");
    let pure_cb: PrimitiveCallback = Arc::new(|args, _| Ok(Arc::clone(&args[0])));
    pure_prim.def_abstract_eval(pure_cb);

    let eff_prim = primitive("dyn_eff");
    let eff_cb: PrimitiveCallback = Arc::new(|args, _| Ok(Arc::clone(&args[0])));
    eff_prim.def_effectful_abstract_eval2(eff_cb);

    // 1. auto_dce = true drops unreachable pure eqns & finalizes dead constvars,
    // while retaining effectful eqns.
    let trace = DynamicJaxprTrace::new(
        Some(test_debug_info(
            Some(vec!["a".to_owned(), "b".to_owned(), "c".to_owned()]),
            ResultPaths::Unknown,
        )),
        None,
        false,
        true,
    );
    assert!(!trace.requires_low());
    let a = dynamic_new_arg(
        &trace,
        ScalarAval::new("f32[]"),
        runtime.current_source_info(),
    );
    let b = dynamic_new_arg(
        &trace,
        ScalarAval::new("f32[]"),
        runtime.current_source_info(),
    );
    let c = dynamic_new_arg(
        &trace,
        ScalarAval::new("f32[]"),
        runtime.current_source_info(),
    );

    let dead_const: CoreIrValue = Arc::new(NdArrayScalar {
        value: 99,
        literalable: false,
    });
    let live_const: CoreIrValue = Arc::new(NdArrayScalar {
        value: 77,
        literalable: false,
    });
    let dead_const_tracer = dynamic_to_jaxpr_tracer(
        &trace,
        DynamicJaxprValue::Known(Arc::clone(&dead_const)),
        runtime.current_source_info(),
        &provider,
    )
    .unwrap();
    assert_eq!(trace.owner().const_count(), 1);

    let dead_out = dynamic_default_process_primitive(
        &trace,
        &pure_prim,
        vec![DynamicJaxprValue::Tracer(dead_const_tracer)],
        empty_params(),
        None,
        &provider,
        &runtime,
    )
    .unwrap();
    // Dropping dead_out drops the only strong ref to dead TracingEqn and its dead_const_tracer,
    // triggering DynamicJaxprTracerInner::drop -> finalize_const.
    drop(dead_out);
    assert_eq!(trace.owner().const_count(), 0);
    assert_eq!(trace.owner().eqn_count(), 0);

    // Effectful equation stays alive even if output is dropped.
    let eff_out = dynamic_default_process_primitive(
        &trace,
        &eff_prim,
        vec![DynamicJaxprValue::Tracer(a.clone())],
        empty_params(),
        None,
        &provider,
        &runtime,
    )
    .unwrap();
    drop(eff_out);
    assert_eq!(trace.owner().eqn_count(), 1);

    // Live equation chain depending on a, b, c and live_const -> tests progenitors & origin_msg.
    let DynamicPrimitiveEvalOutput::Single(step1) = dynamic_default_process_primitive(
        &trace,
        &pure_prim,
        vec![
            DynamicJaxprValue::Tracer(a.clone()),
            DynamicJaxprValue::Tracer(b),
        ],
        empty_params(),
        None,
        &provider,
        &runtime,
    )
    .unwrap() else {
        panic!("expected single output");
    };
    let DynamicPrimitiveEvalOutput::Single(step2) = dynamic_default_process_primitive(
        &trace,
        &pure_prim,
        vec![
            DynamicJaxprValue::Tracer(step1),
            DynamicJaxprValue::Tracer(c),
            DynamicJaxprValue::Known(Arc::clone(&live_const)),
        ],
        empty_params(),
        None,
        &provider,
        &runtime,
    )
    .unwrap() else {
        panic!("expected single output");
    };

    assert!(step2.short_repr().unwrap().starts_with("JitTracer("));
    assert!(matches!(
        step2.full_lower(&provider),
        DynamicJaxprValue::Tracer(_)
    ));
    assert!(step2.get_const().is_none());
    let msg_3 = step2.origin_msg();
    assert!(msg_3.contains("the arguments a, b, and c"));
    assert!(a.origin_msg().contains("the argument a"));

    let (jaxpr, constvals) = trace
        .owner()
        .to_jaxpr(
            std::slice::from_ref(&step2),
            test_debug_info(None, ResultPaths::Unknown),
            &runtime,
        )
        .unwrap();
    assert_eq!(constvals.len(), 1);
    assert!(Arc::ptr_eq(&constvals[0], &live_const));
    assert_eq!(jaxpr.eqns().read().unwrap().len(), 3);

    // invalidate clears cyclic state cleanly.
    drop(step2);
    drop(a);
    trace.invalidate();
    assert_eq!(trace.owner().const_count(), 0);
    assert_eq!(trace.owner().eqn_count(), 0);

    // 2. auto_dce = false retains dead pure equations.
    let no_dce = DynamicJaxprTrace::new(None, None, true, false);
    assert!(no_dce.requires_low());
    let in0 = dynamic_new_arg(
        &no_dce,
        ScalarAval::new("f32[]"),
        runtime.current_source_info(),
    );
    let dropped_pure = dynamic_default_process_primitive(
        &no_dce,
        &pure_prim,
        vec![DynamicJaxprValue::Tracer(in0)],
        empty_params(),
        None,
        &provider,
        &runtime,
    )
    .unwrap();
    drop(dropped_pure);
    assert_eq!(no_dce.owner().eqn_count(), 1);
}

#[test]
fn trace_to_jaxpr_dynamic_keeps_selected_inputs_and_checks_outputs() {
    let runtime = TestRuntime::new(true);
    let provider = TestValueProvider;
    let aval0 = AbstractValueRef::new(ScalarAval::new("f32[]"));
    let aval1 = AbstractValueRef::new(ScalarAval::new("i64[]"));
    let debug = test_debug_info(
        Some(vec!["x".to_owned(), "y".to_owned()]),
        ResultPaths::Unknown,
    );

    // Identity over the second input only: first input is not bound.
    let (jaxpr, out_avals, consts) = trace_to_jaxpr_dynamic(
        |_trace, args| {
            assert_eq!(args.len(), 1);
            Ok(vec![args[0].clone()])
        },
        &[aval0.clone(), aval1.clone()],
        Some(&[false, true]),
        false,
        false,
        debug.clone(),
        None,
        &provider,
        &runtime,
    )
    .unwrap();
    assert_eq!(jaxpr.invars().read().unwrap().len(), 1);
    assert!(consts.is_empty());
    assert_eq!(out_avals.len(), 1);
    assert_eq!(
        out_avals[0].source_repr().unwrap(),
        aval1.source_repr().unwrap()
    );

    // Both inputs kept, identity result.
    let (jaxpr, out_avals, _) = trace_to_jaxpr_dynamic(
        |_trace, args| Ok(vec![args[0].clone()]),
        &[aval0.clone(), aval1.clone()],
        None,
        false,
        false,
        debug.clone(),
        None,
        &provider,
        &runtime,
    )
    .unwrap();
    assert_eq!(jaxpr.invars().read().unwrap().len(), 2);
    assert_eq!(out_avals.len(), 1);

    // Invalid return jaxtype is a TypeError naming the traced function.
    let err = trace_to_jaxpr_dynamic(
        |_trace, _args| Ok(vec![Arc::new(InvalidHost) as CoreIrValue]),
        std::slice::from_ref(&aval0),
        None,
        false,
        false,
        test_debug_info(Some(vec!["x".to_owned()]), ResultPaths::Unknown),
        None,
        &provider,
        &runtime,
    )
    .unwrap_err();
    assert!(err.to_string().contains("not a valid JAX type"), "{err}");

    // keep_inputs must match in_avals length.
    let err = trace_to_jaxpr_dynamic(
        |_trace, _args| Ok(Vec::new()),
        &[],
        Some(&[true]),
        false,
        false,
        test_debug_info(None, ResultPaths::Unknown),
        None,
        &provider,
        &runtime,
    )
    .unwrap_err();
    assert!(err.to_string().contains("keep_inputs length"));
}

#[test]
fn trace_to_jaxpr_nocache_closes_jaxpr_and_reports_no_tracing() {
    let runtime = TestRuntime::new(true);
    let provider = TestValueProvider;
    let aval = AbstractValueRef::new(ScalarAval::new("f32[]"));
    let debug = test_debug_info(
        Some(vec!["x".to_owned()]),
        ResultPaths::Known(vec!["result".to_owned()].into()),
    );

    let (jaxpr, out_avals) = trace_to_jaxpr_nocache(
        |_trace, args| {
            assert_eq!(args.len(), 1);
            Ok(vec![args[0].clone()])
        },
        std::slice::from_ref(&aval),
        debug.clone(),
        false,
        false,
        None,
        &provider,
        &runtime,
    )
    .unwrap();
    assert_eq!(jaxpr.invars().read().unwrap().len(), 1);
    assert!(jaxpr.consts().read().unwrap().is_empty());
    assert_eq!(out_avals.len(), 1);
    assert_eq!(
        out_avals[0].source_repr().unwrap(),
        aval.source_repr().unwrap()
    );
    assert_eq!(jaxpr.debug_info().arg_names().unwrap().len(), 1);

    // requires_low traces through lo_ty/raise_val/lower_val defaults.
    let (low_jaxpr, low_out_avals) = trace_to_jaxpr_nocache(
        |_trace, args| Ok(vec![args[0].clone()]),
        std::slice::from_ref(&aval),
        debug,
        true,
        false,
        None,
        &provider,
        &runtime,
    )
    .unwrap();
    assert_eq!(low_jaxpr.invars().read().unwrap().len(), 1);
    assert_eq!(low_out_avals.len(), 1);

    let err = trace_to_jaxpr_nocache(
        |_trace, args| Ok(vec![args[0].clone()]),
        std::slice::from_ref(&aval),
        test_debug_info(None, ResultPaths::Unknown),
        false,
        true,
        None,
        &provider,
        &runtime,
    )
    .unwrap_err();
    assert_eq!(err.source_class(), Some(SourceErrorClass::RuntimeError));
    assert!(err.to_string().contains("'no_tracing' is set"), "{err}");
}

#[test]
fn partial_eval_jaxpr_custom_splits_by_remat_policy() {
    use jax::_src::ad_checkpoint::{everything_saveable, nothing_saveable};
    use jax::_src::core::{JaxprParams, primitive_ref};

    let runtime = TestRuntime::new(true);
    let sin = primitive("sin");
    let mul = primitive("mul");
    let a = Var::new(ScalarAval::new("f32[]"));
    let b = Var::new(ScalarAval::new("f32[]"));
    let c = Var::new(ScalarAval::new("f32[]"));
    let d = Var::new(ScalarAval::new("f32[]"));
    let make_jaxpr = || {
        Jaxpr::new_normal(
            &runtime,
            vec![],
            vec![a.clone(), b.clone()],
            vec![Atom::Var(c.clone()), Atom::Var(d.clone())],
            vec![
                new_jaxpr_eqn(
                    vec![Atom::Var(a.clone())],
                    vec![c.clone()],
                    primitive_ref(&sin),
                    JaxprParams::default(),
                    Effects::new(),
                    Some(runtime.current_source_info()),
                    runtime.current_jaxpr_eqn_context().unwrap(),
                ),
                new_jaxpr_eqn(
                    vec![Atom::Var(c.clone()), Atom::Var(b.clone())],
                    vec![d.clone()],
                    primitive_ref(&mul),
                    JaxprParams::default(),
                    Effects::new(),
                    Some(runtime.current_source_info()),
                    runtime.current_jaxpr_eqn_context().unwrap(),
                ),
            ],
            Effects::new(),
            Some(test_debug_info(None, ResultPaths::Unknown)),
            false,
            None,
        )
        .unwrap()
    };
    let jaxpr = make_jaxpr();

    // Fully known inputs with everything saveable: no staged jaxpr.
    let out = partial_eval_jaxpr_custom(
        &jaxpr,
        &[false, false],
        &[true, true],
        &[false, false],
        &[false, false],
        Some(&everything_saveable()),
        &runtime,
    )
    .unwrap();
    assert_eq!(out.out_unknowns, vec![false, false]);
    // `Saveable` writes outputs as available-but-not-instantiated, like source.
    assert_eq!(out.out_inst, vec![false, false]);
    assert_eq!(out.num_res, 0);
    assert_eq!(out.jaxpr_known.eqns().read().unwrap().len(), 2);
    assert_eq!(out.jaxpr_staged.eqns().read().unwrap().len(), 0);
    // Instantiated outputs stay in the staged jaxpr's outvars even when the
    // staged equation list is empty.
    assert_eq!(out.jaxpr_staged.outvars().read().unwrap().len(), 0);

    // Same inputs with nothing saveable: equations are duplicated (known run
    // plus staged recomputation) and the staged outputs are not instantiated.
    let out = partial_eval_jaxpr_custom(
        &jaxpr,
        &[false, false],
        &[true, true],
        &[false, false],
        &[false, false],
        Some(&nothing_saveable()),
        &runtime,
    )
    .unwrap();
    assert_eq!(out.jaxpr_known.eqns().read().unwrap().len(), 2);
    assert_eq!(out.jaxpr_staged.eqns().read().unwrap().len(), 2);
    assert_eq!(out.out_unknowns, vec![false, false]);
    assert_eq!(out.out_inst, vec![true, true]);
    // Instantiated inputs are re-bound as staged invars.
    assert_eq!(out.jaxpr_staged.invars().read().unwrap().len(), 2);
    assert_eq!(out.jaxpr_staged.outvars().read().unwrap().len(), 2);

    // Unknown inputs stay staged, and the non-instantiated known input becomes
    // a residual threaded into both jaxprs.
    let out = partial_eval_jaxpr_custom(
        &jaxpr,
        &[true, false],
        &[true, false],
        &[false, false],
        &[false, false],
        Some(&nothing_saveable()),
        &runtime,
    )
    .unwrap();
    assert_eq!(out.out_unknowns, vec![true, true]);
    assert_eq!(out.num_res, 1);
    assert_eq!(out.jaxpr_known.eqns().read().unwrap().len(), 0);
    assert_eq!(out.jaxpr_known.outvars().read().unwrap().len(), 1);
    assert_eq!(out.jaxpr_staged.invars().read().unwrap().len(), 2);
    // Both outputs are instantiated on the staged side.
    assert_eq!(out.jaxpr_staged.outvars().read().unwrap().len(), 2);

    // ensure_out_unknowns forces the corresponding outputs to be unknown.
    let forced = partial_eval_jaxpr_custom(
        &jaxpr,
        &[false, false],
        &[true, true],
        &[true, false],
        &[false, false],
        Some(&everything_saveable()),
        &runtime,
    )
    .unwrap();
    assert_eq!(forced.out_unknowns, vec![true, false]);
    let _ = make_jaxpr;
}

#[test]
fn call_partial_eval_custom_rule_threads_residuals_and_jaxpr_params() {
    use jax::_src::ad_checkpoint::nothing_saveable;
    use jax::_src::core::{Jaxpr as CoreJaxpr, primitive_ref};

    let runtime = TestRuntime::new(true);
    let mul = primitive("mul");
    let call = primitive("custom_call");
    let a = Var::new(ScalarAval::new("f32[]"));
    let b = Var::new(ScalarAval::new("f32[]"));
    let y = Var::new(ScalarAval::new("f32[]"));
    let inner = CoreJaxpr::new_normal(
        &runtime,
        vec![],
        vec![a.clone(), b.clone()],
        vec![Atom::Var(y.clone())],
        vec![new_jaxpr_eqn(
            vec![Atom::Var(a.clone()), Atom::Var(b.clone())],
            vec![y.clone()],
            primitive_ref(&mul),
            JaxprParams::default(),
            Effects::new(),
            Some(runtime.current_source_info()),
            runtime.current_jaxpr_eqn_context().unwrap(),
        )],
        Effects::new(),
        Some(test_debug_info(None, ResultPaths::Unknown)),
        false,
        None,
    )
    .unwrap();

    let mut params = indexmap::IndexMap::new();
    params.insert("jaxpr".to_owned(), Arc::new(inner) as CoreIrValue);
    let eqn = new_jaxpr_eqn(
        vec![Atom::Var(a.clone()), Atom::Var(b.clone())],
        vec![y.clone()],
        primitive_ref(&call),
        Arc::new(std::sync::RwLock::new(params)),
        Effects::new(),
        Some(runtime.current_source_info()),
        runtime.current_jaxpr_eqn_context().unwrap(),
    );

    let rule = call_partial_eval_custom_rule(
        "jaxpr",
        &identity_params_updater(),
        &nothing_saveable(),
        &[true, false],
        &[true, false],
        &eqn,
        None,
        &runtime,
    )
    .unwrap();
    assert_eq!(rule.unks_out, vec![true]);
    assert_eq!(rule.inst_out, vec![true]);
    let known = rule.known_eqn.unwrap();
    assert_eq!(known.invars().read().unwrap().len(), 1);
    assert_eq!(known.outvars().read().unwrap().len(), 1);
    let staged = rule.staged_eqn.unwrap();
    assert_eq!(staged.invars().read().unwrap().len(), 2);
    assert_eq!(staged.outvars().read().unwrap().len(), 1);
    // Residual list carries the not-instantiated input plus the new residual.
    assert_eq!(rule.residuals.len(), 2);
    let staged_jaxpr = staged
        .params()
        .read()
        .unwrap()
        .get("jaxpr")
        .unwrap()
        .downcast_ref::<CoreJaxpr>()
        .unwrap()
        .clone();
    let known_jaxpr = known
        .params()
        .read()
        .unwrap()
        .get("jaxpr")
        .unwrap()
        .downcast_ref::<CoreJaxpr>()
        .unwrap()
        .clone();
    assert_eq!(staged_jaxpr.invars().read().unwrap().len(), 2);
    assert_eq!(known_jaxpr.eqns().read().unwrap().len(), 0);
    assert_eq!(staged_jaxpr.eqns().read().unwrap().len(), 1);
}

#[test]
fn move_binders_preserves_attached_consts_and_strict_source_phases() {
    let runtime = TestRuntime::new(true);
    let constvar = Var::new(ScalarAval::new("const[]"));
    let first = Var::new(ScalarAval::new("first[]"));
    let second = Var::new(ScalarAval::new("second[]"));
    let attached = Arc::new(NdArrayScalar {
        value: 7,
        literalable: true,
    }) as CoreIrValue;
    let jaxpr = Jaxpr::new_normal(
        &runtime,
        vec![constvar.clone()],
        vec![first.clone(), second.clone()],
        vec![Atom::Var(first.clone())],
        vec![],
        Effects::new(),
        Some(test_debug_info(
            Some(vec!["first".to_owned(), "second".to_owned()]),
            ResultPaths::Unknown,
        )),
        false,
        Some(vec![Arc::clone(&attached)]),
    )
    .unwrap();

    // `in_avals` and the mask cover explicit invars, not attached constvars.
    let moved = move_binders_to_front(&runtime, &jaxpr, &[false, true]).unwrap();
    assert_eq!(
        moved.invars().read().unwrap().clone(),
        vec![second.clone(), first.clone()]
    );
    assert_eq!(moved.constvars().read().unwrap().clone(), vec![constvar]);
    assert!(Arc::ptr_eq(&moved.consts().read().unwrap()[0], &attached));
    assert_eq!(
        moved.debug_info().arg_names().unwrap().as_ref(),
        ["second".to_owned(), "first".to_owned()]
    );

    let direct_helper = jax::_src::interpreters::partial_eval::_move_to_front(
        &[1_i32, 2, 3],
        &[false, true, false],
    )
    .unwrap();
    let macro_helper = jax::macros::_src::interpreters::partial_eval::_move_to_front!(
        &[1_i32, 2, 3],
        &[false, true, false],
    )
    .unwrap();
    assert_eq!(direct_helper, macro_helper);
    let direct_cached_body = jax::_src::interpreters::partial_eval::_move_binders_to_front(
        &runtime,
        &jaxpr,
        &[false, true],
    )
    .unwrap();
    let macro_cached_body = jax::macros::_src::interpreters::partial_eval::_move_binders_to_front!(
        &runtime,
        &jaxpr,
        &[false, true],
    )
    .unwrap();
    assert_eq!(
        direct_cached_body.invars().read().unwrap().clone(),
        macro_cached_body.invars().read().unwrap().clone()
    );
    let macro_front = jax::macros::_src::interpreters::partial_eval::move_binders_to_front!(
        &runtime,
        &jaxpr,
        &[false, true],
    )
    .unwrap();
    assert_eq!(
        macro_front.invars().read().unwrap().clone(),
        vec![second.clone(), first.clone()]
    );

    // `safe_zip` reports a ValueError for metadata length mismatches, while
    // the binder-mask assertion above remains a blank AssertionError.
    let unchecked_runtime = TestRuntime::new(false);
    let short_names = jaxpr
        .replace(
            &unchecked_runtime,
            jax::_src::core::JaxprReplacement {
                debug_info: Some(test_debug_info(
                    Some(vec!["only-one".to_owned()]),
                    ResultPaths::Unknown,
                )),
                ..jax::_src::core::JaxprReplacement::default()
            },
        )
        .unwrap();
    let short_error =
        move_binders_to_front(&unchecked_runtime, &short_names, &[true, false]).unwrap_err();
    assert_eq!(
        short_error.source_class(),
        Some(SourceErrorClass::ValueError)
    );
    assert_eq!(
        short_error.to_string(),
        "safe_zip() argument 2 is longer than argument 1"
    );

    let long_names = jaxpr
        .replace(
            &unchecked_runtime,
            jax::_src::core::JaxprReplacement {
                debug_info: Some(test_debug_info(
                    Some(vec!["one".to_owned(), "two".to_owned(), "three".to_owned()]),
                    ResultPaths::Unknown,
                )),
                ..jax::_src::core::JaxprReplacement::default()
            },
        )
        .unwrap();
    let long_error = jax::macros::_src::interpreters::partial_eval::move_binders_to_front!(
        &unchecked_runtime,
        &long_names,
        &[true, false],
    )
    .unwrap_err();
    assert_eq!(
        long_error.source_class(),
        Some(SourceErrorClass::ValueError)
    );
    assert_eq!(
        long_error.to_string(),
        "safe_zip() argument 2 is shorter than argument 1"
    );
    let macro_moved = jax::macros::_src::interpreters::partial_eval::move_binders_to_back!(
        &runtime,
        &jaxpr,
        &[true],
    )
    .unwrap();
    assert_eq!(
        macro_moved.invars().read().unwrap().clone(),
        vec![second, first]
    );

    let front_error = move_binders_to_front(&runtime, &jaxpr, &[true]).unwrap_err();
    assert_eq!(
        front_error.source_class(),
        Some(SourceErrorClass::AssertionError)
    );
    assert_eq!(front_error.to_string(), "");
    let back_error = move_binders_to_back(&runtime, &jaxpr, &[true, false, true]).unwrap_err();
    assert_eq!(
        back_error.source_class(),
        Some(SourceErrorClass::AssertionError)
    );
    assert_eq!(back_error.to_string(), "");
}

#[test]
fn jaxpr_forwarding_substitutes_equations_and_preserves_rule_errors() {
    let runtime = TestRuntime::new(false);
    let first = Var::new(ScalarAval::new("first[]"));
    let second = Var::new(ScalarAval::new("second[]"));
    let middle = Var::new(ScalarAval::new("middle[]"));
    let output = Var::new(ScalarAval::new("output[]"));
    let literal = Literal::new(
        Arc::new(7_i64) as CoreIrValue,
        AbstractValueRef::new(ScalarAval::new("i64[]")),
    );
    let context = runtime.current_jaxpr_eqn_context().unwrap();
    let first_primitive = primitive("forwarding_first");
    let second_primitive = primitive("forwarding_second");
    let first_eqn = new_jaxpr_eqn(
        vec![Atom::Var(first.clone()), Atom::Literal(literal.clone())],
        vec![middle.clone()],
        primitive_ref(&first_primitive),
        empty_params(),
        Effects::new(),
        None,
        context.clone(),
    );
    let second_eqn = new_jaxpr_eqn(
        vec![Atom::Var(middle.clone()), Atom::Var(second.clone())],
        vec![output.clone()],
        primitive_ref(&second_primitive),
        empty_params(),
        Effects::new(),
        None,
        context,
    );
    let jaxpr = Jaxpr::new_normal(
        &runtime,
        vec![],
        vec![first.clone(), second.clone()],
        vec![Atom::Var(output)],
        vec![first_eqn, second_eqn.clone()],
        Effects::new(),
        Some(test_debug_info(None, ResultPaths::Unknown)),
        false,
        None,
    )
    .unwrap();

    let saw_substitution = Arc::new(AtomicBool::new(false));
    let append_once = Arc::new(AtomicBool::new(false));
    let replace_once = Arc::new(AtomicBool::new(false));
    let reorder_once = Arc::new(AtomicBool::new(false));
    let live_eqns = jaxpr.eqns();
    let live_invars = jaxpr.invars();
    let first_rule = {
        let appended = second_eqn.clone();
        let append_once = append_once.clone();
        let first_key = first_primitive.clone();
        let replace_once = replace_once.clone();
        let live_eqns = live_eqns.clone();
        Arc::new(move |_eqn: &jax::_src::core::JaxprEqn| {
            if !append_once.swap(true, Ordering::SeqCst) {
                live_eqns.write().unwrap().push(appended.clone());
            }
            if !replace_once.swap(true, Ordering::SeqCst) {
                jax::_src::interpreters::partial_eval::register_forwarding_rule(
                    &first_key,
                    Arc::new(|_eqn: &jax::_src::core::JaxprEqn| {
                        Ok((vec![Some(BigInt::from(0_i32))], None))
                    }) as jax::_src::interpreters::partial_eval::ForwardingRule,
                );
            }
            Ok((vec![Some(BigInt::from(0_i32))], None))
        }) as jax::_src::interpreters::partial_eval::ForwardingRule
    };
    let saw_substitution_rule = {
        let first = first.clone();
        let second = second.clone();
        let saw_substitution = saw_substitution.clone();
        let live_invars = live_invars.clone();
        let reorder_once = reorder_once.clone();
        Arc::new(move |eqn: &jax::_src::core::JaxprEqn| {
            let inputs = eqn.invars().read().unwrap().clone();
            if matches!(&inputs[0], Atom::Var(var) if var.same_identity(&first))
                && matches!(&inputs[1], Atom::Var(var) if var.same_identity(&second))
            {
                saw_substitution.store(true, Ordering::SeqCst);
            }
            // Mutate the live substituted equation; the algorithm must read
            // its invars after this callback returns.
            eqn.invars().write().unwrap()[0] = Atom::Var(second.clone());
            if !reorder_once.swap(true, Ordering::SeqCst) {
                live_invars.write().unwrap().swap(0, 1);
            }
            Ok((vec![Some(BigInt::from(0_i32))], Some(eqn.clone())))
        }) as jax::_src::interpreters::partial_eval::ForwardingRule
    };
    jax::macros::_src::interpreters::partial_eval::register_forwarding_rule!(
        &first_primitive,
        first_rule,
    );
    jax::macros::_src::interpreters::partial_eval::register_forwarding_rule!(
        &second_primitive,
        saw_substitution_rule,
    );
    let direct = jax::_src::interpreters::partial_eval::_jaxpr_forwarding(&jaxpr).unwrap();
    let via_macro =
        jax::macros::_src::interpreters::partial_eval::jaxpr_forwarding!(&jaxpr).unwrap();
    assert_eq!(direct, vec![Some(0)]);
    assert_eq!(live_eqns.read().unwrap().len(), 3);
    assert_eq!(via_macro, direct);
    assert!(saw_substitution.load(Ordering::SeqCst));
    assert!(replace_once.load(Ordering::SeqCst));
    assert!(
        jax::_src::interpreters::partial_eval::get_forwarding_rule(
            &first_primitive.as_primitive_ref()
        )
        .is_some()
    );

    let error_primitive = primitive("forwarding_error");
    let error_output = Var::new(ScalarAval::new("error[]"));
    let error_eqn = new_jaxpr_eqn(
        vec![Atom::Var(first.clone())],
        vec![error_output.clone()],
        primitive_ref(&error_primitive),
        empty_params(),
        Effects::new(),
        None,
        TestRuntime::new(false).current_jaxpr_eqn_context().unwrap(),
    );
    let error_jaxpr = Jaxpr::new_normal(
        &runtime,
        vec![],
        vec![first.clone()],
        vec![Atom::Var(error_output)],
        vec![error_eqn.clone()],
        Effects::new(),
        Some(test_debug_info(None, ResultPaths::Unknown)),
        false,
        None,
    )
    .unwrap();
    jax::macros::_src::interpreters::partial_eval::register_forwarding_rule!(
        &error_primitive,
        Arc::new(|_eqn: &jax::_src::core::JaxprEqn| {
            Err(JaxprError::Source(SourceError::new(
                SourceErrorClass::RuntimeError,
                "forwarding callback failed",
            )))
        }) as jax::_src::interpreters::partial_eval::ForwardingRule,
    );
    let error = jax::_src::interpreters::partial_eval::_jaxpr_forwarding(&error_jaxpr).unwrap_err();
    assert_eq!(error.source_class(), Some(SourceErrorClass::RuntimeError));
    assert_eq!(error.to_string(), "forwarding callback failed");
    // The source safe_zip arity check is independent from callback failure.
    jax::macros::_src::interpreters::partial_eval::register_forwarding_rule!(
        &error_primitive,
        Arc::new(|_eqn: &jax::_src::core::JaxprEqn| { Ok((Vec::new(), None)) })
            as jax::_src::interpreters::partial_eval::ForwardingRule,
    );
    let mismatch =
        jax::_src::interpreters::partial_eval::_jaxpr_forwarding(&error_jaxpr).unwrap_err();
    assert_eq!(mismatch.source_class(), Some(SourceErrorClass::ValueError));
    assert_eq!(
        mismatch.to_string(),
        "safe_zip() argument 2 is shorter than argument 1"
    );

    let huge_primitive = primitive("forwarding_huge");
    jax::macros::_src::interpreters::partial_eval::register_forwarding_rule!(
        &huge_primitive,
        Arc::new(|_eqn: &jax::_src::core::JaxprEqn| {
            Ok((vec![Some(BigInt::from(1_u8) << 100_u32)], None))
        }) as jax::_src::interpreters::partial_eval::ForwardingRule,
    );
    let huge_eqn = error_eqn.replace(jax::_src::core::JaxprEqnReplacement {
        primitive: Some(primitive_ref(&huge_primitive)),
        ..jax::_src::core::JaxprEqnReplacement::default()
    });
    let huge_jaxpr = error_jaxpr
        .replace(
            &runtime,
            jax::_src::core::JaxprReplacement {
                eqns: Some(Some(vec![huge_eqn])),
                ..jax::_src::core::JaxprReplacement::default()
            },
        )
        .unwrap();
    let huge = jax::_src::interpreters::partial_eval::_jaxpr_forwarding(&huge_jaxpr).unwrap_err();
    assert_eq!(huge.source_class(), Some(SourceErrorClass::IndexError));
}
