use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};

use indexmap::IndexMap;
use jax::_src::core::{
    AbstractValue, AbstractValueRef, Atom, CoreIrError, CoreIrValue, Jaxpr,
    JaxprConstructionRuntime, JaxprEqnContext, JaxprEqnContextProvider, JaxprError, JaxprParams,
    JaxprTuple, PrimitiveCallback, SourceError, SourceErrorClass, TraceTag, Var, new_jaxpr_eqn,
    primitive, primitive_ref,
};
use jax::_src::effects::{
    Effect, EffectValue, Effects, JaxprInputEffectClass, partial_eval_kept_effects,
};
use jax::_src::interpreters::partial_eval::{
    BoolOrMask, DceProvider, DefaultDceProvider, DynamicJaxprTrace, DynamicJaxprValue,
    DynamicPrimitiveEvalOutput, Instantiate, JaxprTrace, JaxprTracer, JaxprTracerRecipe,
    JaxprValue, PartialEvalRuntime, PartialEvalValueProvider, PartialVal, PrimitiveEvalOutput,
    convert_constvars_jaxpr, dce_jaxpr, dce_jaxpr_closed_call_rule, dce_jaxpr_consts,
    default_process_primitive, dynamic_default_process_primitive, dynamic_new_arg,
    dynamic_to_jaxpr_tracer, has_effects, instantiate_const, make_jaxpr_effects, move_envvars,
    new_eqn_recipe, partition_pvals, separate_consts, to_jaxpr_tracer, trace_to_jaxpr_nounits,
    trace_to_subjaxpr_nounits_fwd, tracers_to_jaxpr,
};
use jax::_src::linear_util::{DebugInfo, ResultPaths};
use jax::_src::source_info_util::{NameStack, SourceInfo, new_name_stack_with_name};
use jax::_src::util::{ToposortNode, toposort};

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
struct HostScalar {
    value: i64,
    literalable: bool,
}

#[derive(Debug, Clone)]
struct InvalidHost;

struct TestValueProvider;

impl PartialEvalValueProvider for TestValueProvider {
    fn typeof_val(&self, val: &CoreIrValue) -> Result<AbstractValueRef, CoreIrError> {
        if val.downcast_ref::<HostScalar>().is_some() {
            Ok(AbstractValueRef::new(ScalarAval::new("i64[]")))
        } else {
            Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                "unsupported host value",
            )))
        }
    }

    fn valid_jaxtype(&self, val: &CoreIrValue) -> bool {
        val.downcast_ref::<HostScalar>()
            .is_some_and(|scalar| scalar.value != i64::MIN)
            || val.downcast_ref::<InvalidHost>().is_none()
    }

    fn is_literalable(&self, val: &CoreIrValue) -> bool {
        val.downcast_ref::<HostScalar>()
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
    let scalar: CoreIrValue = Arc::new(HostScalar {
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

    fn with_input_var(&self, var: &Var) -> Option<EffectValue> {
        Some(EffectValue::new(Self { var: var.clone() }))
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
    let lit_const: CoreIrValue = Arc::new(HostScalar {
        value: 3,
        literalable: true,
    });
    let arr_const: CoreIrValue = Arc::new(HostScalar {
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
    let a: CoreIrValue = Arc::new(HostScalar {
        value: 1,
        literalable: true,
    });
    let b: CoreIrValue = Arc::new(HostScalar {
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
                HostScalar {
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
    let shared_const: CoreIrValue = Arc::new(HostScalar {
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

    let const_val: CoreIrValue = Arc::new(HostScalar {
        value: 11,
        literalable: false,
    });
    let const_in: CoreIrValue = Arc::new(HostScalar {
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
    assert_eq!(moved_invars, vec![v1, v0, v2]);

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

    fn with_input_var(&self, var: &Var) -> Option<EffectValue> {
        Some(EffectValue::new(Self { var: var.clone() }))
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

    let val0: CoreIrValue = Arc::new(HostScalar {
        value: 10,
        literalable: false,
    });
    let val1: CoreIrValue = Arc::new(HostScalar {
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

    let dead_const: CoreIrValue = Arc::new(HostScalar {
        value: 99,
        literalable: false,
    });
    let live_const: CoreIrValue = Arc::new(HostScalar {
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
fn remat_cases_and_ensure_enum_work() {
    use jax::_src::interpreters::partial_eval::{RECOMPUTE, RematCases, SAVEABLE, ensure_enum};

    assert_eq!(ensure_enum(true), SAVEABLE);
    assert_eq!(ensure_enum(false), RECOMPUTE);
    let offloaded = RematCases::offloadable("device", "pinned_host");
    assert_eq!(ensure_enum(offloaded.clone()), offloaded);
    assert_eq!(
        jax::macros::_src::interpreters::partial_eval::ensure_enum!(true),
        RematCases::Saveable
    );
    assert_eq!(
        jax::macros::_src::interpreters::partial_eval::ensure_enum!(false),
        RematCases::Recompute
    );
}

#[test]
fn jaxpr_forwarding_prune_dedup_close_move_binders_and_include_consts() {
    use jax::_src::core::{Literal, Primitive, primitive_ref};
    use jax::_src::interpreters::partial_eval::{
        close_jaxpr, dedup_jaxpr_outputs, include_consts_in_fwds, jaxpr_forwarding,
        move_binders_to_back, move_binders_to_front, prune_jaxpr_outputs, register_forwarding_rule,
    };
    use std::sync::Arc;

    let runtime = TestRuntime::new(true);
    let ctx = runtime.current_jaxpr_eqn_context().unwrap();

    let fwd_prim = Primitive::new("slice_c4_fwd_id");
    let fwd_prim_ref = primitive_ref(&fwd_prim);
    register_forwarding_rule(
        &fwd_prim_ref,
        Arc::new(|eqn| {
            let out_len = eqn.outvars().read().unwrap().len();
            Ok((vec![Some(0); out_len], None))
        }),
    );
    let opaque_prim = Primitive::new("slice_c4_opaque");
    let opaque_prim_ref = primitive_ref(&opaque_prim);

    let a = Var::new(ScalarAval::new("f32[]"));
    let b = Var::new(ScalarAval::new("f32[]"));
    let c = Var::new(ScalarAval::new("f32[]"));
    let mid = Var::new(ScalarAval::new("f32[]"));
    let out_fwd = Var::new(ScalarAval::new("f32[]"));
    let out_opaque = Var::new(ScalarAval::new("f32[]"));
    let lit = Literal::new(
        Arc::new(HostScalar {
            value: 99,
            literalable: true,
        }),
        AbstractValueRef::new(ScalarAval::new("i64[]")),
    );

    let eqns = vec![
        new_jaxpr_eqn(
            vec![Atom::Var(a.clone())],
            vec![mid.clone()],
            fwd_prim_ref.clone(),
            empty_params(),
            Effects::new(),
            None,
            ctx.clone(),
        ),
        new_jaxpr_eqn(
            vec![Atom::Var(mid)],
            vec![out_fwd.clone()],
            fwd_prim_ref,
            empty_params(),
            Effects::new(),
            None,
            ctx.clone(),
        ),
        new_jaxpr_eqn(
            vec![Atom::Var(b.clone())],
            vec![out_opaque.clone()],
            opaque_prim_ref,
            empty_params(),
            Effects::new(),
            None,
            ctx,
        ),
    ];

    let dbg = test_debug_info(
        Some(vec!["a".to_owned(), "b".to_owned(), "c".to_owned()]),
        ResultPaths::Known(Arc::from([
            "result[0]".to_owned(),
            "result[1]".to_owned(),
            "result[2]".to_owned(),
            "result[3]".to_owned(),
        ])),
    );
    let closed_const: CoreIrValue = Arc::new(HostScalar {
        value: 7,
        literalable: false,
    });
    let cv = Var::new(ScalarAval::new("i64[]"));
    let jaxpr = Jaxpr::new_normal(
        &runtime,
        vec![cv],
        vec![a.clone(), b.clone(), c.clone()],
        vec![
            Atom::Var(out_fwd.clone()),
            Atom::Var(out_opaque),
            Atom::Literal(lit),
            Atom::Var(out_fwd.clone()),
        ],
        eqns,
        Effects::new(),
        Some(dbg),
        false,
        Some(vec![Arc::clone(&closed_const)]),
    )
    .unwrap();

    assert_eq!(
        jax::macros::_src::interpreters::partial_eval::jaxpr_forwarding!(&jaxpr).unwrap(),
        vec![Some(0), None, None, Some(0)]
    );
    assert_eq!(
        jaxpr_forwarding(&jaxpr).unwrap(),
        vec![Some(0), None, None, Some(0)]
    );

    let pruned = prune_jaxpr_outputs(&jaxpr, &[true, false, true, false], &runtime).unwrap();
    assert_eq!(pruned.outvars().read().unwrap().len(), 2);
    assert_eq!(
        pruned.debug_info().result_paths(),
        &ResultPaths::Known(Arc::from(["result[0]".to_owned(), "result[2]".to_owned()]))
    );
    let m_pruned = jax::macros::_src::interpreters::partial_eval::prune_jaxpr_outputs!(
        &jaxpr,
        &[true, false, true, false],
        &runtime,
    )
    .unwrap();
    assert_eq!(m_pruned.outvars().read().unwrap().len(), 2);

    let (deduped, out_fwd_map) = dedup_jaxpr_outputs(&jaxpr, 1, None, &runtime).unwrap();
    assert_eq!(deduped.outvars().read().unwrap().len(), 3);
    assert_eq!(out_fwd_map, vec![None, None, None, Some(0)]);
    let (m_deduped, m_fwd_map) =
        jax::macros::_src::interpreters::partial_eval::dedup_jaxpr_outputs!(
            &jaxpr, 1, None, &runtime,
        )
        .unwrap();
    assert_eq!(m_deduped.outvars().read().unwrap().len(), 3);
    assert_eq!(m_fwd_map, out_fwd_map);

    let closed = close_jaxpr(&jaxpr);
    assert_eq!(closed.num_consts(), 1);
    let m_closed = jax::macros::_src::interpreters::partial_eval::close_jaxpr!(&jaxpr);
    assert_eq!(m_closed.num_consts(), 1);

    let front = move_binders_to_front(&jaxpr, &[false, true, false], &runtime).unwrap();
    assert_eq!(
        front.invars().read().unwrap().as_slice(),
        &[b.clone(), a.clone(), c.clone()]
    );
    assert_eq!(
        front.debug_info().arg_names().map(|n| n.to_vec()),
        Some(vec!["b".to_owned(), "a".to_owned(), "c".to_owned()])
    );
    let m_front = jax::macros::_src::interpreters::partial_eval::move_binders_to_front!(
        &jaxpr,
        &[false, true, false],
        &runtime,
    )
    .unwrap();
    assert_eq!(
        m_front.invars().read().unwrap().as_slice(),
        &[b.clone(), a.clone(), c.clone()]
    );

    let back = move_binders_to_back(&jaxpr, &[true, false], &runtime).unwrap();
    assert_eq!(
        back.invars().read().unwrap().as_slice(),
        &[b.clone(), c.clone(), a.clone()]
    );
    assert_eq!(
        back.debug_info().arg_names().map(|n| n.to_vec()),
        Some(vec!["b".to_owned(), "c".to_owned(), "a".to_owned()])
    );
    let m_back = jax::macros::_src::interpreters::partial_eval::move_binders_to_back!(
        &jaxpr,
        &[true, false],
        &runtime,
    )
    .unwrap();
    assert_eq!(m_back.invars().read().unwrap().as_slice(), &[b, c, a]);

    let c0: CoreIrValue = Arc::new(HostScalar {
        value: 1,
        literalable: false,
    });
    let c1: CoreIrValue = Arc::new(HostScalar {
        value: 2,
        literalable: false,
    });
    let fresh_res: CoreIrValue = Arc::new(HostScalar {
        value: 3,
        literalable: false,
    });
    let (new_fwds, remaining) = include_consts_in_fwds(
        &[Arc::clone(&c0), Arc::clone(&c1)],
        &[None, Some(0), None],
        &[Arc::clone(&fresh_res), Arc::clone(&c1)],
    )
    .unwrap();
    assert_eq!(new_fwds, vec![None, Some(2), Some(1)]);
    assert_eq!(remaining.len(), 1);
    assert!(Arc::ptr_eq(&remaining[0], &fresh_res));
}

#[test]
fn constant_folding_inline_jaxpr_and_tracer_as_name() {
    use jax::_src::core::{Literal, Primitive, primitive_ref};
    use jax::_src::interpreters::partial_eval::{
        TracerAsName, dynamic_new_arg, inline_jaxpr_into_trace, register_const_fold_rule,
        try_constant_folding,
    };
    use jax::_src::source_info_util::new_name_stack_with_name;
    use std::collections::HashSet;
    use std::sync::Arc;

    let runtime = TestRuntime::new(true);
    let provider = TestValueProvider;
    let ctx = runtime.current_jaxpr_eqn_context().unwrap();

    let cf_add = Primitive::new("slice_c4_cf_add");
    let cf_add_ref = primitive_ref(&cf_add);
    register_const_fold_rule(
        &cf_add_ref,
        Arc::new(|consts_in, _params, _out_avals| {
            let Some(a) = consts_in[0]
                .as_ref()
                .and_then(|v| v.downcast_ref::<HostScalar>())
            else {
                return Ok(None);
            };
            let Some(b) = consts_in[1]
                .as_ref()
                .and_then(|v| v.downcast_ref::<HostScalar>())
            else {
                return Ok(None);
            };
            Ok(Some(vec![Arc::new(HostScalar {
                value: a.value + b.value,
                literalable: false,
            }) as CoreIrValue]))
        }),
    );

    let pass_prim = Primitive::new("slice_c4_pass");
    let pass_prim_ref = primitive_ref(&pass_prim);

    let cv = Var::new(ScalarAval::new("i64[]"));
    let xv = Var::new(ScalarAval::new("f32[]"));
    let folded_v = Var::new(ScalarAval::new("i64[]"));
    let pass_v = Var::new(ScalarAval::new("f32[]"));
    let lit5 = Literal::new(
        Arc::new(HostScalar {
            value: 5,
            literalable: true,
        }),
        AbstractValueRef::new(ScalarAval::new("i64[]")),
    );

    let mut effs = Effects::new();
    effs.insert(TestVarInputEffect { var: xv.clone() });

    let eqns = vec![
        new_jaxpr_eqn(
            vec![Atom::Var(cv.clone()), Atom::Literal(lit5)],
            vec![folded_v.clone()],
            cf_add_ref.clone(),
            empty_params(),
            Effects::new(),
            None,
            ctx.clone(),
        ),
        new_jaxpr_eqn(
            vec![Atom::Var(xv.clone())],
            vec![pass_v.clone()],
            pass_prim_ref,
            empty_params(),
            effs,
            Some(SourceInfo::new(None, new_name_stack_with_name("inner"))),
            ctx,
        ),
    ];
    let closed_10: CoreIrValue = Arc::new(HostScalar {
        value: 10,
        literalable: false,
    });
    let jaxpr = Jaxpr::new_normal(
        &runtime,
        vec![cv],
        vec![xv],
        vec![Atom::Var(folded_v), Atom::Var(pass_v)],
        eqns,
        Effects::new(),
        Some(test_debug_info(None, ResultPaths::Unknown)),
        false,
        Some(vec![Arc::clone(&closed_10)]),
    )
    .unwrap();

    let outer_trace = DynamicJaxprTrace::new(
        Some(test_debug_info(None, ResultPaths::Unknown)),
        None,
        false,
        false,
    );
    let caller_src = SourceInfo::new(None, new_name_stack_with_name("outer"));
    let arg_tracer = dynamic_new_arg(&outer_trace, ScalarAval::new("f32[]"), caller_src.clone());
    assert!(
        try_constant_folding(
            &cf_add_ref,
            std::slice::from_ref(&arg_tracer),
            &empty_params(),
            &[AbstractValueRef::new(ScalarAval::new("f32[]"))],
        )
        .unwrap()
        .is_none()
    );

    let out_tracers = jax::macros::_src::interpreters::partial_eval::inline_jaxpr_into_trace!(
        &outer_trace,
        &caller_src,
        &jaxpr,
        std::slice::from_ref(&closed_10),
        std::slice::from_ref(&arg_tracer),
        &provider,
        &runtime,
    )
    .unwrap();
    assert_eq!(out_tracers.len(), 2);
    let folded_scalar = out_tracers[0]
        .get_const()
        .expect("folded const")
        .downcast_ref::<HostScalar>()
        .unwrap()
        .value;
    assert_eq!(folded_scalar, 15);
    assert_eq!(outer_trace.owner().eqn_count(), 1);

    let (inlined_jaxpr, _) = outer_trace
        .owner()
        .to_jaxpr(
            &out_tracers,
            test_debug_info(None, ResultPaths::Unknown),
            &runtime,
        )
        .unwrap();
    let eqns_handle = inlined_jaxpr.eqns();
    let emitted_eqns = eqns_handle.read().unwrap();
    assert_eq!(emitted_eqns.len(), 1);
    let src_handle = emitted_eqns[0].source_info();
    let emitted_src = src_handle.downcast_ref::<SourceInfo>().unwrap();
    assert_eq!(emitted_src.name_stack().len(), 2);
    let Atom::Var(caller_var) = arg_tracer.val() else {
        panic!("expected arg var");
    };
    assert!(
        emitted_eqns[0]
            .effects()
            .contains(EffectValue::new(TestVarInputEffect { var: caller_var }))
    );

    let direct = inline_jaxpr_into_trace(
        &outer_trace,
        &caller_src,
        &jaxpr,
        std::slice::from_ref(&closed_10),
        &[arg_tracer],
        &provider,
        &runtime,
    )
    .unwrap();
    assert_eq!(direct.len(), 2);

    let n1 = TracerAsName::from_val(Arc::clone(&closed_10), &provider);
    let n2 = TracerAsName::new(Arc::clone(&closed_10));
    let n3 = TracerAsName::new(Arc::new(HostScalar {
        value: 10,
        literalable: false,
    }));
    assert_eq!(n1, n2);
    assert_ne!(n1, n3);
    let mut set = HashSet::new();
    set.insert(n1);
    assert!(set.contains(&n2));
    assert!(!set.contains(&n3));
}

#[test]
fn partial_eval_jaxpr_nounits_and_fwd_upstream_unzip_example() {
    use jax::_src::core::{Primitive, primitive_ref};
    use jax::_src::interpreters::partial_eval::{
        partial_eval_jaxpr_nounits, partial_eval_jaxpr_nounits_fwd,
    };
    use std::sync::Arc;

    let runtime = TestRuntime::new(true);
    let provider = TestValueProvider;
    let ctx = runtime.current_jaxpr_eqn_context().unwrap();

    let cos_p = Primitive::new("cos");
    let sin_p = Primitive::new("sin");
    let neg_p = Primitive::new("neg");
    let mul_p = Primitive::new("mul");

    let a = Var::new(ScalarAval::new("f32[]"));
    let b = Var::new(ScalarAval::new("f32[]"));
    let c = Var::new(ScalarAval::new("f32[]"));
    let d = Var::new(ScalarAval::new("f32[]"));
    let e = Var::new(ScalarAval::new("f32[]"));
    let f = Var::new(ScalarAval::new("f32[]"));

    let jaxpr = Jaxpr::new_normal(
        &runtime,
        vec![],
        vec![a.clone(), b.clone()],
        vec![Atom::Var(c.clone()), Atom::Var(f.clone())],
        vec![
            new_jaxpr_eqn(
                vec![Atom::Var(a.clone())],
                vec![c],
                primitive_ref(&cos_p),
                empty_params(),
                Effects::new(),
                None,
                ctx.clone(),
            ),
            new_jaxpr_eqn(
                vec![Atom::Var(a.clone())],
                vec![d.clone()],
                primitive_ref(&sin_p),
                empty_params(),
                Effects::new(),
                None,
                ctx.clone(),
            ),
            new_jaxpr_eqn(
                vec![Atom::Var(d)],
                vec![e.clone()],
                primitive_ref(&neg_p),
                empty_params(),
                Effects::new(),
                None,
                ctx.clone(),
            ),
            new_jaxpr_eqn(
                vec![Atom::Var(e), Atom::Var(b)],
                vec![f],
                primitive_ref(&mul_p),
                empty_params(),
                Effects::new(),
                None,
                ctx.clone(),
            ),
        ],
        Effects::new(),
        Some(test_debug_info(None, ResultPaths::Unknown)),
        false,
        None,
    )
    .unwrap();

    let (known, unknown, out_unknowns, res_avals) = partial_eval_jaxpr_nounits(
        &jaxpr,
        &[false, true],
        Instantiate::All(false),
        &provider,
        &runtime,
    )
    .unwrap();
    assert_eq!(out_unknowns, vec![false, true]);
    assert_eq!(res_avals.len(), 1);
    assert_eq!(known.invars().read().unwrap().len(), 1);
    assert_eq!(known.eqns().read().unwrap().len(), 3);
    assert_eq!(known.outvars().read().unwrap().len(), 2);
    assert_eq!(unknown.invars().read().unwrap().len(), 2);
    assert_eq!(unknown.eqns().read().unwrap().len(), 1);
    assert_eq!(unknown.outvars().read().unwrap().len(), 1);

    let (known_inst, unknown_inst, out_uk_inst, res_avals_inst) =
        jax::macros::_src::interpreters::partial_eval::partial_eval_jaxpr_nounits!(
            &jaxpr,
            &[false, true],
            Instantiate::All(true),
            &provider,
            &runtime,
        )
        .unwrap();
    assert_eq!(out_uk_inst, vec![true, true]);
    assert_eq!(res_avals_inst.len(), 2);
    assert_eq!(known_inst.outvars().read().unwrap().len(), 2);
    assert_eq!(unknown_inst.invars().read().unwrap().len(), 3);

    // Direct input forwarding when a known input flows into an unknown eqn.
    let fa = Var::new(ScalarAval::new("f32[]"));
    let fb = Var::new(ScalarAval::new("f32[]"));
    let fout = Var::new(ScalarAval::new("f32[]"));
    let fc_var = Var::new(ScalarAval::new("i64[]"));
    let closed_c: CoreIrValue = Arc::new(HostScalar {
        value: 42,
        literalable: false,
    });
    let fwd_jaxpr = Jaxpr::new_normal(
        &runtime,
        vec![fc_var.clone()],
        vec![fa.clone(), fb.clone()],
        vec![Atom::Var(fout.clone())],
        vec![new_jaxpr_eqn(
            vec![Atom::Var(fc_var), Atom::Var(fa), Atom::Var(fb)],
            vec![fout],
            primitive_ref(&mul_p),
            empty_params(),
            Effects::new(),
            None,
            ctx,
        )],
        Effects::new(),
        Some(test_debug_info(None, ResultPaths::Unknown)),
        false,
        Some(vec![closed_c]),
    )
    .unwrap();

    let (_k_fwd, _u_fwd, _uk_fwd, res_fwd, fwds) =
        jax::macros::_src::interpreters::partial_eval::partial_eval_jaxpr_nounits_fwd!(
            &fwd_jaxpr,
            &[false, true],
            Instantiate::All(false),
            BoolOrMask::All(true),
            &provider,
            &runtime,
        )
        .unwrap();
    assert_eq!(fwds, vec![Some(0), Some(1)]);
    assert!(res_fwd.is_empty());

    let (_k_mask, _u_mask, _uk_mask, res_mask, fwds_mask) = partial_eval_jaxpr_nounits_fwd(
        &fwd_jaxpr,
        &[false, true],
        Instantiate::All(false),
        BoolOrMask::Mask(vec![false, false]),
        &provider,
        &runtime,
    )
    .unwrap();
    assert_eq!(fwds_mask, vec![None, None]);
    assert_eq!(res_mask.len(), 2);
}

#[test]
fn trace_to_jaxpr_dynamic_and_macros() {
    use jax::_src::core::{Primitive, primitive_ref};
    use jax::_src::interpreters::partial_eval::{
        DynamicJaxprTracer, dynamic_emit_eqn, trace_to_jaxpr_dynamic,
    };
    use jax::_src::linear_util::wrap_init;
    use std::sync::Arc;

    let runtime = TestRuntime::new(true);
    let provider = TestValueProvider;
    let id_prim = Primitive::new("slice_c4_id_dyn");
    let id_ref = primitive_ref(&id_prim);
    let closed_const: CoreIrValue = Arc::new(HostScalar {
        value: 77,
        literalable: false,
    });

    let dbg = test_debug_info(
        Some(vec!["x".to_owned(), "y".to_owned(), "z".to_owned()]),
        ResultPaths::Unknown,
    );
    let closed_const_clone = Arc::clone(&closed_const);
    let runtime_for_fn = TestRuntime::new(true);
    let fun = wrap_init(
        "dynamic_test",
        Arc::new(move |args, _kwargs| {
            let x = args[0]
                .downcast_ref::<DynamicJaxprTracer>()
                .expect("x tracer")
                .clone();
            let trace = x.trace().clone();
            let outs = dynamic_emit_eqn(
                &trace,
                vec![x],
                vec![AbstractValueRef::new(ScalarAval::new("f32[]"))],
                id_ref.clone(),
                empty_params(),
                Effects::new(),
                None,
                None,
                &runtime_for_fn,
            )?;
            let second_kept = args[1].clone();
            Ok(Arc::new(JaxprTuple::new(vec![
                Arc::new(outs[0].clone()),
                second_kept,
                Arc::clone(&closed_const_clone),
            ])) as CoreIrValue)
        }),
        None,
        dbg,
    );

    let in_avals = vec![
        AbstractValueRef::new(ScalarAval::new("f32[]")),
        AbstractValueRef::new(ScalarAval::new("f32[]")),
        AbstractValueRef::new(ScalarAval::new("f32[]")),
    ];
    let (jaxpr, out_avals, consts) = trace_to_jaxpr_dynamic(
        &fun,
        &in_avals,
        Some(&[true, false, true]),
        false,
        false,
        &provider,
        &runtime,
    )
    .unwrap();
    assert_eq!(jaxpr.invars().read().unwrap().len(), 4);
    assert_eq!(
        jaxpr
            .with_consts(consts.clone())
            .unwrap()
            .invars()
            .read()
            .unwrap()
            .len(),
        3
    );
    assert_eq!(out_avals.len(), 3);
    assert_eq!(consts.len(), 1);
    assert!(Arc::ptr_eq(&consts[0], &closed_const));

    let (m_jaxpr, m_out_avals, m_consts) =
        jax::macros::_src::interpreters::partial_eval::trace_to_jaxpr_dynamic!(
            &fun,
            &in_avals,
            Some(&[true, false, true]),
            false,
            false,
            &provider,
            &runtime,
        )
        .unwrap();
    assert_eq!(m_jaxpr.invars().read().unwrap().len(), 4);
    assert_eq!(m_out_avals.len(), 3);
    assert_eq!(m_consts.len(), 1);

    let bad_fun = wrap_init(
        "bad_dyn",
        Arc::new(|_args, _kwargs| Ok(Arc::new(InvalidHost) as CoreIrValue)),
        None,
        test_debug_info(
            Some(vec!["x".to_owned()]),
            ResultPaths::Known(Arc::from(["result.bad".to_owned()])),
        ),
    );
    let err = trace_to_jaxpr_dynamic(
        &bad_fun,
        &[AbstractValueRef::new(ScalarAval::new("f32[]"))],
        None,
        false,
        false,
        &provider,
        &runtime,
    )
    .expect_err("invalid return type should fail");
    assert!(matches!(
        err,
        JaxprError::Source(SourceError {
            class: SourceErrorClass::TypeError,
            ..
        })
    ));
}
