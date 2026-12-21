use std::any::Any;
use std::error::Error;
use std::fmt;
use std::sync::{Arc, Mutex};

use jax::_src::core::{
    AbstractValue, AbstractValueRef, Atom, CoreIrError, CoreIrValue, DropVar, EvalOutput,
    FlatTreeProvider, Inline, Jaxpr, JaxprConstructionRuntime, JaxprEqnContext,
    JaxprEqnContextManager, JaxprEqnContextProvider, JaxprEqnContextStateProvider,
    JaxprEvalProvider, Literal, SourceError, SourceErrorClass, Var, VarNameContext, eqn_effects,
    eqn_params_const_args, eval_jaxpr, gensym, jaxpr_as_fun, jaxpr_const_args, join_effects,
    new_jaxpr_eqn, positional_effects, primitive, primitive_ref, resolve_input_effects,
    shift_arg_names, subst_input_effects, update_xla_metadata_with,
};
use jax::_src::core::{JaxprConstArgsProvider, JaxprParams};
use jax::_src::effects::{Effect, EffectValue, Effects, JaxprInputEffectClass};
use jax::_src::linear_util::{DebugInfo, ResultPaths};
use jax::_src::source_info_util::{SourceInfo, new_name_stack_with_name};

#[derive(Clone)]
struct TestAval {
    label: &'static str,
}

impl AbstractValue for TestAval {
    fn source_repr(&self) -> Result<String, jax::_src::core::SourceError> {
        Ok(self.label.to_owned())
    }
}

#[derive(Default)]
struct Names;

impl VarNameContext for Names {
    fn var_name(&self, _var: &Var) -> Result<String, jax::_src::core::SourceError> {
        Ok("v0".to_owned())
    }
}

struct FailingAval;

#[derive(Debug)]
struct ReprCause;

impl fmt::Display for ReprCause {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("provider repr cause")
    }
}

impl std::error::Error for ReprCause {}

impl AbstractValue for FailingAval {
    fn source_repr(&self) -> Result<String, SourceError> {
        Err(SourceError::with_cause(
            SourceErrorClass::KeyError,
            "missing aval repr",
            ReprCause,
        ))
    }
}

struct MetadataAval;

impl AbstractValue for MetadataAval {
    fn source_repr(&self) -> Result<String, SourceError> {
        Ok("metadata".to_owned())
    }

    fn update_weak_type(&self, weak_type: bool) -> Option<AbstractValueRef> {
        Some(AbstractValueRef::new(TestAval {
            label: if weak_type { "weak" } else { "strong" },
        }))
    }
}

struct FailingNames;

impl VarNameContext for FailingNames {
    fn var_name(&self, _var: &Var) -> Result<String, SourceError> {
        Err(SourceError::new(
            SourceErrorClass::KeyError,
            "missing variable",
        ))
    }
}

struct ReentrantDropAval {
    var: Arc<Mutex<Option<Var>>>,
    observed: Arc<Mutex<Option<bool>>>,
}

impl AbstractValue for ReentrantDropAval {
    fn source_repr(&self) -> Result<String, SourceError> {
        Ok("old".to_owned())
    }
}

impl Drop for ReentrantDropAval {
    fn drop(&mut self) {
        let observed = self
            .var
            .lock()
            .ok()
            .and_then(|guard| guard.as_ref().and_then(Var::try_aval))
            .is_some();
        if let Ok(mut slot) = self.observed.lock() {
            *slot = Some(observed);
        }
    }
}

struct TestFlatTree;

impl FlatTreeProvider for TestFlatTree {
    fn unflatten(&self, values: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
        Ok(values.to_vec())
    }

    fn flatten(
        &self,
        values: Vec<CoreIrValue>,
    ) -> Result<jax::_src::core::FlatTreeValues, CoreIrError> {
        Ok(jax::_src::core::FlatTreeValues {
            values,
            metadata: Arc::new("tree"),
        })
    }
}

struct OrderedFlatTree {
    events: Arc<Mutex<Vec<&'static str>>>,
    fail: bool,
}

impl FlatTreeProvider for OrderedFlatTree {
    fn unflatten(&self, values: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
        self.events.lock().unwrap().push("unflatten");
        if self.fail {
            return Err(CoreIrError::UnsupportedProvider {
                operation: "test_unflatten",
            });
        }
        Ok(values.to_vec())
    }

    fn flatten(
        &self,
        values: Vec<CoreIrValue>,
    ) -> Result<jax::_src::core::FlatTreeValues, CoreIrError> {
        Ok(jax::_src::core::FlatTreeValues {
            values,
            metadata: Arc::new("ordered-tree"),
        })
    }
}

struct RaiseAval {
    events: Arc<Mutex<Vec<&'static str>>>,
}

impl AbstractValue for RaiseAval {
    fn source_repr(&self) -> Result<String, SourceError> {
        Ok("raise".to_owned())
    }

    fn raise_val(&self, values: &[CoreIrValue]) -> Result<CoreIrValue, CoreIrError> {
        self.events.lock().unwrap().push("raise_val");
        Ok(Arc::new(values.len()))
    }
}

#[test]
fn fresh_vars_have_allocation_identity_and_clones_alias() {
    let first = Var::new(TestAval { label: "i32[]" });
    let second = Var::new(TestAval { label: "i32[]" });
    assert!(!first.same_identity(&second));
    assert_ne!(first, second);
    assert!(first.same_identity(&first.clone()));
    assert_eq!(first, first.clone());
    assert!(format!("{first}").starts_with("Var(id="));
    assert!(format!("{first}").ends_with(":i32[]"));
}

#[test]
fn aval_is_mutable_through_identity_aliases() {
    let first = Var::new(TestAval { label: "old" });
    let alias = first.clone();
    first.set_aval(TestAval { label: "new" });
    assert_eq!(alias.aval().str_short(false, false).unwrap(), "new");
}

#[test]
fn dropvar_is_a_var_with_drop_repr_and_ignored_context() {
    let drop = DropVar::new(TestAval { label: "f32[]" });
    let as_var = drop.as_var();
    assert!(as_var.is_drop_var());
    assert!(drop.is_drop_var());
    assert_eq!(format!("{drop:?}"), "_");
    assert_eq!(drop.pretty_print(&Names, false).unwrap(), "_");
    assert_eq!(as_var.pretty_print(&Names, true).unwrap(), "_");
}

#[test]
fn gensym_returns_constructor_instead_of_counter() {
    let constructor = gensym();
    let value = constructor(AbstractValueRef::new(TestAval { label: "bool[]" }));
    assert!(!value.is_drop_var());
    assert_eq!(value.aval().str_short(false, false).unwrap(), "bool[]");
}

#[test]
fn abstract_value_source_defaults_and_frontiers_are_explicit() {
    let aval = TestAval { label: "aval" };
    assert!(!aval.is_high());
    let handle = AbstractValueRef::new(aval);
    assert_eq!(handle.leading_axis_spec(), 0);
    assert_eq!(handle.lo_ty().len(), 1);
    let value: CoreIrValue = Arc::new(7_i32);
    assert_eq!(handle.lower_val(Arc::clone(&value)).unwrap().len(), 1);
    assert!(matches!(
        handle.raise_val(&[]),
        Err(CoreIrError::ValueError { .. })
    ));
    assert!(matches!(
        handle.to_tangent_aval(),
        Err(CoreIrError::NotImplemented {
            method: "to_tangent_aval"
        })
    ));
    assert!(matches!(
        handle.dec_rank(1, &()),
        Err(CoreIrError::UnsupportedProvider {
            operation: "mapped_aval"
        })
    ));
}

#[test]
fn source_self_defaults_return_the_existing_handle_and_flat_tree_calls_are_real() {
    let handle = AbstractValueRef::new(TestAval { label: "aval" });
    assert!(handle.ptr_eq(&handle.update_weak_type(true)));
    assert!(handle.ptr_eq(&handle.update_manual_axis_type(&())));
    assert!(handle.ptr_eq(&handle.strip_weak_type()));
    assert!(handle.ptr_eq(&handle.normalize()));
    assert!(handle.ptr_eq(&handle.lo_ty()[0]));
    let metadata = AbstractValueRef::new(MetadataAval);
    assert_eq!(
        metadata
            .update_weak_type(true)
            .str_short(false, false)
            .unwrap(),
        "weak"
    );

    let value: CoreIrValue = Arc::new(1_i32);
    let tree = TestFlatTree;
    assert_eq!(
        *handle
            .raise_val2(&tree, &[Arc::clone(&value)])
            .unwrap()
            .downcast::<i32>()
            .unwrap(),
        1
    );
    let flat = handle.lower_val2(&tree, value).unwrap();
    assert_eq!(flat.values.len(), 1);
    assert_eq!(*flat.metadata.downcast::<&str>().unwrap(), "tree");
}

#[test]
fn source_errors_keep_not_implemented_arity_and_repr_boundaries() {
    let handle = AbstractValueRef::new(TestAval { label: "aval" });
    let error = handle.to_tangent_aval().unwrap_err();
    assert_eq!(error.to_string(), "must override");
    assert_eq!(
        error.source_class(),
        Some(SourceErrorClass::NotImplementedError)
    );
    assert_eq!(
        handle.raise_val(&[]).unwrap_err().to_string(),
        "not enough values to unpack (expected 1, got 0)"
    );
    let two: Vec<CoreIrValue> = vec![Arc::new(1_i32), Arc::new(2_i32)];
    assert_eq!(
        handle.raise_val(&two).unwrap_err().to_string(),
        "too many values to unpack (expected 1)"
    );

    let var = Var::new(FailingAval);
    let repr_error = var.try_repr().unwrap_err();
    assert_eq!(repr_error.class, SourceErrorClass::KeyError);
    assert_eq!(repr_error.to_string(), "missing aval repr");
    assert_eq!(
        repr_error.source().unwrap().to_string(),
        "provider repr cause"
    );
    let context_error = Var::new(TestAval { label: "aval" })
        .pretty_print(&FailingNames, true)
        .unwrap_err();
    assert_eq!(context_error.class, SourceErrorClass::KeyError);
}

#[test]
fn replacing_aval_drops_old_provider_after_releasing_var_lock() {
    let var_slot = Arc::new(Mutex::new(None));
    let observed = Arc::new(Mutex::new(None));
    let var = Var::new(ReentrantDropAval {
        var: Arc::clone(&var_slot),
        observed: Arc::clone(&observed),
    });
    *var_slot.lock().unwrap() = Some(var.clone());
    var.set_aval(TestAval { label: "new" });
    assert_eq!(*observed.lock().unwrap(), Some(true));
}

#[test]
fn raise_val2_unflattens_before_invoking_the_aval_and_stops_on_provider_error() {
    let events = Arc::new(Mutex::new(Vec::new()));
    let aval = AbstractValueRef::new(RaiseAval {
        events: Arc::clone(&events),
    });
    let provider = OrderedFlatTree {
        events: Arc::clone(&events),
        fail: false,
    };
    let value: CoreIrValue = Arc::new(1_i32);
    assert_eq!(
        *aval
            .raise_val2(&provider, &[value])
            .unwrap()
            .downcast::<usize>()
            .unwrap(),
        1
    );
    assert_eq!(&*events.lock().unwrap(), &["unflatten", "raise_val"]);

    let failed_events = Arc::new(Mutex::new(Vec::new()));
    let failed_aval = AbstractValueRef::new(RaiseAval {
        events: Arc::clone(&failed_events),
    });
    let failed_provider = OrderedFlatTree {
        events: Arc::clone(&failed_events),
        fail: true,
    };
    assert!(
        failed_aval
            .raise_val2(&failed_provider, &[Arc::new(1_i32)])
            .is_err()
    );
    assert_eq!(&*failed_events.lock().unwrap(), &["unflatten"]);
}

#[test]
fn gensym_macro_forwards_once_to_constructor() {
    let function_constructor = gensym();
    let macro_constructor = jax::gensym!();
    let function_var = function_constructor(AbstractValueRef::new(TestAval { label: "f" }));
    let macro_var = macro_constructor(AbstractValueRef::new(TestAval { label: "m" }));
    assert!(!function_var.is_drop_var());
    assert!(!macro_var.is_drop_var());
}

#[test]
fn mutable_aval_does_not_require_a_python_or_native_runtime() {
    let value: Arc<dyn Any + Send + Sync> = Arc::new(1_u64);
    let aval = TestAval { label: "host" };
    assert_eq!(aval.lower_val(value).unwrap().len(), 1);
}

#[derive(Debug)]
struct IndexedInputEffect {
    index: usize,
}

impl Effect for IndexedInputEffect {
    fn jaxpr_input_atom_effect(&self) -> Option<&dyn JaxprInputEffectClass<Input = usize>> {
        Some(self)
    }

    // Source subclasses inherit value equality on the input.
    fn value_eq(&self, other: &dyn Effect) -> bool {
        (other as &dyn Any)
            .downcast_ref::<Self>()
            .is_some_and(|other| other.index == self.index)
    }

    fn value_hash(&self) -> Option<u64> {
        Some(self.index as u64)
    }
}

impl JaxprInputEffectClass for IndexedInputEffect {
    type Input = usize;

    fn source_class_id(&self) -> std::any::TypeId {
        std::any::TypeId::of::<Self>()
    }

    fn input(&self) -> &Self::Input {
        &self.index
    }

    fn replace_input(&self, input: Self::Input) -> Self {
        Self { index: input }
    }

    fn with_input_var(&self, var: &Var) -> Option<EffectValue> {
        Some(EffectValue::new(ResolvedInputEffect { var: var.clone() }))
    }
}

#[derive(Debug)]
struct ResolvedInputEffect {
    var: Var,
}

impl Effect for ResolvedInputEffect {}

impl JaxprInputEffectClass for ResolvedInputEffect {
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

#[derive(Debug)]
struct PlainEffect;

impl Effect for PlainEffect {}

#[test]
fn resolve_input_effects_keeps_sets_without_indexed_effects() {
    let mut effects = Effects::new();
    effects.insert(PlainEffect);
    let invars = [Atom::Var(Var::new(TestAval { label: "i32[]" }))];

    let resolved = resolve_input_effects(&effects, &invars);

    assert_eq!(resolved.len(), 1);
    assert!(
        resolved
            .iter()
            .next()
            .unwrap()
            .downcast_ref::<PlainEffect>()
            .is_some()
    );
}

#[test]
fn resolve_input_effects_drops_literal_inputs() {
    let literal = Literal::new(
        Arc::new(1_i64),
        AbstractValueRef::new(TestAval { label: "i64[]" }),
    );
    let mut effects = Effects::new();
    effects.insert(IndexedInputEffect { index: 0 });

    let resolved = resolve_input_effects(&effects, &[Atom::Literal(literal)]);

    assert!(resolved.is_empty());
}

#[test]
fn resolve_input_effects_replaces_variable_inputs_with_the_atom() {
    let var = Var::new(TestAval { label: "f32[]" });
    let mut effects = Effects::new();
    effects.insert(IndexedInputEffect { index: 1 });
    let invars = [
        Atom::Literal(Literal::new(
            Arc::new(2_i64),
            AbstractValueRef::new(TestAval { label: "i64[]" }),
        )),
        Atom::Var(var.clone()),
    ];

    let resolved = resolve_input_effects(&effects, &invars);

    assert_eq!(resolved.len(), 1);
    let effect = resolved
        .iter()
        .next()
        .unwrap()
        .downcast_ref::<ResolvedInputEffect>()
        .expect("the resolved effect keeps the source class's atom form");
    assert_eq!(effect.var, var);
}

#[test]
fn resolve_input_effects_mixes_resolved_and_plain_effects() {
    let var = Var::new(TestAval { label: "u8[]" });
    let mut effects = Effects::new();
    effects.insert(IndexedInputEffect { index: 0 });
    effects.insert(PlainEffect);

    let resolved = resolve_input_effects(&effects, &[Atom::Var(var.clone())]);

    assert_eq!(resolved.len(), 2);
    assert!(
        resolved
            .iter()
            .any(|value| value.downcast_ref::<PlainEffect>().is_some())
    );
    let resolved_effect = resolved
        .iter()
        .find_map(|value| value.downcast_ref::<ResolvedInputEffect>())
        .expect("indexed effect was resolved");
    assert_eq!(resolved_effect.var, var);
}

fn as_any(value: &CoreIrValue) -> &dyn Any {
    &**value as &dyn Any
}

struct ContextProvider {
    metadata: Option<Vec<(String, CoreIrValue)>>,
    configs: Vec<CoreIrValue>,
}

impl JaxprEqnContextProvider for ContextProvider {
    fn current_xla_metadata(&self) -> Result<Option<Vec<(String, CoreIrValue)>>, SourceError> {
        Ok(self.metadata.clone())
    }

    fn jaxpr_eqn_ctx_values(&self) -> Result<Vec<CoreIrValue>, SourceError> {
        Ok(self.configs.clone())
    }
}

fn context_provider() -> ContextProvider {
    ContextProvider {
        metadata: Some(vec![
            ("zeta".to_owned(), Arc::new(2_i32)),
            ("alpha".to_owned(), Arc::new(1_i32)),
        ]),
        configs: vec![Arc::new(true)],
    }
}

#[test]
fn jaxpr_eqn_context_sorts_metadata_and_keeps_config_order() {
    let context = JaxprEqnContext::new(&context_provider()).expect("context snapshot");

    let metadata = context.xla_metadata().expect("metadata present");
    assert_eq!(metadata.len(), 2);
    assert_eq!(metadata[0].0, "alpha");
    assert_eq!(metadata[1].0, "zeta");
    assert_eq!(context.configs().len(), 1);
    assert_eq!(
        as_any(&context.configs()[0]).downcast_ref::<bool>(),
        Some(&true)
    );

    let empty = JaxprEqnContext::new(&ContextProvider {
        metadata: None,
        configs: Vec::new(),
    })
    .expect("empty context");
    assert!(empty.xla_metadata().is_none());
    assert!(empty.configs().is_empty());
}

#[test]
fn new_jaxpr_eqn_defaults_source_info_and_resolves_input_effects() {
    let context = JaxprEqnContext::new(&context_provider()).expect("context snapshot");
    let var = Var::new(TestAval { label: "f32[]" });
    let mut effects = Effects::new();
    effects.insert(IndexedInputEffect { index: 0 });

    let eqn = new_jaxpr_eqn(
        vec![Atom::Var(var.clone())],
        vec![var.clone()],
        primitive_ref(&primitive("test_prim")),
        indexmap::IndexMap::new(),
        effects,
        None,
        context,
    );

    let source_info_ref = eqn.source_info();
    let source_info = as_any(&source_info_ref)
        .downcast_ref::<SourceInfo>()
        .expect("default source info");
    assert!(source_info.traceback().is_none());
    assert!(source_info.name_stack().stack().is_empty());

    let context_ref = eqn.ctx();
    let stored_context = as_any(&context_ref)
        .downcast_ref::<JaxprEqnContext>()
        .expect("context stored");
    assert_eq!(stored_context.configs().len(), 1);

    let resolved = eqn.effects();
    assert_eq!(resolved.len(), 1);
    let effect = resolved
        .iter()
        .next()
        .unwrap()
        .downcast_ref::<ResolvedInputEffect>()
        .expect("factory resolved the indexed input effect");
    assert_eq!(effect.var, var);
    assert_eq!(eqn.invars().read().expect("invars").len(), 1);
}

#[test]
fn new_jaxpr_eqn_uses_explicit_source_info() {
    let context = JaxprEqnContext::new(&ContextProvider {
        metadata: None,
        configs: Vec::new(),
    })
    .expect("empty context");
    let var = Var::new(TestAval { label: "i8[]" });

    let eqn = new_jaxpr_eqn(
        vec![Atom::Var(var.clone())],
        vec![var],
        primitive_ref(&primitive("explicit")),
        indexmap::IndexMap::new(),
        Effects::new(),
        Some(SourceInfo::new(None, new_name_stack_with_name("jit"))),
        context,
    );

    let source_info_ref = eqn.source_info();
    let source_info = as_any(&source_info_ref)
        .downcast_ref::<SourceInfo>()
        .expect("explicit source info");
    assert_eq!(source_info.name_stack().stack().len(), 1);
}

#[derive(Debug)]
struct PyNone;

#[derive(Default)]
struct StateProvider {
    metadata: std::cell::RefCell<Option<Vec<(String, CoreIrValue)>>>,
    configs: std::cell::RefCell<Vec<CoreIrValue>>,
}

impl JaxprEqnContextStateProvider for StateProvider {
    fn xla_metadata_local(&self) -> Result<Option<Vec<(String, CoreIrValue)>>, SourceError> {
        Ok(self.metadata.borrow().clone())
    }

    fn set_xla_metadata_local(
        &self,
        value: Option<Vec<(String, CoreIrValue)>>,
    ) -> Result<(), SourceError> {
        *self.metadata.borrow_mut() = value;
        Ok(())
    }

    fn swap_local_jaxpr_eqn_ctx(
        &self,
        values: Vec<CoreIrValue>,
    ) -> Result<Vec<CoreIrValue>, SourceError> {
        Ok(std::mem::replace(&mut *self.configs.borrow_mut(), values))
    }

    fn set_local_jaxpr_eqn_ctx(&self, values: Vec<CoreIrValue>) -> Result<(), SourceError> {
        *self.configs.borrow_mut() = values;
        Ok(())
    }

    fn is_none(&self, value: &CoreIrValue) -> bool {
        as_any(value).downcast_ref::<PyNone>().is_some()
    }
}

fn keyed(entries: &[(&str, CoreIrValue)]) -> Vec<(String, CoreIrValue)> {
    entries
        .iter()
        .map(|(key, value)| ((*key).to_owned(), Arc::clone(value)))
        .collect()
}

#[test]
fn update_xla_metadata_overrides_keys_and_drops_none_values() {
    let previous = keyed(&[("a", Arc::new(1_i32)), ("gone", Arc::new(PyNone))]);
    let incoming = keyed(&[("a", Arc::new(2_i32)), ("b", Arc::new(3_i32))]);

    let merged = update_xla_metadata_with(Some(&previous), &incoming, &|value| {
        as_any(value).downcast_ref::<PyNone>().is_some()
    });

    assert_eq!(merged.len(), 2);
    assert_eq!(merged[0].0, "a");
    assert_eq!(merged[0].1.downcast_ref::<i32>(), Some(&2));
    assert_eq!(merged[1].0, "b");
}

#[test]
fn context_manager_scopes_metadata_and_configs_then_restores_them() {
    let provider = StateProvider::default();
    *provider.metadata.borrow_mut() = Some(keyed(&[("outer", Arc::new(1_i32))]));
    *provider.configs.borrow_mut() = vec![Arc::new("outer-config")];

    let context = JaxprEqnContext::new(&ContextProvider {
        metadata: Some(keyed(&[("inner", Arc::new(2_i32))])),
        configs: vec![Arc::new("inner-config")],
    })
    .expect("context snapshot");

    let mut manager = JaxprEqnContextManager::new(context, &provider);
    manager.enter().expect("enter");
    let merged = provider
        .metadata
        .borrow()
        .clone()
        .expect("metadata installed");
    let names: Vec<&str> = merged.iter().map(|(key, _)| key.as_str()).collect();
    assert_eq!(names, vec!["outer", "inner"]);
    assert_eq!(provider.configs.borrow().len(), 1);
    assert_eq!(
        as_any(&provider.configs.borrow()[0]).downcast_ref::<&str>(),
        Some(&"inner-config")
    );

    manager.exit().expect("exit");
    let restored = provider
        .metadata
        .borrow()
        .clone()
        .expect("metadata restored");
    assert_eq!(restored.len(), 1);
    assert_eq!(restored[0].0, "outer");
    assert_eq!(
        as_any(&provider.configs.borrow()[0]).downcast_ref::<&str>(),
        Some(&"outer-config")
    );
}

#[test]
fn context_manager_leaves_metadata_alone_without_incoming_metadata() {
    let provider = StateProvider::default();
    *provider.metadata.borrow_mut() = Some(keyed(&[("outer", Arc::new(1_i32))]));

    let context = JaxprEqnContext::new(&ContextProvider {
        metadata: None,
        configs: vec![Arc::new("cfg")],
    })
    .expect("context snapshot");

    let mut manager = JaxprEqnContextManager::new(context, &provider);
    manager.enter().expect("enter");
    let current = provider.metadata.borrow().clone().expect("metadata kept");
    assert_eq!(current.len(), 1);
    assert_eq!(current[0].0, "outer");
    manager.exit().expect("exit");
}

#[derive(Debug)]
struct VarInputEffect {
    var: Var,
}

impl Effect for VarInputEffect {
    fn jaxpr_input_effect_var(&self) -> Option<&dyn JaxprInputEffectClass<Input = Var>> {
        Some(self)
    }
}

impl JaxprInputEffectClass for VarInputEffect {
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
        Some(EffectValue::new(VarInputEffect { var: var.clone() }))
    }

    fn with_input_index(&self, index: usize) -> Option<EffectValue> {
        Some(EffectValue::new(IndexedInputEffect { index }))
    }
}

struct NoChecks;

impl JaxprConstructionRuntime for NoChecks {
    fn enable_checks(&self) -> bool {
        false
    }
}

fn jaxpr_with_effects(invars: Vec<Var>, effects: Effects) -> Jaxpr {
    let runtime = NoChecks;
    Jaxpr::new_normal(
        &runtime,
        Vec::new(),
        invars.clone(),
        invars.into_iter().map(Atom::Var).collect(),
        Vec::new(),
        effects,
        Some(DebugInfo::new("jit", "f", None, ResultPaths::Unknown)),
        false,
        None,
    )
    .expect("jaxpr fixture")
}

#[test]
fn positional_effects_rewrites_variable_inputs_and_drops_foreign_ones() {
    let first = Var::new(TestAval { label: "a" });
    let second = Var::new(TestAval { label: "b" });
    let foreign = Var::new(TestAval { label: "c" });
    let mut effects = Effects::new();
    effects.insert(VarInputEffect {
        var: second.clone(),
    });
    effects.insert(VarInputEffect { var: foreign });
    effects.insert(PlainEffect);
    let jaxpr = jaxpr_with_effects(vec![first, second], effects);

    let positional = positional_effects(&jaxpr);

    assert_eq!(positional.len(), 2);
    let indexed = positional
        .iter()
        .find_map(|value| value.downcast_ref::<IndexedInputEffect>())
        .expect("variable input became positional");
    assert_eq!(indexed.index, 1);
    assert!(
        positional
            .iter()
            .any(|value| value.downcast_ref::<PlainEffect>().is_some())
    );
}

#[test]
fn positional_effects_returns_the_set_unchanged_without_variable_inputs() {
    let invar = Var::new(TestAval { label: "a" });
    let mut effects = Effects::new();
    effects.insert(PlainEffect);
    let jaxpr = jaxpr_with_effects(vec![invar], effects);

    let positional = positional_effects(&jaxpr);

    assert_eq!(positional.len(), 1);
    assert!(
        positional
            .iter()
            .any(|value| value.downcast_ref::<PlainEffect>().is_some())
    );
}

#[test]
fn subst_input_effects_maps_known_variables_and_keeps_others() {
    let original = Var::new(TestAval { label: "a" });
    let replacement = Var::new(TestAval { label: "b" });
    let unmapped = Var::new(TestAval { label: "c" });
    let mut effects = Effects::new();
    effects.insert(VarInputEffect {
        var: original.clone(),
    });
    effects.insert(VarInputEffect {
        var: unmapped.clone(),
    });
    effects.insert(PlainEffect);

    let substituted = subst_input_effects(&effects, &|var| {
        (var == &original).then(|| replacement.clone())
    });

    assert_eq!(substituted.len(), 3);
    let variables: Vec<Var> = substituted
        .iter()
        .filter_map(|value| value.downcast_ref::<VarInputEffect>())
        .map(|effect| effect.var.clone())
        .collect();
    assert!(variables.contains(&replacement));
    assert!(variables.contains(&unmapped));
    assert!(!variables.contains(&original));
}

#[test]
fn eqn_effects_composes_positional_and_resolution() {
    let first = Var::new(TestAval { label: "a" });
    let second = Var::new(TestAval { label: "b" });
    let mut effects = Effects::new();
    effects.insert(VarInputEffect {
        var: second.clone(),
    });
    let jaxpr = jaxpr_with_effects(vec![first.clone(), second.clone()], effects);

    let resolved = eqn_effects(
        &jaxpr,
        &[Atom::Var(first.clone()), Atom::Var(second.clone())],
    );

    assert_eq!(resolved.len(), 1);
    let effect = resolved
        .iter()
        .next()
        .unwrap()
        .downcast_ref::<ResolvedInputEffect>()
        .expect("effect resolved to the invar");
    assert_eq!(effect.var, second);
}

#[test]
fn inline_enum_matches_source_values_and_messages() {
    let values = [
        (Inline::JaxEarly, "jax_early", "Inline.JAX_EARLY"),
        (Inline::JaxLate, "jax_late", "Inline.JAX_LATE"),
        (Inline::XlaEarly, "xla_early", "Inline.XLA_EARLY"),
        (Inline::XlaLate, "xla_late", "Inline.XLA_LATE"),
        (Inline::Auto, "auto", "Inline.AUTO"),
    ];
    for (variant, source_value, source_repr) in values {
        assert_eq!(variant.as_str(), source_value);
        assert_eq!(variant.to_string(), source_repr);
        assert_eq!(source_value.parse::<Inline>(), Ok(variant));
    }

    let error = "never".parse::<Inline>().expect_err("unknown value");
    assert_eq!(error.to_string(), "'never' is not a valid Inline");
}

#[test]
fn shift_arg_names_matches_source_boundary_movement() {
    let info = DebugInfo::new(
        "jit",
        "f at t.py:1",
        Some(vec!["a".to_owned(), "b".to_owned()]),
        ResultPaths::Unknown,
    );

    let widened = shift_arg_names(&info, 2);
    assert_eq!(
        widened.arg_names().expect("names").as_ref(),
        &[String::new(), String::new(), "a".to_owned(), "b".to_owned()]
    );

    let narrowed = shift_arg_names(&info, -1);
    assert_eq!(
        narrowed.arg_names().expect("names").as_ref(),
        &["b".to_owned()]
    );

    let over_narrowed = shift_arg_names(&info, -3);
    assert_eq!(
        over_narrowed.arg_names().expect("names").as_ref(),
        &[] as &[String]
    );

    let unchanged = shift_arg_names(&info, 0);
    assert_eq!(unchanged.arg_names(), info.arg_names());

    let without_names = DebugInfo::new("jit", "f at t.py:1", None, ResultPaths::Unknown);
    assert!(shift_arg_names(&without_names, 3).arg_names().is_none());
}

#[test]
fn join_effects_unions_by_source_equality() {
    let mut first = Effects::new();
    first.insert(IndexedInputEffect { index: 0 });
    let mut second = Effects::new();
    second.insert(IndexedInputEffect { index: 0 });
    second.insert(PlainEffect);

    // Value-equal input effects collapse; marker effects keep identity, so two
    // distinct `PlainEffect` objects would stay separate as in the source set.
    let joined = join_effects(&[&first, &second]);
    assert_eq!(joined.len(), 2);

    assert!(join_effects(&[]).is_empty());
}

struct ConstArgsProvider {
    simplified: bool,
}

impl JaxprConstArgsProvider for ConstArgsProvider {
    fn use_simplified_jaxpr_constants(&self) -> bool {
        self.simplified
    }

    fn is_hoistable(&self, value: &CoreIrValue) -> Result<bool, SourceError> {
        // The host-value frontier decides this in production; the test marks
        // 64-bit integers as hoistable arrays and everything else as scalar.
        Ok(as_any(value).downcast_ref::<i64>().is_some())
    }
}

fn jaxpr_with_consts(consts: Vec<CoreIrValue>) -> (Jaxpr, Vec<Var>) {
    let runtime = NoChecks;
    let constvars = consts
        .iter()
        .map(|_| Var::new(TestAval { label: "c" }))
        .collect::<Vec<_>>();
    let jaxpr = Jaxpr::new_normal(
        &runtime,
        constvars.clone(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Effects::new(),
        Some(DebugInfo::new("jit", "f", None, ResultPaths::Unknown)),
        false,
        Some(consts),
    )
    .expect("jaxpr with consts");
    (jaxpr, constvars)
}

#[test]
fn jaxpr_const_args_returns_nothing_when_simplification_is_off() {
    let (jaxpr, _) = jaxpr_with_consts(vec![Arc::new(5_i64)]);
    let provider = ConstArgsProvider { simplified: false };

    assert!(
        jaxpr_const_args(&jaxpr, &provider)
            .expect("scan")
            .is_empty()
    );
}

#[test]
fn jaxpr_const_args_keeps_only_hoistable_constants() {
    let hoistable: CoreIrValue = Arc::new(9_i64);
    let (jaxpr, constvars) = jaxpr_with_consts(vec![hoistable.clone(), Arc::new(2_u8)]);
    let provider = ConstArgsProvider { simplified: true };

    let args = jaxpr_const_args(&jaxpr, &provider).expect("scan");

    assert_eq!(args.len(), 1);
    assert!(Arc::ptr_eq(&args[0].value, &hoistable));
    assert!(args[0].aval.ptr_eq(&constvars[0].aval()));
    assert_eq!(constvars.len(), 2);
}

#[test]
fn eqn_params_const_args_is_empty_without_parameter_jaxprs() {
    let params = JaxprParams::default();

    let args =
        eqn_params_const_args(&params, &ConstArgsProvider { simplified: true }).expect("scan");

    assert!(args.is_empty());
}

struct RecordingEvalProvider {
    checks: bool,
    reject_type: bool,
    ambient_stack: jax::_src::source_info_util::NameStack,
    events: Vec<String>,
    fail_on_prim: Option<&'static str>,
    fail_on_exit: Option<&'static str>,
}

impl RecordingEvalProvider {
    fn new(checks: bool) -> Self {
        Self {
            checks,
            reject_type: false,
            ambient_stack: new_name_stack_with_name("ambient"),
            events: Vec::new(),
            fail_on_prim: None,
            fail_on_exit: None,
        }
    }
}

impl JaxprEvalProvider for RecordingEvalProvider {
    fn enable_checks(&self) -> bool {
        self.checks
    }

    fn typecheck(&self, _aval: &AbstractValueRef, _val: &CoreIrValue) -> Result<bool, CoreIrError> {
        Ok(!self.reject_type)
    }

    fn current_name_stack(&self) -> jax::_src::source_info_util::NameStack {
        self.ambient_stack.clone()
    }

    fn enter_eqn_context(
        &mut self,
        eqn: &jax::_src::core::JaxprEqn,
        source_info: &SourceInfo,
    ) -> Result<(), SourceError> {
        let name = eqn.primitive().name()?;
        let has_tb = source_info.traceback().is_some();
        self.events.push(format!(
            "enter:{name}:{}:tb={has_tb}",
            source_info.name_stack()
        ));
        Ok(())
    }

    fn exit_eqn_context(&mut self, eqn: &jax::_src::core::JaxprEqn) -> Result<(), SourceError> {
        let name = eqn.primitive().name()?;
        self.events.push(format!("exit:{name}"));
        if self.fail_on_exit == Some(name.as_str()) {
            return Err(SourceError::new(
                SourceErrorClass::RuntimeError,
                "eqn context exit failed",
            ));
        }
        Ok(())
    }

    fn bind_primitive(
        &mut self,
        eqn: &jax::_src::core::JaxprEqn,
        args: &[CoreIrValue],
        _bind_params: JaxprParams,
        _source_info: &SourceInfo,
    ) -> Result<EvalOutput, CoreIrError> {
        let name = eqn.primitive().name().expect("prim name");
        if self.fail_on_prim == Some(name.as_str()) {
            return Err(CoreIrError::ValueError {
                message: "boom".to_owned(),
            });
        }
        match name.as_str() {
            "add_const" => {
                let a = *as_any(&args[0]).downcast_ref::<i64>().unwrap();
                let b = *as_any(&args[1]).downcast_ref::<i64>().unwrap();
                Ok(EvalOutput::Single(Arc::new(a + b)))
            }
            "split_pair" => {
                let v = *as_any(&args[0]).downcast_ref::<i64>().unwrap();
                Ok(EvalOutput::Multiple(vec![
                    Arc::new(v * 2),
                    Arc::new(v + 10),
                ]))
            }
            other => Err(CoreIrError::ValueError {
                message: format!("unexpected prim {other}"),
            }),
        }
    }
}

#[test]
fn eval_jaxpr_and_jaxpr_as_fun_preserve_scoping_cleanup_dropvar_and_macros() {
    let runtime = NoChecks;
    let ctx = JaxprEqnContext::new(&context_provider()).expect("ctx");
    let c0 = Var::new(TestAval { label: "i64[]" });
    let x = Var::new(TestAval { label: "i64[]" });
    let mid = Var::new(TestAval { label: "i64[]" });
    let dead = DropVar::new(TestAval { label: "i64[]" }).as_var();
    let out = Var::new(TestAval { label: "i64[]" });

    let lit = Literal::new(
        Arc::new(3_i64),
        AbstractValueRef::new(TestAval { label: "i64[]" }),
    );
    let si = SourceInfo::new(
        Some(Arc::new("tb-token")),
        new_name_stack_with_name("local"),
    );

    let add_prim = primitive("add_const");
    let split_prim = primitive("split_pair");
    split_prim.set_multiple_results(true);

    let e0 = new_jaxpr_eqn(
        vec![Atom::Var(c0.clone()), Atom::Var(x.clone())],
        vec![mid.clone()],
        primitive_ref(&add_prim),
        indexmap::IndexMap::new(),
        Effects::new(),
        Some(si),
        ctx.clone(),
    );
    let e1 = new_jaxpr_eqn(
        vec![Atom::Var(mid)],
        vec![dead, out.clone()],
        primitive_ref(&split_prim),
        indexmap::IndexMap::new(),
        Effects::new(),
        None,
        ctx,
    );
    let jaxpr = Jaxpr::new_normal(
        &runtime,
        vec![c0],
        vec![x],
        vec![Atom::Var(out), Atom::Literal(lit)],
        vec![e0, e1],
        Effects::new(),
        Some(DebugInfo::new("jit", "f", None, ResultPaths::Unknown)),
        false,
        Some(vec![Arc::new(5_i64)]),
    )
    .expect("jaxpr");

    // jaxpr_as_fun forwards attached consts and propagates source info.
    let mut provider = RecordingEvalProvider::new(true);
    let outs = jaxpr_as_fun(&jaxpr, &[Arc::new(7_i64)], &mut provider).expect("eval");
    assert_eq!(outs.len(), 2);
    assert_eq!(
        *as_any(&outs[0]).downcast_ref::<i64>().unwrap(),
        (5 + 7) + 10
    );
    assert_eq!(*as_any(&outs[1]).downcast_ref::<i64>().unwrap(), 3);
    assert_eq!(
        provider.events,
        vec![
            "enter:add_const:ambient/local:tb=true",
            "exit:add_const",
            "enter:split_pair:ambient:tb=false",
            "exit:split_pair",
        ]
    );

    // propagate_source_info = false suppresses traceback while keeping name stack.
    let mut no_tb = RecordingEvalProvider::new(false);
    let macro_outs = jax::macros::_src::core::eval_jaxpr!(
        &jaxpr,
        &[Arc::new(5_i64)],
        &[Arc::new(7_i64)],
        false,
        &mut no_tb,
    )
    .expect("macro eval");
    assert_eq!(*as_any(&macro_outs[0]).downcast_ref::<i64>().unwrap(), 22);
    assert_eq!(no_tb.events[0], "enter:add_const:ambient/local:tb=false");

    let fun_macro_outs = jax::macros::_src::core::jaxpr_as_fun!(
        &jaxpr,
        &[Arc::new(7_i64)],
        &mut RecordingEvalProvider::new(false),
    )
    .expect("jaxpr_as_fun macro");
    assert_eq!(
        *as_any(&fun_macro_outs[0]).downcast_ref::<i64>().unwrap(),
        22
    );

    // Context exit still runs when bind_primitive fails.
    let mut failing = RecordingEvalProvider::new(false);
    failing.fail_on_prim = Some("add_const");
    let err = eval_jaxpr(
        &jaxpr,
        &[Arc::new(5_i64)],
        &[Arc::new(7_i64)],
        true,
        &mut failing,
    )
    .unwrap_err();
    assert_eq!(err.source_class(), Some(SourceErrorClass::ValueError));
    assert_eq!(
        failing.events,
        vec!["enter:add_const:ambient/local:tb=true", "exit:add_const",]
    );

    // A context-manager exit error masks a bind error, just like Python's
    // `with eqn.ctx.manager:` contract.
    let mut exit_failing = RecordingEvalProvider::new(false);
    exit_failing.fail_on_prim = Some("add_const");
    exit_failing.fail_on_exit = Some("add_const");
    let exit_err = eval_jaxpr(
        &jaxpr,
        &[Arc::new(5_i64)],
        &[Arc::new(7_i64)],
        true,
        &mut exit_failing,
    )
    .unwrap_err();
    assert_eq!(exit_err.source_class(), Some(SourceErrorClass::RuntimeError));
    assert!(exit_err.to_string().contains("eqn context exit failed"));

    // enable_checks triggers typecheck failure.
    let mut bad_type = RecordingEvalProvider::new(true);
    bad_type.reject_type = true;
    let type_err = jaxpr_as_fun(&jaxpr, &[Arc::new(7_i64)], &mut bad_type).unwrap_err();
    assert_eq!(
        type_err.source_class(),
        Some(SourceErrorClass::AssertionError)
    );
}
