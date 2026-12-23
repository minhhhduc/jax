use jax::_src::core::{GenericEffect, Primitive};
use jax::_src::deprecations::DeprecationState;
use jax::_src::source_info_util::NameStack;
use std::sync::atomic::{AtomicUsize, Ordering};

static FACTORY_CALLS: AtomicUsize = AtomicUsize::new(0);

fn make_false() -> bool {
    FACTORY_CALLS.fetch_add(1, Ordering::SeqCst);
    false
}

#[jax::_src::deprecations::dataclass(init = generated, eq = derive, repr = source_bool)]
struct FactoryState {
    required: bool,
    #[dataclass(default_factory = make_false)]
    generated: bool,
}

#[test]
fn generated_deprecation_dataclass_constructor_default_eq_and_source_repr() {
    let default = DeprecationState::new();
    assert!(!default.accelerated);
    assert_eq!(default, DeprecationState::default());
    assert_eq!(
        format!("{default:?}"),
        "DeprecationState(accelerated=False)"
    );

    let accelerated = DeprecationState::with_all(true);
    assert!(accelerated.accelerated);
    assert_ne!(default, accelerated);
    assert_eq!(
        accelerated.source_repr(),
        "DeprecationState(accelerated=True)"
    );
}

#[test]
fn constructor_bang_forms_share_the_generated_dataclass_core() {
    let direct = DeprecationState::new();
    let root = jax::deprecation_state!();
    let source = jax::macros::_src::deprecations::deprecation_state!(true);
    assert_eq!(direct, root);
    assert_eq!(source, DeprecationState::with_all(true));
}

#[jax::_src::deprecations::dataclass(init = generated, eq = derive)]
struct InitFalseDefaultBeforeRequired {
    #[dataclass(init = false, default = false)]
    hidden: bool,
    required: bool,
}

#[test]
fn generated_init_false_default_before_required_is_not_a_constructor_argument() {
    let value = InitFalseDefaultBeforeRequired::new(true);
    assert!(!value.hidden);
    assert!(value.required);
}
#[test]
fn generated_default_factory_runs_once_after_required_arguments() {
    FACTORY_CALLS.store(0, Ordering::SeqCst);
    let first = FactoryState::new(true);
    assert!(first.required);
    assert!(!first.generated);
    assert_eq!(FACTORY_CALLS.load(Ordering::SeqCst), 1);

    let second = FactoryState::new(false);
    assert!(!second.required);
    assert!(!second.generated);
    assert_eq!(FACTORY_CALLS.load(Ordering::SeqCst), 2);
}

#[test]
fn preserved_frozen_source_classes_keep_their_existing_contracts() {
    let empty = NameStack::new();
    assert_eq!(format!("{empty:?}"), "NameStack(stack=())");

    let primitive = Primitive::new("dataclass-preserve");
    let first = GenericEffect::new(primitive.clone());
    let alias = GenericEffect::new(primitive);
    assert_eq!(first, alias);
    assert!(format!("{first:?}").starts_with("GenericEffect { prim:"));
}
