use std::hash::{Hash, Hasher};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use indexmap::IndexMap;
use jax::_src::core::{
    AbstractValue, AbstractValueRef, CoreIrValue, Jaxpr, JaxprConstructionRuntime, JaxprParams,
    Primitive, PrimitiveProvider, PrimitiveRef, SourceError,
};
use jax::_src::effects::Effects;
use jax::_src::linear_util::{DebugInfo, ResultPaths};

struct Aval;

impl AbstractValue for Aval {
    fn source_repr(&self) -> Result<String, SourceError> {
        Ok("aval".to_owned())
    }
}

struct Runtime;

impl JaxprConstructionRuntime for Runtime {
    fn enable_checks(&self) -> bool {
        false
    }
}

fn high_jaxpr(is_high: bool) -> Jaxpr {
    Jaxpr::new_normal(
        &Runtime,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Effects::new(),
        Some(DebugInfo::new(
            "test",
            "test at file.py:1",
            Some(Vec::new()),
            ResultPaths::known(Vec::<String>::new()),
        )),
        is_high,
        None,
    )
    .unwrap()
}

#[test]
fn primitive_defaults_identity_hash_and_source_repr() {
    let first = Primitive::new("not_alphabetic");
    let alias = first.clone();
    let second = Primitive::new("not_alphabetic");

    assert_eq!(first.name().unwrap(), "not_alphabetic");
    assert_eq!(first.repr(), "not_alphabetic");
    assert_eq!(first.to_string(), "not_alphabetic");
    assert_eq!(format!("{first:?}"), "not_alphabetic");
    assert_eq!(first, alias);
    assert_ne!(first, second);

    let first_hash = hash(&first);
    assert_eq!(first_hash, hash(&alias));
    assert_ne!(first_hash, hash(&second));

    assert!(!first.multiple_results());
    assert!(!first.call_primitive());
    assert!(!first.ref_primitive());
    assert!(!first.skip_canonicalization());
    assert!(!first.ref_allocating());
    assert!(first.is_effectful().is_none());
}

fn hash<T: Hash>(value: &T) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}

#[test]
fn aliases_observe_mutable_source_metadata() {
    let primitive = Primitive::new("old");
    let alias = primitive.clone();
    primitive.set_name("new");
    primitive.set_multiple_results(true);
    primitive.set_call_primitive(true);
    primitive.set_ref_primitive(true);
    primitive.set_skip_canonicalization(true);
    primitive.set_ref_allocating(true);

    assert_eq!(alias.name().unwrap(), "new");
    assert!(alias.multiple_results());
    assert!(alias.call_primitive());
    assert!(alias.ref_primitive());
    assert!(alias.skip_canonicalization());
    assert!(alias.ref_allocating());
}

struct ReentrantDrop {
    primitive: Primitive,
    dropped: Arc<AtomicBool>,
}

impl Drop for ReentrantDrop {
    fn drop(&mut self) {
        self.primitive.set_name("dropped");
        self.dropped.store(true, Ordering::SeqCst);
    }
}

#[test]
fn is_effectful_preserves_none_false_zero_and_opaque_values_and_drops_unlocked() {
    let primitive = Primitive::new("primitive");
    assert!(primitive.is_effectful().is_none());

    primitive.set_is_effectful(Some(Arc::new(false) as CoreIrValue));
    assert_eq!(
        primitive.is_effectful().unwrap().downcast_ref::<bool>(),
        Some(&false)
    );
    primitive.set_is_effectful(Some(Arc::new(0_i32) as CoreIrValue));
    assert_eq!(
        primitive.is_effectful().unwrap().downcast_ref::<i32>(),
        Some(&0)
    );

    let dropped = Arc::new(AtomicBool::new(false));
    primitive.set_is_effectful(Some(Arc::new(ReentrantDrop {
        primitive: primitive.clone(),
        dropped: dropped.clone(),
    }) as CoreIrValue));
    primitive.set_is_effectful(None);
    assert!(dropped.load(Ordering::SeqCst));
    assert!(primitive.is_effectful().is_none());
}

#[test]
fn primitive_ref_conversion_preserves_identity_and_custom_providers_remain_supported() {
    let primitive = Primitive::new("provider");
    let reference = primitive.as_primitive_ref();
    let converted: PrimitiveRef = primitive.clone().into();
    let constructed = PrimitiveRef::new(primitive.clone());
    let recovered = Primitive::from_primitive_ref(&reference).unwrap();

    assert!(reference.same_identity(&converted));
    assert!(reference.same_identity(&constructed));
    assert_eq!(reference, converted);
    assert_eq!(reference.name().unwrap(), "provider");
    assert_eq!(recovered, primitive);

    struct Custom;
    impl PrimitiveProvider for Custom {
        fn name(&self) -> Result<String, SourceError> {
            Ok("custom".to_owned())
        }
    }
    let custom = PrimitiveRef::new(Custom);
    assert_eq!(custom.name().unwrap(), "custom");
    assert!(custom.as_primitive().is_none());
}

#[test]
fn bind_params_alias_and_is_high_scan_direct_ordered_values_only() {
    let primitive = jax::macros::_src::core::primitive!("state");
    let mut values = IndexMap::new();
    values.insert("z_parameter".to_owned(), Arc::new(1_i32) as CoreIrValue);
    values.insert("a_parameter".to_owned(), Arc::new(2_i32) as CoreIrValue);
    let params: JaxprParams = Arc::new(std::sync::RwLock::new(values));
    let forwarded = primitive.get_bind_params(params.clone());
    assert!(Arc::ptr_eq(&params, &forwarded));
    let keys = params.read().unwrap().keys().cloned().collect::<Vec<_>>();
    assert_eq!(keys, ["z_parameter", "a_parameter"]);

    let high = high_jaxpr(true);
    params.write().unwrap().insert(
        "nested".to_owned(),
        Arc::new(vec![high.clone()]) as CoreIrValue,
    );
    assert!(!primitive.is_high(&[AbstractValueRef::new(Aval)], &params));
    params
        .write()
        .unwrap()
        .insert("direct".to_owned(), Arc::new(high) as CoreIrValue);
    assert!(primitive.is_high(&[], &params));
}

#[test]
fn constructor_and_helper_bang_forms_share_the_function_core() {
    let primitive = jax::macros::_src::core::primitive!("macro");
    let params: JaxprParams = Arc::new(std::sync::RwLock::new(IndexMap::new()));
    let reference = jax::macros::_src::core::primitive_ref!(&primitive);
    let forwarded = jax::macros::_src::core::primitive_get_bind_params!(&primitive, params.clone());
    assert!(reference.same_identity(&primitive.as_primitive_ref()));
    assert!(Arc::ptr_eq(&forwarded, &params));
    assert!(!jax::macros::_src::core::primitive_is_high!(
        &primitive,
        &[],
        &params
    ));
}
