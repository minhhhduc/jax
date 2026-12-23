use std::any::{Any, TypeId};
use std::collections::hash_map::DefaultHasher;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex};

use num_bigint::BigInt;

use jax::_src::core::{SourceError, SourceErrorClass};
use jax::_src::effects::{
    Effect, EffectTypeSet, EffectValue, Effects, ErrorEffect, JaxprInputEffect,
    JaxprInputEffectAdapter, JaxprInputEffectClass, ShapeComparisonProvider, ShapeDim, ShapeDtype,
    SourceCompareError, control_flow_allowed_effects, lowerable_effects, no_effects, source_sort,
    source_sort_with,
};

fn hash_of<T: Hash>(value: &T) -> u64 {
    let mut hasher = DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}

struct DisplayCounter {
    output: &'static str,
    event: &'static str,
    log: Arc<Mutex<Vec<&'static str>>>,
}

impl fmt::Debug for DisplayCounter {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.output)
    }
}

impl fmt::Display for DisplayCounter {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.log.lock().unwrap().push(self.event);
        formatter.write_str(self.output)
    }
}

impl PartialEq for DisplayCounter {
    fn eq(&self, other: &Self) -> bool {
        self.output == other.output
    }
}

impl Eq for DisplayCounter {}

impl Hash for DisplayCounter {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.output.hash(state);
    }
}

struct RecordingShapeProvider {
    log: Arc<Mutex<Vec<&'static str>>>,
}

impl ShapeComparisonProvider for RecordingShapeProvider {
    fn compare_shape(
        &self,
        left: &[ShapeDim],
        right: &[ShapeDim],
    ) -> Result<std::cmp::Ordering, SourceCompareError> {
        self.log.lock().unwrap().push("shape-compare");
        Ok(if left == right {
            std::cmp::Ordering::Equal
        } else {
            std::cmp::Ordering::Less
        })
    }
}

fn counted_shape_dtype(
    dimension: i32,
    dtype_output: &'static str,
    dtype_event: &'static str,
    log: &Arc<Mutex<Vec<&'static str>>>,
) -> ShapeDtype {
    ShapeDtype {
        shape: vec![dimension.into()],
        dtype: jax::_src::effects::DtypeValue::new(DisplayCounter {
            output: dtype_output,
            event: dtype_event,
            log: Arc::clone(log),
        }),
    }
}

#[derive(Debug)]
struct UnitEffect;

impl Effect for UnitEffect {}

#[test]
fn base_effects_keep_object_identity_instead_of_unit_value_equality() {
    let first = EffectValue::new(UnitEffect);
    let second = EffectValue::new(UnitEffect);

    assert_ne!(first, second);
    assert_eq!(first, first.clone());
    assert_ne!(hash_of(&first), hash_of(&second));
}

#[test]
fn error_effects_are_value_objects_and_use_source_ordering_key() {
    let shape = ShapeDtype::new(vec![2, 3], "f32");
    let first = ErrorEffect::new("A", [shape.clone()]);
    let same = ErrorEffect::new("A", [shape]);
    let later_dtype = ErrorEffect::new("A", [ShapeDtype::new(vec![2, 3], "f64")]);

    assert_eq!(first, same);
    assert_eq!(hash_of(&first), hash_of(&same));
    assert!(first.source_lt(&later_dtype).unwrap());
}

#[derive(Debug, Eq, Hash, PartialEq)]
struct FirstErrorType;

impl std::fmt::Display for FirstErrorType {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("same-display")
    }
}

#[derive(Debug, Eq, Hash, PartialEq)]
struct SecondErrorType;

impl std::fmt::Display for SecondErrorType {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("same-display")
    }
}

#[test]
fn error_effect_equality_retains_typed_error_identity_beyond_ordering_display() {
    let first = ErrorEffect::new(FirstErrorType, std::iter::empty::<ShapeDtype>());
    let second = ErrorEffect::new(SecondErrorType, std::iter::empty::<ShapeDtype>());

    assert_ne!(first, second);
    assert_eq!(
        first.source_cmp(&second).unwrap(),
        std::cmp::Ordering::Equal
    );
    assert!(!first.source_lt(&second).unwrap());
    assert!(first.source_gt(&second).unwrap());
}

#[test]
fn source_projection_displays_left_then_right_before_error_comparison() {
    let log = Arc::new(Mutex::new(Vec::new()));
    let first = ErrorEffect::new(
        DisplayCounter {
            output: "left-error",
            event: "left-error",
            log: Arc::clone(&log),
        },
        [
            counted_shape_dtype(1, "f32", "left-dtype-1", &log),
            counted_shape_dtype(2, "f64", "left-dtype-2", &log),
        ],
    );
    let second = ErrorEffect::new(
        DisplayCounter {
            output: "right-error",
            event: "right-error",
            log: Arc::clone(&log),
        },
        [counted_shape_dtype(1, "f32", "right-dtype", &log)],
    );

    assert_eq!(first.source_cmp(&second).unwrap(), std::cmp::Ordering::Less);
    assert_eq!(
        *log.lock().unwrap(),
        vec![
            "left-error",
            "left-dtype-1",
            "left-dtype-2",
            "right-error",
            "right-dtype",
        ]
    );
}

#[test]
fn source_projection_completes_dtype_displays_before_shape_comparison() {
    let log = Arc::new(Mutex::new(Vec::new()));
    let first = ErrorEffect::new(
        DisplayCounter {
            output: "same-error",
            event: "left-error",
            log: Arc::clone(&log),
        },
        [counted_shape_dtype(1, "f32", "left-dtype", &log)],
    );
    let second = ErrorEffect::new(
        DisplayCounter {
            output: "same-error",
            event: "right-error",
            log: Arc::clone(&log),
        },
        [counted_shape_dtype(2, "f32", "right-dtype", &log)],
    );
    let provider = RecordingShapeProvider {
        log: Arc::clone(&log),
    };

    assert_eq!(
        first.source_cmp_with(&second, &provider).unwrap(),
        std::cmp::Ordering::Less
    );
    assert_eq!(
        *log.lock().unwrap(),
        vec![
            "left-error",
            "left-dtype",
            "right-error",
            "right-dtype",
            "shape-compare",
        ]
    );
}

struct FallibleProjectionProvider {
    events: Arc<Mutex<Vec<&'static str>>>,
    fail_at: Option<usize>,
    failure: Arc<SourceError>,
}

impl FallibleProjectionProvider {
    fn project(&self, kind: &'static str) -> Result<String, SourceCompareError> {
        let mut events = self.events.lock().unwrap();
        let index = events.len();
        let label = match index {
            0 => "left-error",
            1 => "left-dtype",
            2 => "right-error",
            3 => "right-dtype",
            _ => kind,
        };
        events.push(label);
        if self.fail_at == Some(index) {
            return Err(SourceCompareError::Source(Arc::clone(&self.failure)));
        }
        Ok("same".to_owned())
    }
}

impl ShapeComparisonProvider for FallibleProjectionProvider {
    fn error_type_display(
        &self,
        _value: &jax::_src::effects::ErrorType,
    ) -> Result<String, SourceCompareError> {
        self.project("error")
    }

    fn dtype_display(
        &self,
        _value: &jax::_src::effects::DtypeValue,
    ) -> Result<String, SourceCompareError> {
        self.project("dtype")
    }

    fn compare_shape(
        &self,
        _left: &[ShapeDim],
        _right: &[ShapeDim],
    ) -> Result<std::cmp::Ordering, SourceCompareError> {
        self.events.lock().unwrap().push("shape-compare");
        Ok(std::cmp::Ordering::Equal)
    }
}

#[test]
fn fallible_projection_preserves_source_error_and_stops_at_each_stage() {
    let first = ErrorEffect::new("ignored", [ShapeDtype::new([1], "ignored")]);
    let second = ErrorEffect::new("ignored", [ShapeDtype::new([1], "ignored")]);
    let expected_prefixes = [
        vec!["left-error"],
        vec!["left-error", "left-dtype"],
        vec!["left-error", "left-dtype", "right-error"],
        vec!["left-error", "left-dtype", "right-error", "right-dtype"],
    ];

    for (fail_at, expected) in expected_prefixes.into_iter().enumerate() {
        let events = Arc::new(Mutex::new(Vec::new()));
        let failure = Arc::new(SourceError::with_cause(
            SourceErrorClass::ProviderError,
            "display failed",
            std::io::Error::other("display cause"),
        ));
        let provider = FallibleProjectionProvider {
            events: Arc::clone(&events),
            fail_at: Some(fail_at),
            failure: Arc::clone(&failure),
        };
        let error = first.source_cmp_with(&second, &provider).unwrap_err();
        match &error {
            SourceCompareError::Source(actual) => {
                assert!(Arc::ptr_eq(actual, &failure));
            }
            other => panic!("unexpected comparison error: {other:?}"),
        }
        assert_eq!(error.source_class(), Some(SourceErrorClass::ProviderError));
        assert!(error.cause().is_some());
        assert_eq!(*events.lock().unwrap(), expected);
    }
}

#[test]
fn fallible_projection_success_keeps_full_projection_before_shape_compare() {
    let first = ErrorEffect::new("ignored", [ShapeDtype::new([1], "ignored")]);
    let second = ErrorEffect::new("ignored", [ShapeDtype::new([1], "ignored")]);
    let events = Arc::new(Mutex::new(Vec::new()));
    let provider = FallibleProjectionProvider {
        events: Arc::clone(&events),
        fail_at: None,
        failure: Arc::new(SourceError::new(SourceErrorClass::ProviderError, "unused")),
    };

    assert_eq!(
        first.source_cmp_with(&second, &provider).unwrap(),
        std::cmp::Ordering::Equal
    );
    assert_eq!(
        *events.lock().unwrap(),
        vec![
            "left-error",
            "left-dtype",
            "right-error",
            "right-dtype",
            "shape-compare",
        ]
    );
}

#[test]
fn shape_metadata_accepts_large_and_symbolic_dimensions() {
    let shape = ShapeDtype::new(
        [
            BigInt::parse_bytes(b"100000000000000000000000000000000000", 10).unwrap(),
            BigInt::from(2_u8),
        ],
        "f32",
    );
    let symbolic = ShapeDtype::new(["batch", "features"], "f32");

    assert_eq!(shape.shape.len(), 2);
    assert_eq!(symbolic.shape[0], "batch".into());
}

#[test]
fn symbolic_shape_ordering_stays_provider_active_instead_of_lexical() {
    let first = ErrorEffect::new("ShapeError", [ShapeDtype::new(["batch"], "f32")]);
    let second = ErrorEffect::new("ShapeError", [ShapeDtype::new(["features"], "f32")]);

    assert!(first.source_cmp(&second).is_err());
}

struct ReverseSymbolProvider;

impl ShapeComparisonProvider for ReverseSymbolProvider {
    fn compare_shape(
        &self,
        left: &[ShapeDim],
        right: &[ShapeDim],
    ) -> Result<std::cmp::Ordering, SourceCompareError> {
        Ok(format!("{left:?}").cmp(&format!("{right:?}")).reverse())
    }
}

#[test]
fn symbolic_shape_ordering_can_be_supplied_by_the_owner() {
    let first = ErrorEffect::new("ShapeError", [ShapeDtype::new(["batch"], "f32")]);
    let second = ErrorEffect::new("ShapeError", [ShapeDtype::new(["features"], "f32")]);

    assert!(
        first
            .source_cmp_with(&second, &ReverseSymbolProvider)
            .is_ok()
    );
}

#[test]
fn source_sort_with_uses_owner_order_and_keeps_equal_source_ties_stable() {
    let first = ErrorEffect::new("ShapeError", [ShapeDtype::new(["batch"], "f32")]);
    let second = ErrorEffect::new("ShapeError", [ShapeDtype::new(["features"], "f32")]);
    let mut ordered = vec![first.clone(), second.clone()];
    source_sort_with(&mut ordered, &ReverseSymbolProvider).unwrap();
    assert_eq!(ordered, vec![second, first]);

    let mut ties = vec![
        ErrorEffect::new(FirstErrorType, std::iter::empty::<ShapeDtype>()),
        ErrorEffect::new(SecondErrorType, std::iter::empty::<ShapeDtype>()),
    ];
    source_sort(&mut ties).unwrap();
    assert_eq!(ties[0].error_type.display(), "same-display");
    assert_ne!(ties[0], ties[1]);
}

struct FailingShapeProvider;

impl ShapeComparisonProvider for FailingShapeProvider {
    fn compare_shape(
        &self,
        _left: &[ShapeDim],
        _right: &[ShapeDim],
    ) -> Result<std::cmp::Ordering, SourceCompareError> {
        Err(SourceCompareError::SymbolicShapeComparisonUnavailable)
    }
}

#[test]
fn source_sort_with_propagates_provider_errors_without_panicking() {
    let mut effects = vec![
        ErrorEffect::new("ShapeError", [ShapeDtype::new(["batch"], "f32")]),
        ErrorEffect::new("ShapeError", [ShapeDtype::new(["features"], "f32")]),
    ];

    assert!(source_sort_with(&mut effects, &FailingShapeProvider).is_err());
}

struct StatefulShapeProvider {
    calls: std::cell::Cell<usize>,
}

impl ShapeComparisonProvider for StatefulShapeProvider {
    fn compare_shape(
        &self,
        _left: &[ShapeDim],
        _right: &[ShapeDim],
    ) -> Result<std::cmp::Ordering, SourceCompareError> {
        let call = self.calls.get();
        self.calls.set(call + 1);
        if call == 0 {
            Ok(std::cmp::Ordering::Greater)
        } else {
            Err(SourceCompareError::SymbolicShapeComparisonUnavailable)
        }
    }
}

fn effect_fingerprints(effects: &[ErrorEffect]) -> Vec<String> {
    let mut fingerprints = effects
        .iter()
        .map(|effect| format!("{effect:?}"))
        .collect::<Vec<_>>();
    fingerprints.sort();
    fingerprints
}

#[test]
fn stateful_provider_error_after_swap_returns_err_and_preserves_effect_multiset() {
    let mut effects = vec![
        ErrorEffect::new("ShapeError", [ShapeDtype::new(["first"], "f32")]),
        ErrorEffect::new("ShapeError", [ShapeDtype::new(["second"], "f32")]),
        ErrorEffect::new("ShapeError", [ShapeDtype::new(["third"], "f32")]),
    ];
    let before = effect_fingerprints(&effects);
    let provider = StatefulShapeProvider {
        calls: std::cell::Cell::new(0),
    };

    let result = source_sort_with(&mut effects, &provider);

    assert!(result.is_err());
    assert_eq!(provider.calls.get(), 2);
    assert_eq!(effect_fingerprints(&effects), before);
}

#[test]
fn jaxpr_input_effect_replaces_input_without_changing_concrete_class() {
    let effect = JaxprInputEffect::new(3_usize);
    let replaced = effect.replace(7_usize);

    assert_eq!(effect.input, 3);
    assert_eq!(replaced, JaxprInputEffect::new(7));
    assert_eq!(format!("{replaced:?}"), "JaxprInputEffect(7)");
}

#[derive(Debug)]
struct DerivedInputEffect {
    input: usize,
}

impl Effect for DerivedInputEffect {
    fn value_eq(&self, other: &dyn Effect) -> bool {
        let other = other as &dyn Any;
        other.downcast_ref::<Self>().map_or_else(
            || {
                other
                    .downcast_ref::<JaxprInputEffect<usize>>()
                    .is_some_and(|other| self.input == other.input)
            },
            |other| self.input == other.input,
        )
    }

    fn value_hash(&self) -> Option<u64> {
        Some(hash_of(&self.input))
    }

    fn is_instance_of(&self, effect_type: TypeId) -> bool {
        effect_type == TypeId::of::<Self>()
            || effect_type == TypeId::of::<JaxprInputEffect<usize>>()
    }
}

#[test]
fn derived_input_effects_preserve_subclass_membership_and_safe_hashing() {
    let registry = EffectTypeSet::new();
    registry.add_type::<JaxprInputEffect<usize>>();

    let base = EffectValue::new(JaxprInputEffect::new(5_usize));
    let derived = EffectValue::new(DerivedInputEffect { input: 5 });

    assert!(registry.contains(&derived));
    assert_eq!(base, derived);
    assert_eq!(hash_of(&base), hash_of(&derived));
    assert_ne!(base.source_hash(), derived.source_hash());
}

#[test]
fn effects_use_source_hash_buckets_without_collapsing_cross_class_values() {
    let base = EffectValue::new(JaxprInputEffect::new(5_usize));
    let derived = EffectValue::new(DerivedInputEffect { input: 5 });
    assert!(base.source_eq(&derived));

    let mut effects = Effects::new();
    assert!(effects.insert(base.clone()));
    assert!(effects.insert(derived.clone()));
    assert_eq!(effects.len(), 2);
    assert!(effects.contains(base));
    assert!(effects.contains(derived));
}

#[test]
fn input_effect_adapter_replace_preserves_source_class_identity() {
    struct Read;
    struct Write;
    let read = JaxprInputEffectAdapter::<usize>::new::<Read>(3);
    let replaced = read.replace(8);
    let write = JaxprInputEffectAdapter::<usize>::new::<Write>(8);

    assert_eq!(replaced.source_class_id(), read.source_class_id());
    assert_ne!(replaced.source_class_id(), write.source_class_id());
}

static REENTRANT_REGISTRY: EffectTypeSet = EffectTypeSet::new();

#[derive(Debug)]
struct ReentrantEffect;

impl Effect for ReentrantEffect {
    fn is_instance_of(&self, effect_type: TypeId) -> bool {
        REENTRANT_REGISTRY.add_type::<UnitEffect>();
        effect_type == TypeId::of::<ReentrantEffect>()
    }
}

#[test]
fn registry_snapshots_type_ids_before_is_instance_callbacks() {
    REENTRANT_REGISTRY.add_type::<ReentrantEffect>();
    assert!(REENTRANT_REGISTRY.contains(&ReentrantEffect));
    assert!(REENTRANT_REGISTRY.contains(&UnitEffect));
}

#[derive(Debug)]
struct ParentEffect;

impl Effect for ParentEffect {}

#[derive(Debug)]
struct ChildEffect;

impl Effect for ChildEffect {
    fn is_instance_of(&self, effect_type: TypeId) -> bool {
        effect_type == TypeId::of::<Self>() || effect_type == TypeId::of::<ParentEffect>()
    }
}

#[test]
fn effect_type_set_filters_derived_values_with_isinstance_semantics() {
    let registry = EffectTypeSet::new();
    registry.add_type::<ParentEffect>();

    let child = EffectValue::new(ChildEffect);
    let unrelated = EffectValue::new(UnitEffect);
    let included = registry.filter_in([child.clone(), unrelated.clone()]);
    let excluded = registry.filter_not_in([child.clone(), unrelated]);

    assert_eq!(included, vec![child]);
    assert_eq!(excluded.len(), 1);
}

#[test]
fn default_error_registrations_and_empty_effects_match_source_globals() {
    let error = ErrorEffect::new("DivisionByZero", std::iter::empty::<ShapeDtype>());

    assert!(no_effects.is_empty());
    assert!(lowerable_effects.contains(&error));
    assert!(control_flow_allowed_effects.contains(&error));
}
