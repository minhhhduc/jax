use std::cell::Cell;
use std::error::Error;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use num_bigint::BigInt;

use jax::_src::core::{
    CoreError, MemoryKindValue, MemorySpace, MemorySpaceValue, ShapeArgument, ShapeDimensionInput,
    ShapeIndexError, ShapeInputError, ShapeVisitControl, SourceError, SourceErrorClass,
    canonicalize_dim, canonicalize_shape, is_constant_dim, is_dim, is_symbolic_dim,
    mem_kind_to_space, mem_space_to_kind,
};
use jax::_src::effects::{
    DimensionOwner, DimensionOwnerError, DimensionOwnerErrorClass, OwnedDimensionValue, ShapeDim,
};

#[derive(Debug)]
struct StatefulOwner {
    index_calls: AtomicUsize,
}

impl DimensionOwner for StatefulOwner {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn source_index(&self) -> Result<BigInt, DimensionOwnerError> {
        let calls = self.index_calls.fetch_add(1, Ordering::SeqCst);
        if calls == 0 {
            Err(DimensionOwnerError::new(
                DimensionOwnerErrorClass::TypeError,
                "first index probe failed",
            ))
        } else {
            Ok(BigInt::from(7))
        }
    }

    fn symbolic_dimension(&self) -> Result<bool, DimensionOwnerError> {
        Ok(false)
    }

    fn tracer_concrete_state(&self) -> Result<Option<bool>, DimensionOwnerError> {
        Ok(None)
    }

    fn value_eq(&self, other: &dyn DimensionOwner) -> bool {
        other
            .as_any()
            .downcast_ref::<Self>()
            .is_some_and(|other| std::ptr::eq(self, other))
    }

    fn value_hash(&self) -> u64 {
        7
    }

    fn source_repr(&self) -> String {
        "stateful-owner".to_owned()
    }
}

#[derive(Debug)]
struct RaisingSymbolicProbe;

impl ShapeDimensionInput for RaisingSymbolicProbe {
    fn source_index(&self) -> Result<BigInt, ShapeIndexError> {
        Err(ShapeIndexError::type_error("not indexable"))
    }

    fn symbolic_dimension(&self) -> Result<bool, SourceError> {
        Err(SourceError::new(
            SourceErrorClass::AttributeError,
            "dimension_as_value getter failed",
        ))
    }

    fn tracer_concrete_state(&self) -> Result<Option<bool>, SourceError> {
        Ok(None)
    }

    fn as_shape_dim(&self) -> Result<ShapeDim, SourceError> {
        Err(SourceError::new(
            SourceErrorClass::ProviderError,
            "raising probe has no dimension value",
        ))
    }

    fn source_repr(&self) -> String {
        "raising-symbolic-probe".to_owned()
    }
}

#[derive(Debug)]
struct TypeErrorSymbolicProbe;

impl ShapeDimensionInput for TypeErrorSymbolicProbe {
    fn source_index(&self) -> Result<BigInt, ShapeIndexError> {
        Err(ShapeIndexError::type_error("not indexable"))
    }

    fn symbolic_dimension(&self) -> Result<bool, SourceError> {
        Err(SourceError::new(
            SourceErrorClass::TypeError,
            "symbolic probe failed",
        ))
    }

    fn tracer_concrete_state(&self) -> Result<Option<bool>, SourceError> {
        Ok(None)
    }

    fn as_shape_dim(&self) -> Result<ShapeDim, SourceError> {
        Err(SourceError::new(
            SourceErrorClass::ProviderError,
            "no dimension value",
        ))
    }

    fn source_repr(&self) -> String {
        "type-error-symbolic-probe".to_owned()
    }
}

#[derive(Debug)]
struct NonTypeErrorDimension;

impl ShapeDimensionInput for NonTypeErrorDimension {
    fn source_index(&self) -> Result<BigInt, ShapeIndexError> {
        Err(ShapeIndexError::non_type_error(
            SourceErrorClass::ProviderError,
            "provider index failed",
        ))
    }

    fn symbolic_dimension(&self) -> Result<bool, SourceError> {
        Ok(false)
    }

    fn tracer_concrete_state(&self) -> Result<Option<bool>, SourceError> {
        Ok(None)
    }

    fn as_shape_dim(&self) -> Result<ShapeDim, SourceError> {
        Err(SourceError::new(
            SourceErrorClass::ProviderError,
            "provider has no dimension value",
        ))
    }

    fn source_repr(&self) -> String {
        "non-type-error-dimension".to_owned()
    }
}

#[derive(Debug)]
struct AsShapeTypeError;

impl ShapeDimensionInput for AsShapeTypeError {
    fn source_index(&self) -> Result<BigInt, ShapeIndexError> {
        Err(ShapeIndexError::type_error("not indexable"))
    }

    fn symbolic_dimension(&self) -> Result<bool, SourceError> {
        Ok(true)
    }

    fn tracer_concrete_state(&self) -> Result<Option<bool>, SourceError> {
        Ok(None)
    }

    fn as_shape_dim(&self) -> Result<ShapeDim, SourceError> {
        Err(SourceError::new(
            SourceErrorClass::TypeError,
            "symbolic conversion failed",
        ))
    }

    fn source_repr(&self) -> String {
        "as-shape-type-error".to_owned()
    }
}

#[derive(Debug)]
struct WrappedTypeErrorShape {
    visits: Cell<usize>,
}

impl ShapeArgument for WrappedTypeErrorShape {
    fn visit_dimensions(
        &self,
        _visit: &mut dyn FnMut(
            &dyn ShapeDimensionInput,
        ) -> Result<ShapeVisitControl, ShapeInputError>,
    ) -> Result<(), ShapeInputError> {
        let visits = self.visits.get();
        self.visits.set(visits + 1);
        if visits == 0 {
            Err(ShapeInputError::Core(CoreError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                "wrapped shape type error",
            ))))
        } else {
            Ok(())
        }
    }

    fn source_repr(&self) -> String {
        "wrapped-type-error-shape".to_owned()
    }
}

#[derive(Debug)]
struct NonConcreteTracer;

impl ShapeDimensionInput for NonConcreteTracer {
    fn source_index(&self) -> Result<BigInt, ShapeIndexError> {
        Err(ShapeIndexError::TypeError(SourceError::new(
            SourceErrorClass::TracerIntegerConversionError,
            "__index__ called on traced value",
        )))
    }

    fn symbolic_dimension(&self) -> Result<bool, SourceError> {
        Ok(false)
    }

    fn tracer_concrete_state(&self) -> Result<Option<bool>, SourceError> {
        Ok(Some(false))
    }

    fn is_tracer(&self) -> bool {
        true
    }

    fn is_shaped_array(&self) -> bool {
        true
    }

    fn as_shape_dim(&self) -> Result<ShapeDim, SourceError> {
        Err(SourceError::new(
            SourceErrorClass::ProviderError,
            "tracer is not a canonical dimension",
        ))
    }

    fn source_repr(&self) -> String {
        "traced-value".to_owned()
    }

    fn origin_msg(&self) -> Option<String> {
        Some(" origin-message".to_owned())
    }

    fn origin_msg_lookup(&self) -> Result<bool, SourceError> {
        Ok(true)
    }
}

#[derive(Debug)]
struct CursorShape {
    cursor: Cell<usize>,
    visits: Cell<usize>,
    failing_visits: Cell<usize>,
}

impl ShapeArgument for CursorShape {
    fn visit_dimensions(
        &self,
        visit: &mut dyn FnMut(
            &dyn ShapeDimensionInput,
        ) -> Result<ShapeVisitControl, ShapeInputError>,
    ) -> Result<(), ShapeInputError> {
        self.visits.set(self.visits.get() + 1);
        while self.cursor.get() < 2 {
            match self.cursor.get() {
                0 => {
                    let control = visit(&NonConcreteTracer)?;
                    self.cursor.set(1);
                    if control == ShapeVisitControl::Stop {
                        return Ok(());
                    }
                }
                1 => {
                    self.cursor.set(2);
                    self.failing_visits.set(self.failing_visits.get() + 1);
                    visit(&FailingDiagnosticProbe)?;
                }
                _ => unreachable!(),
            }
        }
        Ok(())
    }

    fn source_repr(&self) -> String {
        "cursor-shape".to_owned()
    }
}

#[derive(Debug)]
struct FailingDiagnosticProbe;

impl ShapeDimensionInput for FailingDiagnosticProbe {
    fn source_index(&self) -> Result<BigInt, ShapeIndexError> {
        Err(ShapeIndexError::TypeError(SourceError::new(
            SourceErrorClass::TypeError,
            "must not be visited",
        )))
    }

    fn symbolic_dimension(&self) -> Result<bool, SourceError> {
        Err(SourceError::new(
            SourceErrorClass::ProviderError,
            "diagnostic probe was evaluated",
        ))
    }

    fn tracer_concrete_state(&self) -> Result<Option<bool>, SourceError> {
        Err(SourceError::new(
            SourceErrorClass::ProviderError,
            "diagnostic probe was evaluated",
        ))
    }

    fn as_shape_dim(&self) -> Result<ShapeDim, SourceError> {
        Err(SourceError::new(
            SourceErrorClass::ProviderError,
            "no dimension value",
        ))
    }

    fn source_repr(&self) -> String {
        "failing-diagnostic-probe".to_owned()
    }
}

#[derive(Debug)]
struct FallibleShapedProbe;

impl ShapeDimensionInput for FallibleShapedProbe {
    fn source_index(&self) -> Result<BigInt, ShapeIndexError> {
        Err(ShapeIndexError::type_error("traced index"))
    }

    fn symbolic_dimension(&self) -> Result<bool, SourceError> {
        Ok(false)
    }

    fn tracer_concrete_state(&self) -> Result<Option<bool>, SourceError> {
        Ok(Some(false))
    }

    fn is_tracer(&self) -> bool {
        true
    }

    fn is_shaped_array(&self) -> bool {
        true
    }

    fn shaped_array_state(&self) -> Result<bool, SourceError> {
        Err(SourceError::new(
            SourceErrorClass::ProviderError,
            "typeof failed",
        ))
    }

    fn as_shape_dim(&self) -> Result<ShapeDim, SourceError> {
        Err(SourceError::new(
            SourceErrorClass::ProviderError,
            "not canonical",
        ))
    }

    fn source_repr(&self) -> String {
        "fallible-shaped-probe".to_owned()
    }
}

#[derive(Debug)]
struct NonTracerFalseState;

impl ShapeDimensionInput for NonTracerFalseState {
    fn source_index(&self) -> Result<BigInt, ShapeIndexError> {
        Ok(BigInt::from(5))
    }

    fn symbolic_dimension(&self) -> Result<bool, SourceError> {
        Ok(false)
    }

    fn tracer_concrete_state(&self) -> Result<Option<bool>, SourceError> {
        Ok(Some(false))
    }

    fn as_shape_dim(&self) -> Result<ShapeDim, SourceError> {
        Ok(ShapeDim::Integer(BigInt::from(5)))
    }

    fn source_repr(&self) -> String {
        "non-tracer-false-state".to_owned()
    }
}

#[derive(Debug)]
struct CountingOriginTracer {
    calls: Arc<AtomicUsize>,
}

impl ShapeDimensionInput for CountingOriginTracer {
    fn source_index(&self) -> Result<BigInt, ShapeIndexError> {
        Err(ShapeIndexError::type_error("traced index"))
    }

    fn symbolic_dimension(&self) -> Result<bool, SourceError> {
        Ok(false)
    }

    fn tracer_concrete_state(&self) -> Result<Option<bool>, SourceError> {
        Ok(Some(false))
    }

    fn is_tracer(&self) -> bool {
        true
    }

    fn is_shaped_array(&self) -> bool {
        true
    }

    fn as_shape_dim(&self) -> Result<ShapeDim, SourceError> {
        Err(SourceError::new(
            SourceErrorClass::ProviderError,
            "not canonical",
        ))
    }

    fn source_repr(&self) -> String {
        "counting-origin-tracer".to_owned()
    }

    fn origin_msg_lookup(&self) -> Result<bool, SourceError> {
        Ok(true)
    }

    fn origin_msg_result(&self) -> Result<Option<String>, SourceError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(Some(" counted-origin".to_owned()))
    }
}

#[derive(Debug)]
struct MarkedDimension {
    tracer: bool,
    shaped_array: bool,
    concrete: bool,
    lookup: Result<bool, SourceErrorClass>,
    origin: Result<Option<String>, SourceErrorClass>,
}

impl ShapeDimensionInput for MarkedDimension {
    fn source_index(&self) -> Result<BigInt, ShapeIndexError> {
        Err(ShapeIndexError::TypeError(SourceError::new(
            SourceErrorClass::TracerIntegerConversionError,
            "traced index",
        )))
    }

    fn symbolic_dimension(&self) -> Result<bool, SourceError> {
        Ok(false)
    }

    fn tracer_concrete_state(&self) -> Result<Option<bool>, SourceError> {
        Ok(Some(self.concrete))
    }

    fn is_tracer(&self) -> bool {
        self.tracer
    }

    fn is_shaped_array(&self) -> bool {
        self.shaped_array
    }

    fn as_shape_dim(&self) -> Result<ShapeDim, SourceError> {
        Err(SourceError::new(
            SourceErrorClass::ProviderError,
            "not a canonical dimension",
        ))
    }

    fn source_repr(&self) -> String {
        "marked-dimension".to_owned()
    }

    fn origin_msg_result(&self) -> Result<Option<String>, SourceError> {
        self.origin
            .clone()
            .map_err(|class| SourceError::new(class, "origin lookup failed"))
    }

    fn origin_msg_lookup(&self) -> Result<bool, SourceError> {
        self.lookup
            .map_err(|class| SourceError::new(class, "origin lookup failed"))
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct KindCode(u8);

impl MemoryKindValue for KindCode {
    fn device() -> Self {
        Self(1)
    }

    fn host() -> Self {
        Self(2)
    }
}

#[derive(Debug)]
struct CustomSpace;

impl MemorySpaceValue for CustomSpace {
    type Kind = KindCode;

    fn standard_space(&self) -> Option<MemorySpace> {
        None
    }

    fn has_memory_kind(&self) -> Result<bool, SourceError> {
        Ok(true)
    }

    fn memory_kind(&self) -> Result<Self::Kind, SourceError> {
        Ok(KindCode(9))
    }

    fn source_repr(&self) -> String {
        "custom-space".to_owned()
    }
}

#[derive(Debug)]
struct MissingMemoryKind;

impl MemorySpaceValue for MissingMemoryKind {
    type Kind = KindCode;

    fn standard_space(&self) -> Option<MemorySpace> {
        None
    }

    fn has_memory_kind(&self) -> Result<bool, SourceError> {
        Err(SourceError::new(
            SourceErrorClass::AttributeError,
            "memory_kind is absent",
        ))
    }

    fn memory_kind(&self) -> Result<Self::Kind, SourceError> {
        unreachable!("getter must not run when hasattr fails")
    }

    fn source_repr(&self) -> String {
        "missing-memory-kind".to_owned()
    }
}

#[derive(Debug)]
struct RaisingMemoryKind;

impl MemorySpaceValue for RaisingMemoryKind {
    type Kind = KindCode;

    fn standard_space(&self) -> Option<MemorySpace> {
        None
    }

    fn has_memory_kind(&self) -> Result<bool, SourceError> {
        Ok(true)
    }

    fn memory_kind(&self) -> Result<Self::Kind, SourceError> {
        Err(SourceError::new(
            SourceErrorClass::AttributeError,
            "memory_kind getter failed",
        ))
    }

    fn source_repr(&self) -> String {
        "raising-memory-kind".to_owned()
    }
}

#[test]
fn canonicalize_shape_preserves_original_after_second_index_probe() {
    let owner = Arc::new(StatefulOwner {
        index_calls: AtomicUsize::new(0),
    });
    let dim = OwnedDimensionValue::from_arc(owner.clone());

    let result = canonicalize_dim(&dim, "shape context").unwrap();

    let returned = match &result {
        ShapeDim::Owned(value) => value,
        other => panic!("expected owner-backed dimension, got {other:?}"),
    };
    assert!(returned.ptr_eq(&dim));
    assert!(returned.downcast_ref::<StatefulOwner>().is_some());
    assert_eq!(owner.index_calls.load(Ordering::SeqCst), 2);

    let recanonicalized = canonicalize_dim(&result, "").unwrap();
    assert_eq!(recanonicalized, ShapeDim::Integer(BigInt::from(7)));
    assert_eq!(owner.index_calls.load(Ordering::SeqCst), 3);
}

#[test]
fn symbolic_attribute_probe_is_treated_as_absent_by_is_dim() {
    assert!(!is_dim(&RaisingSymbolicProbe).unwrap());
    let error = canonicalize_dim(&RaisingSymbolicProbe, "").unwrap_err();
    assert_eq!(error.source_class(), Some(SourceErrorClass::TypeError));
}

#[test]
fn symbolic_type_error_is_normalized_at_canonicalize_boundary() {
    let error = canonicalize_dim(&TypeErrorSymbolicProbe, "").unwrap_err();
    assert_eq!(error.source_class(), Some(SourceErrorClass::TypeError));
    assert_eq!(
        error.handler_context_class(),
        Some(SourceErrorClass::TypeError)
    );
}

#[test]
fn wrapped_type_errors_are_normalized_at_public_shape_boundary() {
    let error = canonicalize_shape(
        &WrappedTypeErrorShape {
            visits: Cell::new(0),
        },
        "",
    )
    .unwrap_err();
    assert_eq!(error.source_class(), Some(SourceErrorClass::TypeError));
    assert_eq!(
        error.handler_context_class(),
        Some(SourceErrorClass::TypeError)
    );

    let error = canonicalize_dim(&AsShapeTypeError, "").unwrap_err();
    assert_eq!(error.source_class(), Some(SourceErrorClass::TypeError));
    assert_eq!(
        error.handler_context_class(),
        Some(SourceErrorClass::TypeError)
    );
}

#[test]
fn non_type_error_from_initial_index_probe_propagates() {
    let error = canonicalize_dim(&NonTypeErrorDimension, "").unwrap_err();

    assert_eq!(error.source_class(), Some(SourceErrorClass::ProviderError));
    assert_eq!(error.cause_class(), Some(SourceErrorClass::ProviderError));
}

#[test]
fn invalid_shape_diagnostic_short_circuits_a_consumed_cursor() {
    let shape = CursorShape {
        cursor: Cell::new(0),
        visits: Cell::new(0),
        failing_visits: Cell::new(0),
    };

    let error = canonicalize_shape(&shape, "").unwrap_err();

    assert_eq!(error.source_class(), Some(SourceErrorClass::TypeError));
    // The original pass leaves the failing first item unconsumed after its
    // TypeError. The diagnostic pass consumes that item with Stop, and only
    // the separate full origin pass reaches the remaining failing item.
    assert_eq!(shape.visits.get(), 3);
    assert_eq!(shape.cursor.get(), 2);
    assert_eq!(shape.failing_visits.get(), 1);
}

#[test]
fn constant_dimension_probe_swallowing_is_distinct_from_symbolic_probe() {
    let dim = OwnedDimensionValue::new(StatefulOwner {
        index_calls: AtomicUsize::new(0),
    });

    assert!(!is_constant_dim(&dim).unwrap());
    assert!(!is_symbolic_dim(&dim).unwrap());
}

#[test]
fn constant_probe_requires_source_tracer_marker() {
    assert!(is_constant_dim(&NonTracerFalseState).unwrap());
}

#[test]
fn shaped_array_probe_is_lazy_and_fallible() {
    let error = canonicalize_shape(&vec![FallibleShapedProbe], "").unwrap_err();
    assert_eq!(error.source_class(), Some(SourceErrorClass::ProviderError));
}

#[test]
fn primitive_shape_values_preserve_bool_and_unbounded_integer() {
    let huge: BigInt = BigInt::from(1_u8) << 200;
    let shape = canonicalize_shape(
        &vec![
            ShapeDim::Integer(BigInt::from(1)),
            ShapeDim::Integer(huge.clone()),
        ],
        "",
    )
    .unwrap();

    assert_eq!(shape, vec![ShapeDim::from(1_i32), ShapeDim::from(huge)]);
    assert_eq!(canonicalize_dim(&true, "").unwrap(), ShapeDim::from(1_i32));
}

#[test]
fn memory_kind_mapping_preserves_standard_and_custom_kinds() {
    assert_eq!(mem_kind_to_space(Some("pinned_host")), MemorySpace::Host);
    assert_eq!(mem_kind_to_space(None), MemorySpace::Device);
    assert_eq!(mem_space_to_kind(&MemorySpace::Device).unwrap(), "device");
    assert_eq!(
        mem_space_to_kind(&MemorySpace::Host).unwrap(),
        "pinned_host"
    );
    assert_eq!(mem_space_to_kind(&CustomSpace).unwrap(), KindCode(9));
}

#[test]
fn memory_space_any_reports_source_assertion_class() {
    let error = mem_space_to_kind(&MemorySpace::Any).unwrap_err();

    assert_eq!(error.source_class(), Some(SourceErrorClass::AssertionError));
    assert!(error.to_string().contains("MemorySpace.Any"));
}

#[test]
fn memory_kind_attribute_errors_follow_hasattr_and_getter_boundaries() {
    let missing = mem_space_to_kind(&MissingMemoryKind).unwrap_err();
    assert_eq!(
        missing.source_class(),
        Some(SourceErrorClass::AssertionError)
    );

    let getter = mem_space_to_kind(&RaisingMemoryKind).unwrap_err();
    assert_eq!(
        getter.source_class(),
        Some(SourceErrorClass::AttributeError)
    );
}

#[test]
fn invalid_shape_is_a_plain_type_error_without_explicit_python_cause() {
    let error = canonicalize_shape(&vec![1.5_f64], "called from test").unwrap_err();

    assert_eq!(error.source_class(), Some(SourceErrorClass::TypeError));
    assert!(error.to_string().contains("called from test"));
    assert!(error.source().is_none());
    assert_eq!(
        error.handler_context_class(),
        Some(SourceErrorClass::TypeError)
    );
}

#[test]
fn invalid_shape_uses_python_singleton_tuple_and_scalar_rendering() {
    let error = canonicalize_dim(&1.5_f64, "").unwrap_err();
    assert!(error.to_string().contains("got (1.5,)."));

    let error = canonicalize_shape(&vec![String::from("x")], "").unwrap_err();
    assert!(error.to_string().contains("got ['x']."));

    assert!(
        canonicalize_shape(&vec![1.0_f64], "")
            .unwrap_err()
            .to_string()
            .contains("got [1.0].")
    );
    assert!(
        canonicalize_shape(&vec![-0.0_f64], "")
            .unwrap_err()
            .to_string()
            .contains("got [-0.0].")
    );
    assert!(
        canonicalize_shape(&vec![f64::INFINITY], "")
            .unwrap_err()
            .to_string()
            .contains("got [inf].")
    );
    for (value, expected) in [
        (1.0e20_f64, "got [1e+20]."),
        (1.0e-5_f64, "got [1e-05]."),
        (1.0e-7_f64, "got [1e-07]."),
        (1.2e30_f64, "got [1.2e+30]."),
        (-1.0e-5_f64, "got [-1e-05]."),
    ] {
        assert!(
            canonicalize_shape(&vec![value], "")
                .unwrap_err()
                .to_string()
                .contains(expected)
        );
    }
    assert!(
        canonicalize_shape(&vec![1.0e-5_f32], "")
            .unwrap_err()
            .to_string()
            .contains("got [1e-05].")
    );
}

#[test]
fn invalid_shape_adds_jit_hint_and_tracer_origin_after_type_error() {
    let error = canonicalize_shape(&vec![NonConcreteTracer], "shape context").unwrap_err();

    assert_eq!(error.source_class(), Some(SourceErrorClass::TypeError));
    assert_eq!(
        error.handler_context_class(),
        Some(SourceErrorClass::TracerIntegerConversionError)
    );
    assert!(error.to_string().contains("static_argnums"));
    assert!(error.to_string().contains("origin-message"));
}

#[test]
fn invalid_shape_jit_hint_requires_tracer_shaped_array_and_nonconcrete() {
    for (tracer, shaped_array, concrete) in [
        (false, true, false),
        (true, false, false),
        (true, true, true),
    ] {
        let dimension = MarkedDimension {
            tracer,
            shaped_array,
            concrete,
            lookup: Ok(true),
            origin: Ok(Some(" origin-should-not-be-read".to_owned())),
        };
        let error = canonicalize_shape(&vec![dimension], "").unwrap_err();
        assert!(!error.to_string().contains("static_argnums"));
        assert!(!error.to_string().contains("origin-should-not-be-read"));
    }
}

#[test]
fn origin_attribute_error_is_suppressed_but_real_origin_failure_propagates() {
    let missing = MarkedDimension {
        tracer: true,
        shaped_array: true,
        concrete: false,
        lookup: Err(SourceErrorClass::AttributeError),
        origin: Err(SourceErrorClass::AttributeError),
    };
    let error = canonicalize_shape(&vec![missing], "").unwrap_err();
    assert_eq!(error.source_class(), Some(SourceErrorClass::TypeError));
    assert!(!error.to_string().contains("origin lookup failed"));

    let failing = MarkedDimension {
        tracer: true,
        shaped_array: true,
        concrete: false,
        lookup: Ok(true),
        origin: Err(SourceErrorClass::ProviderError),
    };
    let error = canonicalize_shape(&vec![failing], "").unwrap_err();
    assert_eq!(error.source_class(), Some(SourceErrorClass::ProviderError));

    let call_attribute = MarkedDimension {
        tracer: true,
        shaped_array: true,
        concrete: false,
        lookup: Ok(true),
        origin: Err(SourceErrorClass::AttributeError),
    };
    let error = canonicalize_shape(&vec![call_attribute], "").unwrap_err();
    assert_eq!(error.source_class(), Some(SourceErrorClass::AttributeError));
}

#[test]
fn origin_messages_include_non_shaped_tracers_after_shaped_hint_match() {
    let shaped = MarkedDimension {
        tracer: true,
        shaped_array: true,
        concrete: false,
        lookup: Ok(false),
        origin: Ok(None),
    };
    let other_tracer = MarkedDimension {
        tracer: true,
        shaped_array: false,
        concrete: true,
        lookup: Ok(true),
        origin: Ok(Some(" non-shaped-origin".to_owned())),
    };
    let error = canonicalize_shape(&vec![shaped, other_tracer], "").unwrap_err();
    assert!(error.to_string().contains("static_argnums"));
    assert!(error.to_string().contains("non-shaped-origin"));
}

#[test]
fn origin_hook_is_called_once_after_presence_lookup() {
    let calls = Arc::new(AtomicUsize::new(0));
    let error = canonicalize_shape(
        &vec![CountingOriginTracer {
            calls: calls.clone(),
        }],
        "",
    )
    .unwrap_err();
    assert!(error.to_string().contains("counted-origin"));
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[test]
fn source_error_class_retains_jax_type_error_hierarchy() {
    let error = CoreError::from(SourceError::new(
        SourceErrorClass::TracerIntegerConversionError,
        "traced index",
    ));

    assert!(error.is_type_error());
    assert_eq!(
        error.source_class(),
        Some(SourceErrorClass::TracerIntegerConversionError)
    );
}

#[derive(Debug)]
struct NamedOwner {
    class: &'static str,
    value: u64,
}

impl DimensionOwner for NamedOwner {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn source_index(&self) -> Result<BigInt, DimensionOwnerError> {
        Ok(BigInt::from(self.value))
    }

    fn symbolic_dimension(&self) -> Result<bool, DimensionOwnerError> {
        Ok(false)
    }

    fn tracer_concrete_state(&self) -> Result<Option<bool>, DimensionOwnerError> {
        Ok(None)
    }

    fn class_identity(&self) -> jax::_src::custom_api_util::ClassIdentity {
        jax::_src::custom_api_util::ClassIdentity::Source(self.class)
    }

    fn value_eq(&self, other: &dyn DimensionOwner) -> bool {
        other
            .as_any()
            .downcast_ref::<Self>()
            .is_some_and(|other| self.value == other.value && self.class == other.class)
    }

    fn value_hash(&self) -> u64 {
        self.value
    }

    fn source_repr(&self) -> String {
        "same-display".to_owned()
    }
}

#[test]
fn owner_identity_keeps_class_and_payload_outside_display_projection() {
    let first = OwnedDimensionValue::new(NamedOwner {
        class: "class-a",
        value: 3,
    });
    let equivalent = OwnedDimensionValue::new(NamedOwner {
        class: "class-a",
        value: 3,
    });
    let different_class = OwnedDimensionValue::new(NamedOwner {
        class: "class-b",
        value: 3,
    });
    let different_value = OwnedDimensionValue::new(NamedOwner {
        class: "class-a",
        value: 4,
    });

    assert_eq!(first, equivalent);
    use std::hash::{Hash, Hasher};
    let mut first_hash = std::collections::hash_map::DefaultHasher::new();
    first.hash(&mut first_hash);
    let mut equivalent_hash = std::collections::hash_map::DefaultHasher::new();
    equivalent.hash(&mut equivalent_hash);
    assert_eq!(first_hash.finish(), equivalent_hash.finish());
    assert_ne!(first, different_class);
    assert_ne!(first, different_value);
    assert_eq!(format!("{first:?}"), "same-display");
    assert_eq!(first.downcast_ref::<NamedOwner>().unwrap().value, 3);
}

#[test]
fn core_function_macros_forward_once_to_canonical_functions() {
    let value = 3_i32;
    assert!(!jax::macros::_src::core::is_symbolic_dim!(&value).unwrap());
    assert!(jax::macros::_src::core::is_constant_dim!(&value).unwrap());
    assert!(jax::macros::_src::core::is_dim!(&value).unwrap());
    assert_eq!(
        jax::macros::_src::core::canonicalize_dim!(&value, "").unwrap(),
        ShapeDim::from(3_i32)
    );
    assert_eq!(
        jax::macros::_src::core::canonicalize_shape!(&[value], "").unwrap(),
        vec![ShapeDim::from(3_i32)]
    );
    assert_eq!(
        jax::macros::_src::core::mem_kind_to_space!(Some("pinned_host")),
        MemorySpace::Host
    );
    assert_eq!(
        jax::macros::_src::core::mem_space_to_kind!(&MemorySpace::Device).unwrap(),
        "device"
    );
}

impl fmt::Display for KindCode {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "kind-{}", self.0)
    }
}
