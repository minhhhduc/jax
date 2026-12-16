use std::any::TypeId;

use jax::_src::core::{
    AbstractValue, AbstractValueRef, SourceError, SourceErrorClass, escaped_tracer_error,
};
use jax::_src::errors::{
    TracerErrorInfo, concretization_type_error, key_reuse_error, non_concrete_boolean_index_error,
    traced_array_error_repr, tracer_array_conversion_error, tracer_bool_conversion_error,
    tracer_integer_conversion_error, unexpected_tracer_error,
};

const PAGE: &str = "https://docs.jax.dev/en/latest/101/errors.html#jax.errors";

struct FakeTracer {
    error_repr: String,
    origin: String,
    display: String,
}

impl FakeTracer {
    fn new(error_repr: &str, origin: &str, display: &str) -> Self {
        Self {
            error_repr: error_repr.to_owned(),
            origin: origin.to_owned(),
            display: display.to_owned(),
        }
    }
}

impl TracerErrorInfo for FakeTracer {
    fn error_repr(&self) -> Result<String, SourceError> {
        Ok(self.error_repr.clone())
    }

    fn origin_msg(&self) -> String {
        self.origin.clone()
    }

    fn source_repr(&self) -> Result<String, SourceError> {
        Ok(self.display.clone())
    }
}

struct TensorAval {
    shape: Vec<usize>,
}

impl AbstractValue for TensorAval {
    fn concrete_type_id(&self) -> Option<TypeId> {
        Some(TypeId::of::<TensorAval>())
    }

    fn source_repr(&self) -> Result<String, SourceError> {
        let dims: Vec<String> = self.shape.iter().map(ToString::to_string).collect();
        Ok(format!("f64[{}]", dims.join(",")))
    }
}

#[test]
fn concretization_error_matches_source_layout() {
    let tracer = FakeTracer::new("traced array with shape f32[3]", "\norigin line", "tracer");
    let error = concretization_type_error(&tracer, "The truth value of ...\n");
    assert_eq!(error.class(), SourceErrorClass::ConcretizationTypeError);
    assert!(error.class().is_type_error());
    assert_eq!(
        error.message(),
        format!(
            "Abstract tracer value encountered where concrete value is expected: \
             traced array with shape f32[3]\nThe truth value of ...\n\norigin line\n\nSee {PAGE}.ConcretizationTypeError"
        )
    );

    let empty = FakeTracer::new("traced array with shape f32[]", "", "tracer");
    assert_eq!(
        concretization_type_error(&empty, "").message(),
        format!(
            "Abstract tracer value encountered where concrete value is expected: \
             traced array with shape f32[]\n\n\nSee {PAGE}.ConcretizationTypeError"
        )
    );
}

#[test]
fn conversion_errors_use_source_messages_and_classes() {
    let tracer = FakeTracer::new("traced array with shape i32[2,3]", " origin", "<Tracer>");

    let array = tracer_array_conversion_error(&tracer);
    assert_eq!(array.class(), SourceErrorClass::JaxTypeError);
    assert_eq!(
        array.message(),
        format!(
            "The numpy.ndarray conversion method __array__() was called on \
             traced array with shape i32[2,3] origin\nSee {PAGE}.TracerArrayConversionError"
        )
    );

    let integer = tracer_integer_conversion_error(&tracer);
    assert_eq!(
        integer.class(),
        SourceErrorClass::TracerIntegerConversionError
    );
    assert!(integer.class().is_type_error());
    assert_eq!(
        integer.message(),
        format!(
            "The __index__() method was called on traced array with shape i32[2,3] origin\nSee \
             {PAGE}.TracerIntegerConversionError"
        )
    );

    let boolean = tracer_bool_conversion_error(&tracer);
    assert_eq!(boolean.class(), SourceErrorClass::ConcretizationTypeError);
    assert_eq!(
        boolean.message(),
        format!(
            "Attempted boolean conversion of traced array with shape i32[2,3]. origin\nSee \
             {PAGE}.TracerBoolConversionError"
        )
    );

    let index = non_concrete_boolean_index_error(&tracer);
    assert_eq!(index.class(), SourceErrorClass::IndexError);
    assert!(!index.class().is_type_error());
    assert_eq!(
        index.message(),
        format!(
            "Array boolean indices must be concrete; got <Tracer>\n\nSee {PAGE}.NonConcreteBooleanIndexError"
        )
    );
}

#[test]
fn plain_jax_type_errors_carry_the_class_page() {
    let unexpected = unexpected_tracer_error("Encountered an unexpected tracer.");
    assert_eq!(unexpected.class(), SourceErrorClass::UnexpectedTracerError);
    assert_eq!(
        unexpected.message(),
        format!("Encountered an unexpected tracer.\nSee {PAGE}.UnexpectedTracerError")
    );

    let key = key_reuse_error("Previously-consumed key passed to jit-compiled function at index 0");
    assert_eq!(key.class(), SourceErrorClass::JaxTypeError);
    assert_eq!(
        key.message(),
        format!(
            "Previously-consumed key passed to jit-compiled function at index 0\nSee \
             {PAGE}.KeyReuseError"
        )
    );
}

#[test]
fn escaped_tracer_error_reports_the_unexpected_tracer_class() {
    let error = escaped_tracer_error("f32[3]", "DynamicJaxprTracer", None, None);
    assert_eq!(error.class(), SourceErrorClass::UnexpectedTracerError);
    assert!(
        error
            .message()
            .starts_with("Encountered an unexpected tracer.")
    );
    assert!(
        error
            .message()
            .ends_with(&format!("\nSee {PAGE}.UnexpectedTracerError"))
    );
}

#[test]
fn traced_array_error_repr_uses_the_short_aval_form() {
    let aval = AbstractValueRef::new(TensorAval { shape: vec![2, 3] });
    assert_eq!(
        traced_array_error_repr(&aval).unwrap(),
        "traced array with shape f64[2,3]"
    );
}

#[test]
fn jax_index_error_appends_the_error_page() {
    let error = jax::_src::errors::jax_index_error("index 3 is out of bounds");
    assert_eq!(error.class(), SourceErrorClass::JaxIndexError);
    assert!(!error.class().is_type_error());
    assert_eq!(
        error.message(),
        "index 3 is out of bounds\nSee \
         https://docs.jax.dev/en/latest/101/errors.html#jax.errors.JAXIndexError"
    );
}
