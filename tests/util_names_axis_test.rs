use std::any::Any;
use std::cell::RefCell;
use std::sync::Arc;

use num_bigint::BigInt;

use jax::_src::core::{CoreIrValue, SourceError, SourceErrorClass};
use jax::_src::util::{self, CallableMetadataProvider, IndexProtocol};

struct Callable<'a> {
    events: &'a RefCell<Vec<&'static str>>,
    name: Result<Option<CoreIrValue>, SourceError>,
    qualname: Result<Option<CoreIrValue>, SourceError>,
    partial: Result<Option<&'a dyn CallableMetadataProvider>, SourceError>,
}

impl CallableMetadataProvider for Callable<'_> {
    fn callable_attribute(&self, name: &str) -> Result<Option<CoreIrValue>, SourceError> {
        self.events.borrow_mut().push(match name {
            "__name__" => "name",
            "__qualname__" => "qualname",
            _ => "other",
        });
        match name {
            "__name__" => self.name.clone_result(),
            "__qualname__" => self.qualname.clone_result(),
            _ => Ok(None),
        }
    }

    fn partial_func(&self) -> Result<Option<&dyn CallableMetadataProvider>, SourceError> {
        self.events.borrow_mut().push("partial");
        self.partial.clone_result()
    }
}

trait CloneResult<T> {
    fn clone_result(&self) -> Result<T, SourceError>;
}

fn clone_source_error(error: &SourceError) -> SourceError {
    if let Some(cause) = error
        .cause()
        .and_then(|cause| cause.downcast_ref::<SourceError>())
    {
        SourceError::with_cause(
            error.class,
            error.message.clone(),
            clone_source_error(cause),
        )
    } else {
        SourceError::new(error.class, error.message.clone())
    }
}

impl CloneResult<Option<CoreIrValue>> for Result<Option<CoreIrValue>, SourceError> {
    fn clone_result(&self) -> Result<Option<CoreIrValue>, SourceError> {
        match self {
            Ok(value) => Ok(value.as_ref().map(Arc::clone)),
            Err(error) => Err(clone_source_error(error)),
        }
    }
}

impl<'a> CloneResult<Option<&'a dyn CallableMetadataProvider>>
    for Result<Option<&'a dyn CallableMetadataProvider>, SourceError>
{
    fn clone_result(&self) -> Result<Option<&'a dyn CallableMetadataProvider>, SourceError> {
        match self {
            Ok(value) => Ok(*value),
            Err(error) => Err(clone_source_error(error)),
        }
    }
}

fn value<T: Any + Send + Sync>(value: T) -> CoreIrValue {
    Arc::new(value)
}

fn string_value(value: &CoreIrValue) -> &str {
    value.downcast_ref::<String>().expect("string metadata")
}

#[test]
fn fun_name_preserves_non_string_metadata_identity_and_default() {
    let events = RefCell::new(Vec::new());
    let metadata = value(false);
    let callable = Callable {
        events: &events,
        name: Ok(Some(Arc::clone(&metadata))),
        qualname: Ok(None),
        partial: Ok(None),
    };

    let result = util::fun_name(&callable, "custom").unwrap();
    assert!(Arc::ptr_eq(&result, &metadata));
    assert_eq!(&*events.borrow(), &["name"]);

    let unnamed = Callable {
        events: &events,
        name: Ok(None),
        qualname: Ok(None),
        partial: Ok(None),
    };
    let result = util::fun_name(&unnamed, "custom").unwrap();
    assert_eq!(string_value(&result), "custom");
}

#[test]
fn fun_name_partial_fallback_resets_custom_default_and_preserves_order() {
    let events = RefCell::new(Vec::new());
    let inner = Callable {
        events: &events,
        name: Ok(None),
        qualname: Ok(None),
        partial: Ok(None),
    };
    let outer = Callable {
        events: &events,
        name: Ok(None),
        qualname: Ok(None),
        partial: Ok(Some(&inner)),
    };

    let result = util::fun_name(&outer, "custom").unwrap();
    assert_eq!(string_value(&result), "<unnamed function>");
    assert_eq!(&*events.borrow(), &["name", "partial", "name", "partial"]);
}

#[test]
fn fun_qual_name_checks_qualname_before_partial_then_falls_back_to_name() {
    let events = RefCell::new(Vec::new());
    let qualname = value("qualified".to_owned());
    let callable = Callable {
        events: &events,
        name: Ok(Some(value("short".to_owned()))),
        qualname: Ok(Some(Arc::clone(&qualname))),
        partial: Ok(None),
    };
    let result = util::fun_qual_name(&callable).unwrap();
    assert!(Arc::ptr_eq(&result, &qualname));
    assert_eq!(&*events.borrow(), &["qualname"]);

    events.borrow_mut().clear();
    let result = util::fun_qual_name(&Callable {
        events: &events,
        name: Ok(Some(value("short".to_owned()))),
        qualname: Ok(None),
        partial: Ok(None),
    })
    .unwrap();
    assert_eq!(string_value(&result), "short");
    assert_eq!(&*events.borrow(), &["qualname", "partial", "name"]);
}

#[test]
fn name_getter_suppresses_only_attribute_error_and_keeps_other_errors() {
    let events = RefCell::new(Vec::new());
    let callable = Callable {
        events: &events,
        name: Err(SourceError::with_cause(
            SourceErrorClass::ProviderError,
            "name failed",
            SourceError::new(SourceErrorClass::KeyError, "cause"),
        )),
        qualname: Ok(None),
        partial: Ok(None),
    };
    let error = util::fun_name(&callable, "custom").unwrap_err();
    assert_eq!(error.class, SourceErrorClass::ProviderError);
    assert_eq!(error.message, "name failed");
    assert_eq!(error.cause().unwrap().to_string(), "cause");
    assert_eq!(&*events.borrow(), &["name"]);

    let callable = Callable {
        events: &events,
        name: Err(SourceError::new(
            SourceErrorClass::AttributeError,
            "missing",
        )),
        qualname: Ok(None),
        partial: Ok(None),
    };
    let result = util::fun_name(&callable, "custom").unwrap();
    assert_eq!(string_value(&result), "custom");
}

struct Axis {
    result: Result<BigInt, SourceError>,
    calls: RefCell<usize>,
}

impl IndexProtocol for Axis {
    fn source_index(&self) -> Result<BigInt, SourceError> {
        *self.calls.borrow_mut() += 1;
        match &self.result {
            Ok(value) => Ok(value.clone()),
            Err(error) => Err(SourceError::new(error.class, error.message.clone())),
        }
    }
}

#[test]
fn maybe_named_axis_indexes_once_and_preserves_exact_bigint() {
    let axis = Axis {
        result: Ok(BigInt::from(1_u8) << 160),
        calls: RefCell::new(0),
    };
    let result = util::maybe_named_axis(&axis, Ok::<BigInt, SourceError>, |_| {
        panic!("named callback must not run")
    })
    .unwrap();
    assert_eq!(result, BigInt::from(1_u8) << 160);
    assert_eq!(*axis.calls.borrow(), 1);
}

#[test]
fn maybe_named_axis_routes_only_type_error_and_keeps_callback_errors() {
    let axis = Axis {
        result: Err(SourceError::new(
            SourceErrorClass::TypeError,
            "not positional",
        )),
        calls: RefCell::new(0),
    };
    let result = util::maybe_named_axis(
        &axis,
        |_| panic!("positional callback must not run"),
        |_| {
            Err::<BigInt, SourceError>(SourceError::new(
                SourceErrorClass::ProviderError,
                "named failed",
            ))
        },
    )
    .unwrap_err();
    assert_eq!(result.class, SourceErrorClass::ProviderError);
    assert_eq!(result.message, "named failed");
    assert_eq!(*axis.calls.borrow(), 1);

    let axis = Axis {
        result: Err(SourceError::new(SourceErrorClass::ValueError, "bad index")),
        calls: RefCell::new(0),
    };
    let result = util::maybe_named_axis(
        &axis,
        |_| -> Result<BigInt, SourceError> { panic!("positional callback must not run") },
        |_| -> Result<BigInt, SourceError> { panic!("named callback must not run") },
    )
    .unwrap_err();
    assert_eq!(result.class, SourceErrorClass::ValueError);
    assert_eq!(result.message, "bad index");
}

#[test]
fn utility_macros_forward_names_and_axis_once() {
    let events = RefCell::new(Vec::new());
    let callable = Callable {
        events: &events,
        name: Ok(Some(value("macro-name".to_owned()))),
        qualname: Ok(None),
        partial: Ok(None),
    };
    let name = jax::macros::_src::util::fun_name!(&callable).unwrap();
    assert_eq!(string_value(&name), "macro-name");

    let axis = Axis {
        result: Ok(BigInt::from(7_i8)),
        calls: RefCell::new(0),
    };
    let result =
        jax::macros::_src::util::maybe_named_axis!(&axis, Ok::<BigInt, SourceError>, |_| panic!(
            "named callback must not run"
        ),)
        .unwrap();
    assert_eq!(result, BigInt::from(7_i8));
    assert_eq!(*axis.calls.borrow(), 1);
}
