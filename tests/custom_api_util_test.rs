use std::error::Error;
use std::fmt;
use std::ptr;

// Keep an explicit alias so proc_macro_crate's package-name lookup is tested
// against a renamed dependency path rather than relying on the library target
// name (`jax`).
extern crate jax as rust_jax;

use jax::_src::custom_api_util::{
    self, AttributeLookup, AttributeLookupError, ClassIdentity, ClassToken, WrappedFunction,
};

#[derive(Debug, PartialEq, Eq)]
struct SourceCause;

impl fmt::Display for SourceCause {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("source-cause")
    }
}

impl Error for SourceCause {}

#[derive(Debug, PartialEq, Eq)]
struct ProviderError {
    name: String,
    source: SourceCause,
}

impl fmt::Display for ProviderError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "provider failed for {}", self.name)
    }
}

impl Error for ProviderError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        Some(&self.source)
    }
}

#[derive(Debug, PartialEq, Eq)]
struct BoundMethod(&'static str);

struct StoredFunction {
    defjvp: BoundMethod,
    ordinary: BoundMethod,
}

impl AttributeLookup for StoredFunction {
    type Attribute<'a> = &'a BoundMethod;
    type Error = ProviderError;

    fn lookup_attribute<'a>(&'a self, name: &str) -> Result<Self::Attribute<'a>, Self::Error> {
        match name {
            "defjvp" => Ok(&self.defjvp),
            "ordinary" => Ok(&self.ordinary),
            _ => Err(ProviderError {
                name: name.to_owned(),
                source: SourceCause,
            }),
        }
    }
}

struct Wrapper {
    fun: StoredFunction,
}

impl WrappedFunction for Wrapper {
    type Function = StoredFunction;

    fn wrapped_function(&self) -> &Self::Function {
        &self.fun
    }
}

struct ComputedFunction;

impl AttributeLookup for ComputedFunction {
    type Attribute<'a> = BoundMethod;
    type Error = ProviderError;

    fn lookup_attribute<'a>(&'a self, name: &str) -> Result<Self::Attribute<'a>, Self::Error> {
        match name {
            "defcomputed" => Ok(BoundMethod("computed")),
            _ => Err(ProviderError {
                name: name.to_owned(),
                source: SourceCause,
            }),
        }
    }
}

struct ComputedWrapper {
    fun: ComputedFunction,
}

impl WrappedFunction for ComputedWrapper {
    type Function = ComputedFunction;

    fn wrapped_function(&self) -> &Self::Function {
        &self.fun
    }
}

#[test]
fn forward_attr_returns_the_underlying_bound_value_without_copying() {
    let wrapper = Wrapper {
        fun: StoredFunction {
            defjvp: BoundMethod("defjvp"),
            ordinary: BoundMethod("ordinary"),
        },
    };

    let forwarded =
        custom_api_util::forward_attr(&wrapper, "defjvp").expect("def* attributes are forwarded");

    assert_eq!(forwarded, &BoundMethod("defjvp"));
    assert!(ptr::eq(forwarded, &wrapper.fun.defjvp));
}

#[test]
fn forward_attr_preserves_provider_error_type_message_and_source() {
    let wrapper = Wrapper {
        fun: StoredFunction {
            defjvp: BoundMethod("defjvp"),
            ordinary: BoundMethod("ordinary"),
        },
    };

    let error = custom_api_util::forward_attr(&wrapper, "defmissing").unwrap_err();
    assert!(matches!(error, AttributeLookupError::Provider(_)));
    assert_eq!(error.to_string(), "provider failed for defmissing");
    let provider = error.source().expect("provider source");
    assert_eq!(provider.to_string(), "provider failed for defmissing");
    assert_eq!(
        provider.source().expect("source cause").to_string(),
        "source-cause"
    );
}

#[test]
fn forward_attr_forwards_every_def_prefix_name() {
    let wrapper = Wrapper {
        fun: StoredFunction {
            defjvp: BoundMethod("defjvp"),
            ordinary: BoundMethod("ordinary"),
        },
    };

    let error = custom_api_util::forward_attr(&wrapper, "default").unwrap_err();
    assert!(matches!(error, AttributeLookupError::Provider(_)));
}

#[test]
fn forward_attr_accepts_computed_bound_values_from_the_provider() {
    let wrapper = ComputedWrapper {
        fun: ComputedFunction,
    };

    let forwarded = custom_api_util::forward_attr(&wrapper, "defcomputed")
        .expect("def* attributes may be computed by the provider");

    assert_eq!(forwarded, BoundMethod("computed"));
}

#[test]
fn forward_attr_rejects_non_def_names_with_a_bare_attribute_error() {
    let wrapper = Wrapper {
        fun: StoredFunction {
            defjvp: BoundMethod("defjvp"),
            ordinary: BoundMethod("ordinary"),
        },
    };

    let error = custom_api_util::forward_attr(&wrapper, "ordinary").unwrap_err();
    assert!(matches!(error, AttributeLookupError::NotForwarded { .. }));
    assert_eq!(error.to_string(), "");
    assert!(error.source().is_none());
}

struct PlainClass;

#[test]
fn direct_registration_accepts_native_and_source_tokens_without_attributes() {
    let native = ClassToken::native::<PlainClass>();
    let native_returned = custom_api_util::register_custom_decorator_type(native);
    assert_eq!(native_returned, native);

    let source = ClassToken::source("GenericWrapper", "source-family-1");
    let source_returned = custom_api_util::register_custom_decorator_type(source);
    assert_eq!(source_returned, source);
}

#[test]
fn registry_keys_source_identity_without_display_metadata() {
    let first = ClassToken::source("first-display", "shared-family-round2");
    let second = ClassToken::source("second-display", "shared-family-round2");

    assert_eq!(
        custom_api_util::register_custom_decorator_type(first),
        first
    );
    assert_eq!(
        custom_api_util::register_custom_decorator_type(second),
        second
    );

    let matching = custom_api_util::registered_custom_decorator_types()
        .into_iter()
        .filter(|descriptor| descriptor.identity() == ClassIdentity::Source("shared-family-round2"))
        .collect::<Vec<_>>();
    assert_eq!(matching.len(), 1);
    assert_eq!(matching[0].display_name(), "first-display");
}

#[cfg_attr(not(any()), derive(Clone))]
#[derive(Debug)]
#[jax::_src::custom_api_util::register_custom_decorator_type]
struct AttributeRegistered<F> {
    function: F,
}

#[jax::_src::custom_api_util::register_custom_decorator_type]
#[jax::_src::custom_api_util::register_custom_decorator_type]
struct DuplicateAttributeRegistered;

mod first_same_name {
    #[jax::_src::custom_api_util::register_custom_decorator_type]
    pub struct SameName;
}

mod second_same_name {
    #[jax::_src::custom_api_util::register_custom_decorator_type]
    pub struct SameName;
}

#[test]
fn attribute_registration_deduplicates_repeats_but_not_same_named_declarations() {
    let descriptors = custom_api_util::registered_custom_decorator_types();

    let duplicate = descriptors
        .iter()
        .filter(|descriptor| descriptor.display_name() == "DuplicateAttributeRegistered")
        .collect::<Vec<_>>();
    assert_eq!(duplicate.len(), 1);

    let same_names = descriptors
        .iter()
        .filter(|descriptor| descriptor.display_name() == "SameName")
        .collect::<Vec<_>>();
    assert_eq!(same_names.len(), 2);
    assert_ne!(same_names[0].identity(), same_names[1].identity());

    let _duplicate = DuplicateAttributeRegistered;
    let _first = first_same_name::SameName;
    let _second = second_same_name::SameName;

    let instances = [
        AttributeRegistered { function: 1_i32 },
        AttributeRegistered { function: 2_i32 },
    ];
    assert_eq!(instances[0].function, 1);
    assert_eq!(instances[1].function, 2);
}

#[test]
fn function_like_registration_forwards_to_the_same_core() {
    let mut evaluations = 0;
    let token = jax::macros::_src::custom_api_util::register_custom_decorator_type!({
        evaluations += 1;
        ClassToken::native::<PlainClass>()
    });

    assert_eq!(evaluations, 1);
    assert_eq!(token, ClassToken::native::<PlainClass>());
}
