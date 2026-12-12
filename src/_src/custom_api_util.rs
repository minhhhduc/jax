//! Shared support for decorators implemented as Rust attributes and functions.
//!
//! This module translates the small source utility used by JAX custom
//! decorator classes. It does not implement custom JVP/VJP execution,
//! tracing, differentiation, or a native backend.

use std::any::{TypeId, type_name};
use std::collections::HashMap;
use std::error::Error;
use std::fmt;
use std::sync::{Mutex, OnceLock};

pub use jax_macros::register_custom_decorator_type;

/// A source-level class descriptor.
///
/// `display_name` is human-readable metadata. `identity` is the class-family
/// key and must not be confused with the display name: two declarations may
/// share a name while remaining distinct source classes, while all
/// monomorphizations of one generic declaration share one identity. Descriptor
/// equality is identity-only; changing display metadata cannot create a new
/// class registration.
/// Opaque identity of one registered class family.
///
/// Native Rust types use [`TypeId`] so two concrete types with the same
/// display path remain distinct. Source declarations use the proc macro's
/// family key so all generic monomorphizations of one declaration remain
/// together.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ClassIdentity {
    Native(TypeId),
    Source(&'static str),
}

#[derive(Clone, Copy, Debug)]
pub struct CustomDecoratorTypeDescriptor {
    display_name: &'static str,
    identity: ClassIdentity,
}

impl PartialEq for CustomDecoratorTypeDescriptor {
    fn eq(&self, other: &Self) -> bool {
        self.identity == other.identity
    }
}

impl Eq for CustomDecoratorTypeDescriptor {}

impl CustomDecoratorTypeDescriptor {
    /// Creates a descriptor from an explicit display name and family key.
    pub const fn new(display_name: &'static str, identity: &'static str) -> Self {
        Self {
            display_name,
            identity: ClassIdentity::Source(identity),
        }
    }

    /// Returns the human-readable source class name.
    pub const fn display_name(self) -> &'static str {
        self.display_name
    }

    /// Returns the source declaration's family identity.
    pub const fn identity(self) -> ClassIdentity {
        self.identity
    }
}

/// A logical class token accepted by the direct registration API.
///
/// Tokens are explicit so an unattributed/native Rust type can participate
/// without requiring an attribute-generated trait implementation. The token
/// itself is the value returned unchanged by registration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClassToken {
    descriptor: CustomDecoratorTypeDescriptor,
}

impl ClassToken {
    /// Creates a token for a source-level class family.
    pub const fn source(display_name: &'static str, identity: &'static str) -> Self {
        Self {
            descriptor: CustomDecoratorTypeDescriptor::new(display_name, identity),
        }
    }

    /// Creates a token for one concrete native Rust type.
    ///
    /// The type name is retained only as display metadata. Identity uses
    /// [`TypeId`], so distinct native types with the same display path remain
    /// distinct; source generic families should use [`Self::source`] instead.
    pub fn native<T: 'static>() -> Self {
        let display_name = type_name::<T>();
        Self {
            descriptor: CustomDecoratorTypeDescriptor {
                display_name,
                identity: ClassIdentity::Native(TypeId::of::<T>()),
            },
        }
    }

    /// Returns this token's descriptor.
    pub const fn descriptor(self) -> CustomDecoratorTypeDescriptor {
        self.descriptor
    }
}

inventory::collect!(CustomDecoratorTypeDescriptor);

static RUNTIME_REGISTRATIONS: OnceLock<
    Mutex<HashMap<ClassIdentity, CustomDecoratorTypeDescriptor>>,
> = OnceLock::new();

fn runtime_registrations() -> &'static Mutex<HashMap<ClassIdentity, CustomDecoratorTypeDescriptor>>
{
    RUNTIME_REGISTRATIONS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Returns all known source-level custom decorator class descriptors.
///
/// Storage is keyed by [`ClassIdentity`]. If the same identity is submitted
/// with different display metadata, the first descriptor wins: static
/// inventory entries are considered before runtime registrations, and each
/// runtime identity keeps its first submission.
pub fn registered_custom_decorator_types() -> Vec<CustomDecoratorTypeDescriptor> {
    let mut descriptors = HashMap::new();
    for descriptor in inventory::iter::<CustomDecoratorTypeDescriptor> {
        descriptors
            .entry(descriptor.identity())
            .or_insert(*descriptor);
    }
    let runtime = runtime_registrations()
        .lock()
        .expect("custom decorator registration lock is not poisoned");
    for descriptor in runtime.values() {
        descriptors
            .entry(descriptor.identity())
            .or_insert(*descriptor);
    }
    descriptors.into_values().collect()
}

/// Returns display names for all known class descriptors.
pub fn registered_custom_decorator_type_names() -> Vec<&'static str> {
    registered_custom_decorator_types()
        .into_iter()
        .map(CustomDecoratorTypeDescriptor::display_name)
        .collect()
}

/// Register a logical class token and return the exact token unchanged.
pub fn register_custom_decorator_type(class: ClassToken) -> ClassToken {
    runtime_registrations()
        .lock()
        .expect("custom decorator registration lock is not poisoned")
        .entry(class.descriptor().identity())
        .or_insert(class.descriptor());
    class
}

/// Provides the wrapped callable used by an explicit decorator wrapper.
pub trait WrappedFunction {
    /// The underlying callable representation.
    type Function: AttributeLookup;

    /// Returns the underlying callable by reference.
    fn wrapped_function(&self) -> &Self::Function;
}

/// Explicit attribute lookup supplied by a wrapper's callable representation.
///
/// Rust has no general `getattr`; this trait makes the supported forwarding
/// surface explicit and allows the returned bound value to retain its source
/// identity and lifetime. Providers retain their own concrete error type.
pub trait AttributeLookup {
    /// The bound attribute value returned by lookup for a receiver lifetime.
    ///
    /// The provider may return a borrow into the wrapped callable or a newly
    /// computed/owned bound value, matching Python's `getattr` flexibility.
    type Attribute<'a>: 'a
    where
        Self: 'a;

    /// The provider's original lookup error type.
    type Error: Error + 'static;

    /// Looks up one named bound attribute.
    fn lookup_attribute<'a>(&'a self, name: &str) -> Result<Self::Attribute<'a>, Self::Error>;
}

/// Error returned by [`forward_attr`].
///
/// The non-forwarded branch is the source helper's bare `AttributeError` and
/// therefore displays an empty message. Provider failures remain in the
/// transparent [`AttributeLookupError::Provider`] variant, preserving their
/// concrete type, display text, and error source.
#[derive(Debug)]
pub enum AttributeLookupError<E> {
    /// The source helper refused a name that does not begin with `def`.
    NotForwarded { name: String },
    /// The wrapped callable's provider returned its original error.
    Provider(E),
}

impl<E: PartialEq> PartialEq for AttributeLookupError<E> {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::NotForwarded { name: left }, Self::NotForwarded { name: right }) => {
                left == right
            }
            (Self::Provider(left), Self::Provider(right)) => left == right,
            _ => false,
        }
    }
}

impl<E: Eq> Eq for AttributeLookupError<E> {}

impl<E: fmt::Display> fmt::Display for AttributeLookupError<E> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotForwarded { .. } => Ok(()),
            Self::Provider(error) => error.fmt(formatter),
        }
    }
}

impl<E: Error + 'static> Error for AttributeLookupError<E> {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::NotForwarded { .. } => None,
            Self::Provider(error) => Some(error),
        }
    }
}

/// Forward a `def*` attribute to the wrapped callable.
pub fn forward_attr<'a, W>(
    wrapper: &'a W,
    name: &str,
) -> Result<
    <W::Function as AttributeLookup>::Attribute<'a>,
    AttributeLookupError<<W::Function as AttributeLookup>::Error>,
>
where
    W: WrappedFunction + 'a,
    W::Function: 'a,
{
    if name.starts_with("def") {
        wrapper
            .wrapped_function()
            .lookup_attribute(name)
            .map_err(AttributeLookupError::Provider)
    } else {
        Err(AttributeLookupError::NotForwarded {
            name: name.to_owned(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{ClassIdentity, register_custom_decorator_type, registered_custom_decorator_types};

    #[crate::_src::custom_api_util::register_custom_decorator_type]
    struct InCrateRegistered;

    #[test]
    fn in_crate_attribute_registration_uses_the_library_core() {
        let _instance = InCrateRegistered;
        assert!(
            registered_custom_decorator_types()
                .iter()
                .any(|descriptor| {
                    descriptor.display_name() == "InCrateRegistered"
                        && matches!(descriptor.identity(), ClassIdentity::Source(_))
                })
        );

        let token = register_custom_decorator_type(super::ClassToken::source(
            "in-crate-runtime",
            "in-crate-runtime-family",
        ));
        assert_eq!(token.descriptor().display_name(), "in-crate-runtime");
    }
}
