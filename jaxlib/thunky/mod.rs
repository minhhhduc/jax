//! Frontend namespace for `jaxlib.thunky`.

pub mod python;

pub const DIALECT_NAMESPACE: &str = "thunky";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DialectRegistration {
    pub namespace: &'static str,
}

pub const fn register_dialect() -> DialectRegistration {
    DialectRegistration {
        namespace: DIALECT_NAMESPACE,
    }
}
