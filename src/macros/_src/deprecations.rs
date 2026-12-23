//! Function-like constructor facades for the bounded deprecation dataclass.

#[macro_export]
macro_rules! deprecation_state {
    () => {{ $crate::_src::deprecations::DeprecationState::new() }};
    ($accelerated:expr $(,)?) => {{ $crate::_src::deprecations::DeprecationState::with_all($accelerated) }};
}

pub use crate::deprecation_state;
