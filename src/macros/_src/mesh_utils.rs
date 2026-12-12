//! Function-like macro forwards for bounded `mesh_utils` helpers.

#[macro_export]
macro_rules! _get_prime_factors {
    ($x:expr $(,)?) => {{ $crate::_src::mesh_utils::_get_prime_factors($x) }};
}

pub use crate::_get_prime_factors;
