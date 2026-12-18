//! Compatibility facade for the internal jax/_src/numpy modules.

pub use crate::_src::numpy::{
    array_constructors::*, array_creation::*, indexing::*, lax_numpy::*, reductions::*, setops::*,
    sorting::*, tensor_contractions::*, ufuncs::*,
};
