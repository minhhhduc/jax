//! Internal modules following the upstream jax/_src/numpy layout.

pub mod array_api_metadata;
pub mod array_constructors;
pub mod array_creation;
pub mod array_methods;
pub mod einsum;
pub mod error;
pub mod fft;
pub mod hijax;
pub mod index_tricks;
pub mod indexing;
pub mod lax_numpy;
pub mod linalg;
pub mod polynomial;
pub mod reductions;
pub mod scalar_types;
pub mod setops;
pub mod sorting;
pub mod tensor_contractions;
pub mod ufunc_api;
pub mod ufuncs;
pub mod util;
pub mod vectorize;
pub mod window_functions;

// `jax._src.numpy` exposes these facade contracts at package scope.
pub use array_methods::{
    register_jax_array_methods, ArrayMethodRegistration, ARRAY_IMPL_ONLY_METHOD_NAMES,
    ARRAY_METHOD_NAMES, ARRAY_METHOD_REGISTRATION, ARRAY_OPERATOR_NAMES, ARRAY_PROPERTY_NAMES,
};
pub use hijax::{
    EinsumContract, EinsumOptimize, NonzeroContract, SearchSortedContract,
    SEARCH_SORTED_METHODS,
};
