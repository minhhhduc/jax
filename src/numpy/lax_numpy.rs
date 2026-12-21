//! Compatibility facade for the internal jax/_src/numpy modules.

pub use crate::_src::numpy::{
    array_constructors::*, array_creation::*, indexing::*, lax_numpy::*, reductions::*, setops::*,
    sorting::*, tensor_contractions::*, ufuncs::*,
};

pub use crate::_src::numpy::{
    array_api_metadata::{array_namespace_info, ArrayNamespaceInfo, CapabilityValue, ARRAY_API_VERSION},
    einsum::einsum,
    index_tricks::{c_concat, r_concat, slice_range},
    polynomial::{poly, polyadd, polyder, polydiv, polyfit, polyint, polymul, polysub, polyval, roots},
    scalar_types::*,
    ufunc_api::{UfuncInfo, AT_INPLACE_WARNING},
    util::{canonicalize_axis, checked_shape_size, shape_size},
    vectorize::{parse_gufunc_signature, parse_input_dimensions, update_dim_sizes, Signature},
    window_functions::{bartlett, blackman, hamming, hanning, kaiser},
};
