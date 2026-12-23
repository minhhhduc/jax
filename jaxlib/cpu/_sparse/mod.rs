//! Contract for `jaxlib.cpu._sparse` registrations.

use super::_lapack::Registration;

pub const REGISTRATIONS: &[Registration] = &[Registration {
    target: "cpu_csr_sparse_dense_ffi",
    api_version: 1,
}];

pub const fn registrations() -> &'static [Registration] {
    REGISTRATIONS
}
