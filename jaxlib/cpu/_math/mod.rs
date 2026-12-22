//! Contract for `jaxlib.cpu._math` registrations.

use super::_lapack::Registration;

pub const REGISTRATIONS: &[Registration] = &[
    Registration { target: "cpu_lgamma_ffi", api_version: 1 },
    Registration { target: "cpu_digamma_ffi", api_version: 1 },
];

pub const fn registrations() -> &'static [Registration] {
    REGISTRATIONS
}
