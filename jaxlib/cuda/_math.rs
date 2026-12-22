//! Contract for `jaxlib.cuda._math`.

use super::{registration, Registration};

pub const REGISTRATIONS: &[Registration] = &[
    registration("cu_digamma_ffi"),
    registration("cu_lgamma_ffi"),
];

pub const fn registrations() -> &'static [Registration] {
    REGISTRATIONS
}
