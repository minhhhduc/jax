//! Contract for `jaxlib.cuda._hybrid`.

use super::{registration, Registration};

pub const REGISTRATIONS: &[Registration] = &[
    registration("cuhybrid_eig_real"),
    registration("cuhybrid_eig_comp"),
    registration("cuhybrid_geqp3"),
];

pub const fn initialize() {}

pub const fn has_magma() -> bool {
    false
}

pub const fn registrations() -> &'static [Registration] {
    REGISTRATIONS
}
