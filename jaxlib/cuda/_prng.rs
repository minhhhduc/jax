//! Contract for `jaxlib.cuda._prng`.

use super::{registration, Registration};

pub const REGISTRATIONS: &[Registration] = &[registration("cu_threefry2x32_ffi")];

pub const fn registrations() -> &'static [Registration] {
    REGISTRATIONS
}
