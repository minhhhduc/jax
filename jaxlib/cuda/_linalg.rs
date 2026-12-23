//! Contract for `jaxlib.cuda._linalg`.

use super::{registration, Registration};

pub const REGISTRATIONS: &[Registration] = &[
    registration("cu_lu_pivots_to_permutation"),
    registration("cu_cholesky_update_ffi"),
    registration("cu_tridiagonal_solve_perturbed"),
];

pub const fn registrations() -> &'static [Registration] {
    REGISTRATIONS
}
