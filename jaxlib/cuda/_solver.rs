//! Contract for `jaxlib.cuda._solver` registrations.

use super::{registration, Registration};

pub const REGISTRATIONS: &[Registration] = &[
    registration("cusolver_getrf_ffi"),
    registration("cusolver_geqrf_ffi"),
    registration("cusolver_orgqr_ffi"),
    registration("cusolver_ormqr_ffi"),
    registration("cusolver_potrf_ffi"),
    registration("cusolver_syevd_ffi"),
    registration("cusolver_syrk_ffi"),
    registration("cusolver_gesvd_ffi"),
    registration("cusolver_gesvdj_ffi"),
    registration("cusolver_sytrd_ffi"),
    registration("cusolver_gesvdp_ffi"),
    registration("cusolver_csrlsvqr_ffi"),
    registration("cusolver_geev_ffi"),
];

pub const fn registrations() -> &'static [Registration] {
    REGISTRATIONS
}
