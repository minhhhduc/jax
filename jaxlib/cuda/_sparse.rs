//! Contract for `jaxlib.cuda._sparse` registrations.

use super::{registration, Registration};

pub const REGISTRATIONS: &[Registration] = &[
    registration("cusparse_csr_todense_ffi_v2"),
    registration("cusparse_csr_fromdense_ffi_v2"),
    registration("cusparse_csr_matvec_ffi_v2"),
    registration("cusparse_csr_matmat_ffi_v2"),
    registration("cusparse_coo_todense_ffi_v2"),
    registration("cusparse_coo_fromdense_ffi_v2"),
    registration("cusparse_coo_matvec_ffi_v2"),
    registration("cusparse_coo_matmat_ffi_v2"),
    registration("cusparse_gtsv2_ffi"),
];

pub const fn registrations() -> &'static [Registration] {
    REGISTRATIONS
}
