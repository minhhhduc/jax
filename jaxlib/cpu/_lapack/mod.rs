//! Python-free contract for `jaxlib.cpu._lapack`.

pub mod eig;
pub mod schur;
pub mod svd;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Registration {
    pub target: &'static str,
    pub api_version: u32,
}

pub const REGISTRATIONS: &[Registration] = &[
    Registration { target: "lapack_strsm_ffi", api_version: 1 },
    Registration { target: "lapack_dtrsm_ffi", api_version: 1 },
    Registration { target: "lapack_ctrsm_ffi", api_version: 1 },
    Registration { target: "lapack_ztrsm_ffi", api_version: 1 },
    Registration { target: "lapack_sgetrf_ffi", api_version: 1 },
    Registration { target: "lapack_dgetrf_ffi", api_version: 1 },
    Registration { target: "lapack_cgetrf_ffi", api_version: 1 },
    Registration { target: "lapack_zgetrf_ffi", api_version: 1 },
    Registration { target: "lapack_sgeqrf_ffi", api_version: 1 },
    Registration { target: "lapack_dgeqrf_ffi", api_version: 1 },
    Registration { target: "lapack_cgeqrf_ffi", api_version: 1 },
    Registration { target: "lapack_zgeqrf_ffi", api_version: 1 },
    Registration { target: "lapack_sgeqp3_ffi", api_version: 1 },
    Registration { target: "lapack_dgeqp3_ffi", api_version: 1 },
    Registration { target: "lapack_cgeqp3_ffi", api_version: 1 },
    Registration { target: "lapack_zgeqp3_ffi", api_version: 1 },
    Registration { target: "lapack_sorgqr_ffi", api_version: 1 },
    Registration { target: "lapack_dorgqr_ffi", api_version: 1 },
    Registration { target: "lapack_cungqr_ffi", api_version: 1 },
    Registration { target: "lapack_zungqr_ffi", api_version: 1 },
    Registration { target: "lapack_sormqr_ffi", api_version: 1 },
    Registration { target: "lapack_dormqr_ffi", api_version: 1 },
    Registration { target: "lapack_cunmqr_ffi", api_version: 1 },
    Registration { target: "lapack_zunmqr_ffi", api_version: 1 },
    Registration { target: "lapack_spotrf_ffi", api_version: 1 },
    Registration { target: "lapack_dpotrf_ffi", api_version: 1 },
    Registration { target: "lapack_cpotrf_ffi", api_version: 1 },
    Registration { target: "lapack_zpotrf_ffi", api_version: 1 },
    Registration { target: "lapack_sgesdd_ffi", api_version: 1 },
    Registration { target: "lapack_dgesdd_ffi", api_version: 1 },
    Registration { target: "lapack_cgesdd_ffi", api_version: 1 },
    Registration { target: "lapack_zgesdd_ffi", api_version: 1 },
    Registration { target: "lapack_sgesvd_ffi", api_version: 1 },
    Registration { target: "lapack_dgesvd_ffi", api_version: 1 },
    Registration { target: "lapack_cgesvd_ffi", api_version: 1 },
    Registration { target: "lapack_zgesvd_ffi", api_version: 1 },
    Registration { target: "lapack_ssyevd_ffi", api_version: 1 },
    Registration { target: "lapack_dsyevd_ffi", api_version: 1 },
    Registration { target: "lapack_cheevd_ffi", api_version: 1 },
    Registration { target: "lapack_zheevd_ffi", api_version: 1 },
    Registration { target: "lapack_sgeev_ffi", api_version: 1 },
    Registration { target: "lapack_dgeev_ffi", api_version: 1 },
    Registration { target: "lapack_cgeev_ffi", api_version: 1 },
    Registration { target: "lapack_zgeev_ffi", api_version: 1 },
    Registration { target: "lapack_ssytrd_ffi", api_version: 1 },
    Registration { target: "lapack_dsytrd_ffi", api_version: 1 },
    Registration { target: "lapack_chetrd_ffi", api_version: 1 },
    Registration { target: "lapack_zhetrd_ffi", api_version: 1 },
    Registration { target: "lapack_sgees_ffi", api_version: 1 },
    Registration { target: "lapack_dgees_ffi", api_version: 1 },
    Registration { target: "lapack_cgees_ffi", api_version: 1 },
    Registration { target: "lapack_zgees_ffi", api_version: 1 },
    Registration { target: "lapack_sgehrd_ffi", api_version: 1 },
    Registration { target: "lapack_dgehrd_ffi", api_version: 1 },
    Registration { target: "lapack_cgehrd_ffi", api_version: 1 },
    Registration { target: "lapack_zgehrd_ffi", api_version: 1 },
    Registration { target: "lapack_sgtsv_ffi", api_version: 1 },
    Registration { target: "lapack_dgtsv_ffi", api_version: 1 },
    Registration { target: "lapack_cgtsv_ffi", api_version: 1 },
    Registration { target: "lapack_zgtsv_ffi", api_version: 1 },
    Registration { target: "tridiagonal_solve_perturbed_ffi", api_version: 1 },
];

pub const fn initialize() {}

pub const fn registrations() -> &'static [Registration] {
    REGISTRATIONS
}
