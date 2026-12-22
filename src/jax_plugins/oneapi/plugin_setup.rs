//! oneAPI plugin wheel metadata.

pub const PROJECT_NAME: &str = "jax-oneapi-plugin";
pub const PACKAGE_NAME: &str = "jax_oneapi_plugin";

pub const RUNTIME_VERSIONS: &[(&str, &str)] = &[
    ("dpcpp_cpp_rt", "==2025.1.1"),
    ("intel_sycl_rt", "==2025.1.1"),
    ("tbb", "==2022.1.0"),
    ("intel_cmplr_lib_rt", "==2025.1.1"),
    ("intel_cmplr_lib_ur", "==2025.1.1"),
    ("intel_cmplr_lic_rt", "==2025.1.1"),
    ("intel_opencl_rt", "==2025.1.1"),
    ("intel_openmp", "==2025.1.1"),
    ("impi_rt", "==2021.15.0"),
    ("intel_pti", "==0.12.0"),
    ("mkl", "==2025.1.0"),
    ("onemkl_sycl_blas", "==2025.1.0"),
    ("onemkl_sycl_dft", "==2025.1.0"),
    ("onemkl_sycl_lapack", "==2025.1.0"),
    ("onemkl_sycl_rng", "==2025.1.0"),
    ("onemkl_sycl_sparse", "==2025.1.0"),
    ("umf", "==0.10.0"),
    ("tcmlib", "==1.3.0"),
];

pub const HAS_EXT_MODULES: bool = true;

pub fn runtime_requirements() -> Vec<String> {
    RUNTIME_VERSIONS
        .iter()
        .map(|(name, version)| format!("{name}{version}"))
        .collect()
}

pub fn install_requires(version: &str) -> String {
    format!("jax-oneapi-pjrt=={version}")
}
