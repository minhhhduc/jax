//! Port of `jaxlib/cpu_sparse.py` (CPU sparse kernel availability metadata).

pub const CPU_SPARSE_AVAILABLE: bool = false;

pub const CPU_SPARSE_PUBLIC_EXPORTS: &[&str] = &["registrations"];

pub fn has_cpu_sparse_export(name: &str) -> bool {
    CPU_SPARSE_PUBLIC_EXPORTS.contains(&name)
}

pub fn registrations() -> &'static [crate::cpu::_lapack::Registration] {
    crate::cpu::_sparse::registrations()
}

pub fn cpu_registration_platforms() -> &'static [&'static str] {
    &["cpu"]
}

pub fn cpu_registration_api_version() -> u32 {
    1
}
