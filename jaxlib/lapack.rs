//! Port of `jaxlib/lapack.py`.
pub const LAPACK_AVAILABLE: bool = false;

pub const LAPACK_PUBLIC_EXPORTS: &[&str] = &[
    "registrations",
    "batch_partitionable_targets",
    "prepare_lapack_call",
    "build_lapack_fn_target",
];

pub use crate::cpu::_lapack::Registration;

pub fn registrations() -> &'static [Registration] {
    crate::cpu::_lapack::registrations()
}

pub fn has_lapack_export(name: &str) -> bool {
    LAPACK_PUBLIC_EXPORTS.contains(&name)
}

pub fn lapack_registration_platforms() -> &'static [&'static str] {
    &["cpu"]
}

pub fn lapack_registration_api_version() -> u32 {
    1
}

pub fn batch_partitionable_targets() -> Vec<&'static str> {
    registrations()
        .iter()
        .filter(|registration| registration.target.ends_with("_ffi"))
        .map(|registration| registration.target)
        .collect()
}

pub fn build_lapack_fn_target(fn_base: &str, dtype: &str) -> Result<String, String> {
    let prefix = match dtype {
        "float32" | "f32" | "f4" => "s",
        "float64" | "f64" | "f8" => "d",
        "complex64" | "c64" | "c8" => "c",
        "complex128" | "c128" | "c16" => "z",
        other => {
            return Err(format!(
                "Unsupported dtype {other} for LAPACK operations. Supported dtypes are float32, float64, complex64, complex128. Please cast the input to a supported type."
            ))
        }
    };
    Ok(format!("lapack_{prefix}{fn_base}"))
}

pub fn prepare_lapack_call(fn_base: &str, dtype: &str) -> Result<String, String> {
    crate::cpu::_lapack::initialize();
    build_lapack_fn_target(fn_base, dtype)
}
