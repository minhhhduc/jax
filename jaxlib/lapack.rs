//! Port of `jaxlib/lapack.py`.
pub const LAPACK_AVAILABLE: bool = false;

pub const LAPACK_PUBLIC_EXPORTS: &[&str] = &[
    "registrations",
    "batch_partitionable_targets",
    "prepare_lapack_call",
    "build_lapack_fn_target",
];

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
    Vec::new()
}

pub fn build_lapack_fn_target(fn_base: &str, dtype: &str) -> Result<String, String> {
    let prefix = match dtype {
        "float32" | "f32" => "s",
        "float64" | "f64" => "d",
        "complex64" | "c64" => "c",
        "complex128" | "c128" => "z",
        other => {
            return Err(format!(
                "Unsupported dtype {other} for LAPACK operations. Supported dtypes are float32, float64, complex64, complex128. Please cast the input to a supported type."
            ))
        }
    };
    Ok(format!("lapack_{prefix}{fn_base}"))
}

pub fn prepare_lapack_call(fn_base: &str, dtype: &str) -> Result<String, String> {
    build_lapack_fn_target(fn_base, dtype)
}
