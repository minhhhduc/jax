//! CUDA PJRT plugin frontend contracts.

use std::path::{Path, PathBuf};

use super::{registration, PluginRegistration};

pub mod plugin_setup;
pub mod setup;

pub const PLUGIN_PACKAGES: &[&str] = &["jax_cuda13_plugin", "jax_cuda12_plugin", "jaxlib.cuda"];
pub const CUDA_LIBRARY_CANDIDATES: &[(&str, &[&str])] = &[
    ("cuda_runtime", &["libcudart.so.12", "libcudart.so.13"]),
    ("cuda_nvrtc", &["libnvrtc.so.12", "libnvrtc.so.13"]),
    ("cublas", &["libcublas.so.12", "libcublasLt.so.12", "libcublas.so.13", "libcublasLt.so.13"]),
    ("nccl", &["libnccl.so.2"]),
    ("cuda_cupti", &["libcupti.so.12", "libcupti.so.13"]),
    ("cusparse", &["libcusparse.so.12"]),
    ("cusolver", &["libcusolver.so.11", "libcusolver.so.12"]),
    ("cufft", &["libcufft.so.11", "libcufft.so.12"]),
    ("nvshmem", &["libnvshmem_host.so.3"]),
    ("cudnn", &["libcudnn.so.9"]),
];

pub fn _get_library_path(package_dir: impl AsRef<Path>, runfiles_dir: Option<&Path>) -> Option<PathBuf> {
    let package_dir = package_dir.as_ref();
    let installed = package_dir.join("xla_cuda_plugin.so");
    if installed.exists() {
        return Some(installed);
    }
    let local = package_dir.join("pjrt_c_api_gpu_plugin.so");
    if local.exists() {
        return Some(local);
    }
    runfiles_dir
        .map(|root| root.join("__main__/jax_plugins/cuda/pjrt_c_api_gpu_plugin.so"))
        .filter(|path| path.exists())
}

pub fn _import_extensions() -> &'static [&'static str] {
    PLUGIN_PACKAGES
}

pub fn _load(_module: &str, libraries: &[&str]) -> Vec<PathBuf> {
    libraries.iter().map(PathBuf::from).collect()
}

pub fn _load_nvidia_libraries() -> Vec<PathBuf> {
    CUDA_LIBRARY_CANDIDATES
        .iter()
        .flat_map(|(_, libraries)| _load("", libraries))
        .collect()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CudaVersionComponent {
    pub name: String,
    pub runtime_version: Option<u64>,
    pub build_version: u64,
    pub scale_for_comparison: u64,
    pub minimum_supported: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CudaVersionIssue {
    pub name: String,
    pub message: String,
    pub installed: bool,
    pub passed: bool,
    pub build_version: Option<u64>,
    pub version: Option<u64>,
    pub minimum_supported: Option<u64>,
}

pub fn should_validate_cuda(jax_platforms: Option<&str>, skip_constraints_check: bool) -> bool {
    if skip_constraints_check {
        return false;
    }
    jax_platforms.filter(|value| !value.is_empty()).map_or(true, |value| {
        value
            .split(',')
            .flat_map(|platform| crate::_src::xla_bridge::expand_platform_alias(platform.trim()))
            .any(|platform| platform == "cuda")
    })
}

pub fn _check_cuda_versions(
    components: &[CudaVersionComponent],
    raise_on_first_error: bool,
    debug: bool,
) -> Result<Vec<CudaVersionIssue>, CudaVersionIssue> {
    let mut issues = Vec::new();
    for component in components {
        let Some(runtime) = component.runtime_version else {
            let issue = CudaVersionIssue {
                name: component.name.clone(),
                message: format!("Unable to load {}. Is it installed?", component.name),
                installed: false,
                passed: false,
                build_version: None,
                version: None,
                minimum_supported: None,
            };
            if raise_on_first_error {
                return Err(issue);
            }
            issues.push(issue);
            continue;
        };
        let minimum = component.minimum_supported.unwrap_or_else(|| {
            component.build_version / component.scale_for_comparison.max(1)
        });
        if runtime < minimum || debug {
            let message = if runtime < minimum {
                let requirement = if minimum != 0 {
                    format!(
                        "The local installation version must be no lower than {}.",
                        minimum
                    )
                } else {
                    "The local installation must be the same version as the version against which JAX was built."
                        .to_owned()
                };
                format!(
                    "Outdated {} installation found.\nVersion JAX was built against: {}\nMinimum supported: {}\nInstalled version: {}\n{}",
                    component.name, component.build_version, minimum, runtime, requirement
                )
            } else {
                format!(
                    "Package: {}\nVersion JAX was built against: {}\nMinimum supported: {}\nInstalled version: {}",
                    component.name, component.build_version, minimum, runtime
                )
            };
            let issue = CudaVersionIssue {
                name: component.name.clone(),
                message,
                installed: true,
                passed: runtime >= minimum,
                build_version: Some(component.build_version),
                version: Some(runtime),
                minimum_supported: Some(minimum),
            };
            if runtime < minimum && raise_on_first_error {
                return Err(issue);
            }
            issues.push(issue);
        }
    }
    Ok(issues)
}

pub fn initialize(
    package_dir: impl AsRef<Path>,
    runfiles_dir: Option<&Path>,
) -> Option<PluginRegistration> {
    _get_library_path(package_dir, runfiles_dir)
        .map(|path| registration("cuda", path, "CUDA"))
}
