//! ROCm plugin wheel metadata.

pub fn project_name(rocm_version: &str) -> String {
    format!("jax-rocm{rocm_version}-plugin")
}

pub fn package_name(rocm_version: &str) -> String {
    format!("jax_rocm{rocm_version}_plugin")
}

pub fn rocm_requirement(rocm_version: u32) -> String {
    let minimum = if rocm_version == 7 {
        "7.14".to_owned()
    } else {
        rocm_version.to_string()
    };
    format!(">={minimum},<{}", rocm_version + 1)
}

pub const GFX_TARGETS: &[&str] = &[
    "gfx908", "gfx90a", "gfx942", "gfx950", "gfx1010", "gfx1011", "gfx1012",
    "gfx1030", "gfx1031", "gfx1032", "gfx1033", "gfx1034", "gfx1035", "gfx1036",
    "gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151", "gfx1152",
    "gfx1153", "gfx1200", "gfx1201", "gfx1250",
];

pub fn description(version: &str) -> String {
    format!("JAX Plugin for AMD GPUs (ROCm:{version})")
}

pub fn extra_requirements(rocm_version: u32) -> Vec<String> {
    let requirement = rocm_requirement(rocm_version);
    std::iter::once(format!("rocm[libraries]{requirement}"))
        .chain(std::iter::once(format!("rocm[device-all]{requirement}")))
        .chain(
            GFX_TARGETS
                .iter()
                .map(|target| format!("rocm[device-{target}]{requirement}")),
        )
        .collect()
}

pub fn install_requires(rocm_version: u32, version: &str) -> String {
    format!("jax-rocm{rocm_version}-pjrt=={version}")
}
