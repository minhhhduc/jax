//! Contract descriptor for `jax/setup.py`.

use std::collections::BTreeMap;

pub const PROJECT_NAME: &str = "jax";
pub const CURRENT_JAXLIB_VERSION: &str = "0.12.1";
pub const LATEST_JAXLIB_VERSION_ON_PYPI: &str = "0.12.0.1";
pub const LIBTPU_VERSION: &str = "0.0.53.*";
pub const GFX_TARGETS: &[&str] = &[
    "gfx908", "gfx90a", "gfx942", "gfx950", "gfx1010", "gfx1011", "gfx1012",
    "gfx1030", "gfx1031", "gfx1032", "gfx1033", "gfx1034", "gfx1035", "gfx1036",
    "gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151", "gfx1152",
    "gfx1153", "gfx1200", "gfx1201", "gfx1250",
];

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SetupMetadata {
    pub name: &'static str,
    pub version: String,
    pub minimum_jaxlib_version: String,
    pub python_requires: &'static str,
    pub install_requires: Vec<String>,
    pub extras_require: BTreeMap<String, Vec<String>>,
    pub package_data: &'static [&'static str],
    pub readme: &'static str,
}

fn jaxlib(version: &str, upper: &str) -> String { format!("jaxlib >={version}, <={upper}") }
fn plugin(name: &str, version: &str, upper: &str) -> String { format!("{name}>={version},<={upper}") }

pub fn setup_metadata(version: impl Into<String>, jax_version: impl Into<String>, prerelease: bool) -> SetupMetadata {
    let version = version.into();
    let jax_version = jax_version.into();
    let suffix = if prerelease { "rc0" } else { "" };
    let current = format!("{CURRENT_JAXLIB_VERSION}{suffix}");
    let minimum = format!("{CURRENT_JAXLIB_VERSION}{suffix}");
    let mut extras = BTreeMap::from([
        ("minimum-jaxlib".into(), vec![format!("jaxlib=={minimum}")]),
        ("cpu".into(), vec![]),
        ("ci".into(), vec![format!("jaxlib=={LATEST_JAXLIB_VERSION_ON_PYPI}")]),
        ("tpu".into(), vec![jaxlib(&current, &jax_version), format!("libtpu=={LIBTPU_VERSION}"), "requests".into()]),
        ("cuda".into(), vec![jaxlib(&current, &jax_version), plugin("jax-cuda12-plugin[with-cuda]", &current, &jax_version)]),
        ("cuda12".into(), vec![jaxlib(&current, &jax_version), plugin("jax-cuda12-plugin[with-cuda]", &current, &jax_version)]),
        ("cuda13".into(), vec![jaxlib(&current, &jax_version), plugin("jax-cuda13-plugin[with-cuda]", &current, &jax_version)]),
        ("cuda12-local".into(), vec![jaxlib(&current, &jax_version), plugin("jax-cuda12-plugin", &current, &jax_version)]),
        ("cuda13-local".into(), vec![jaxlib(&current, &jax_version), plugin("jax-cuda13-plugin", &current, &jax_version)]),
        ("rocm".into(), vec![jaxlib(&current, &jax_version), format!("jax-rocm7-plugin[with-rocm,device-all]=={jax_version}.*")]),
        ("rocm7".into(), vec![jaxlib(&current, &jax_version), format!("jax-rocm7-plugin[with-rocm,device-all]=={jax_version}.*")]),
        ("rocm10".into(), vec![jaxlib(&current, &jax_version), format!("jax-rocm10-plugin[with-rocm,device-all]=={jax_version}.*")]),
        ("rocm7-local".into(), vec![format!("jaxlib>={current},<={jax_version}"), format!("jax-rocm7-plugin=={jax_version}.*")]),
        ("oneapi".into(), vec![jaxlib(&current, &jax_version), plugin("jax-oneapi-plugin[with-oneapi]", &current, &jax_version)]),
        ("k8s".into(), vec!["kubernetes".into()]),
        ("xprof".into(), vec!["xprof".into()]),
    ]);
    for line in ["7", "10"] {
        for target in GFX_TARGETS {
            extras.insert(
                format!("rocm{line}-device-{target}"),
                vec![jaxlib(&current, &jax_version), format!("jax-rocm{line}-plugin[with-rocm,device-{target}]=={jax_version}.*")],
            );
        }
    }
    SetupMetadata {
        name: PROJECT_NAME, version, minimum_jaxlib_version: minimum.clone(), python_requires: ">=3.12",
        install_requires: [jaxlib(&minimum, &jax_version), "ml_dtypes>=0.5.0".into(), "numpy>=2.2".into(), "opt_einsum".into(), "scipy>=1.15".into()].into(),
        extras_require: extras, package_data: &["py.typed", "*.pyi", "**/*.pyi"], readme: "README.md",
    }
}

pub fn package_name() -> &'static str { PROJECT_NAME }

#[cfg(not(test))]
fn main() {
    let metadata = setup_metadata(jax::version::_get_version_for_build(), jax::version::VERSION, jax::version::_is_prerelease());
    println!("{} {}", metadata.name, metadata.version);
}
