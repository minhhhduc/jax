//! Rust contract helpers for `jax/build/rocm/tools/get_rocm.py`.

use std::collections::BTreeMap;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Version { pub major: u32, pub minor: u32, pub rev: Option<u32> }

#[derive(Debug)]
pub enum RocmInstallError {
    InvalidVersion(String),
    UnsupportedSystem(BTreeMap<String, String>),
    MissingMetadata(String),
    InvalidArgument(String),
}

impl std::fmt::Display for RocmInstallError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidVersion(value) => write!(f, "invalid ROCm version {value}"),
            Self::UnsupportedSystem(metadata) => write!(f, "No system for {metadata:?}"),
            Self::MissingMetadata(key) => write!(f, "missing OS metadata {key}"),
            Self::InvalidArgument(value) => f.write_str(value),
        }
    }
}
impl std::error::Error for RocmInstallError {}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct System {
    pub package_manager: String,
    pub rocm_package_list: Vec<String>,
}

pub fn ubuntu_system() -> System {
    System { package_manager: "apt".into(), rocm_package_list: vec!["rocm-dev".into(), "rocm-libs".into()] }
}

pub fn rhel8_system() -> System {
    System { package_manager: "dnf".into(), rocm_package_list: ["libdrm-amdgpu", "rocm-dev", "rocm-ml-sdk", "miopen-hip", "miopen-hip-devel", "rocblas", "rocblas-devel", "rocsolver-devel", "rocrand-devel", "rocfft-devel", "hipfft-devel", "hipblas-devel", "rocprim-devel", "hipcub-devel", "rccl-devel", "hipsparse-devel", "hipsolver-devel"].into_iter().map(str::to_owned).collect() }
}

pub fn parse_version(value: &str) -> Result<Version, RocmInstallError> {
    let parts = value.split('.').map(|part| part.trim().parse::<u32>()).collect::<Result<Vec<_>, _>>().map_err(|_| RocmInstallError::InvalidVersion(value.into()))?;
    if parts.len() < 2 || parts.len() > 3 { return Err(RocmInstallError::InvalidVersion(value.into())); }
    Ok(Version { major: parts[0], minor: parts[1], rev: parts.get(2).copied() })
}

pub fn parse_os_release(content: &str) -> BTreeMap<String, String> {
    content.lines().filter_map(|line| {
        let (key, value) = line.trim().split_once('=')?;
        Some((key.to_owned(), value.trim_matches('"').to_owned()))
    }).collect()
}

pub fn os_release_meta() -> Option<BTreeMap<String, String>> {
    std::fs::read_to_string("/etc/os-release").ok().map(|content| parse_os_release(&content))
}

pub fn get_system(metadata: &BTreeMap<String, String>) -> Result<System, RocmInstallError> {
    match metadata.get("ID").map(String::as_str) {
        Some("ubuntu") => Ok(ubuntu_system()),
        Some("almalinux" | "rhel" | "fedora" | "centos") if metadata.get("PLATFORM_ID").map(String::as_str) == Some("platform:el8") => Ok(rhel8_system()),
        _ => Err(RocmInstallError::UnsupportedSystem(metadata.clone())),
    }
}

pub fn latest_release_url() -> &'static str { "https://api.github.com/repos/rocm/rocm/releases/latest" }

pub fn parse_latest_tag(tag: &str) -> Option<&str> { tag.split_once('-').map(|(_, version)| version) }

pub fn build_installer_url(rocm_version: &str, metadata: &BTreeMap<String, String>) -> Result<(String, String), RocmInstallError> {
    let version = parse_version(rocm_version)?;
    let base = "https://artifactory-cdn.amd.com/artifactory/list";
    if metadata.get("ID").map(String::as_str) == Some("ubuntu") {
        let os_version = metadata.get("VERSION_ID").ok_or_else(|| RocmInstallError::MissingMetadata("VERSION_ID".into()))?;
        let name = format!("amdgpu-install-internal_{}.{}-{}-1_all.deb", version.major, version.minor, os_version);
        return Ok((format!("{base}/amdgpu-deb/{name}"), name));
    }
    if metadata.get("PLATFORM_ID").map(String::as_str) == Some("platform:el8") {
        let name = format!("amdgpu-install-internal-{}.{}_8-1.noarch.rpm", version.major, version.minor);
        return Ok((format!("{base}/amdgpu-rpm/rhel/{name}"), name));
    }
    Err(RocmInstallError::UnsupportedSystem(metadata.clone()))
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RepoFile { pub path: String, pub content: String }

pub const APT_RADEON_PIN_CONTENT: &str = "\nPackage: *\nPin: release o=repo.radeon.com\nPin-Priority: 600\n";

pub fn setup_repos_ubuntu(rocm_version_str: &str, metadata: &BTreeMap<String, String>) -> Result<Vec<RepoFile>, RocmInstallError> {
    let version = parse_version(rocm_version_str)?;
    let version = if version.rev == Some(0) { format!("{}.{}", version.major, version.minor) } else { rocm_version_str.into() };
    let codename = metadata.get("VERSION_CODENAME").ok_or_else(|| RocmInstallError::MissingMetadata("VERSION_CODENAME".into()))?;
    Ok(vec![
        RepoFile { path: "/etc/apt/sources.list.d/amdgpu.list".into(), content: format!("deb [arch=amd64] https://repo.radeon.com/amdgpu/{version}/ubuntu {codename} main\n") },
        RepoFile { path: "/etc/apt/sources.list.d/rocm.list".into(), content: format!("deb [arch=amd64] https://repo.radeon.com/rocm/apt/{version} {codename} main\n") },
        RepoFile { path: "/etc/apt/preferences.d/rocm-pin-600".into(), content: APT_RADEON_PIN_CONTENT.into() },
    ])
}

pub fn setup_repos_el8(rocm_version: &str) -> Vec<RepoFile> {
    vec![
        RepoFile { path: "/etc/yum.repos.d/rocm.repo".into(), content: format!("\n[ROCm]\nname=ROCm\nbaseurl=http://repo.radeon.com/rocm/rhel8/{rocm_version}/main\nenabled=1\ngpgcheck=1\ngpgkey=https://repo.radeon.com/rocm/rocm.gpg.key\n") },
        RepoFile { path: "/etc/yum.repos.d/amdgpu.repo".into(), content: format!("\n[amdgpu]\nname=amdgpu\nbaseurl=https://repo.radeon.com/amdgpu/{rocm_version}/rhel/8.8/main/x86_64/\nenabled=1\ngpgcheck=1\ngpgkey=https://repo.radeon.com/rocm/rocm.gpg.key\n") },
    ]
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct InstallPlan { pub system: System, pub repository_files: Vec<RepoFile>, pub commands: Vec<Vec<String>> }

pub fn install_plan(rocm_version: &str, metadata: &BTreeMap<String, String>) -> Result<InstallPlan, RocmInstallError> {
    let system = get_system(metadata)?;
    let repository_files = if system.package_manager == "apt" { setup_repos_ubuntu(rocm_version, metadata)? } else { setup_repos_el8(rocm_version) };
    let mut commands = vec![vec![system.package_manager.clone(), "install".into(), "-y".into(), "wget".into(), "sudo".into(), "gnupg".into()]];
    let mut install = vec![system.package_manager.clone(), "install".into(), "-y".into()];
    install.extend(system.rocm_package_list.clone());
    commands.push(install);
    Ok(InstallPlan { system, repository_files, commands })
}

pub fn parse_args(args: impl IntoIterator<Item = String>) -> Result<(String, Option<String>, Option<String>), RocmInstallError> {
    let mut version = "latest".into();
    let mut job = None;
    let mut build = None;
    let args = args.into_iter().collect::<Vec<_>>();
    let mut index = 0;
    while index < args.len() {
        let value = &args[index];
        let mut next = |name: &str| -> Result<String, RocmInstallError> { index += 1; args.get(index).cloned().ok_or_else(|| RocmInstallError::InvalidArgument(format!("missing value for {name}"))) };
        match value.as_str() {
            "--rocm-version" => version = next(value)?, "--job-name" => job = Some(next(value)?), "--build-num" => build = Some(next(value)?),
            value if value.starts_with("--rocm-version=") => version = value.strip_prefix("--rocm-version=").unwrap_or_default().into(),
            value if value.starts_with("--job-name=") => job = Some(value.strip_prefix("--job-name=").unwrap_or_default().into()),
            value if value.starts_with("--build-num=") => build = Some(value.strip_prefix("--build-num=").unwrap_or_default().into()),
            value => return Err(RocmInstallError::InvalidArgument(value.into())),
        }
        index += 1;
    }
    Ok((version, job, build))
}

pub fn main() -> Result<(), RocmInstallError> {
    let (version, _, _) = parse_args(std::env::args().skip(1))?;
    if version == "latest" {
        return Err(RocmInstallError::InvalidArgument(format!("resolve latest ROCm from {} before creating an install plan", latest_release_url())));
    }
    let metadata = os_release_meta().ok_or_else(|| RocmInstallError::InvalidArgument("/etc/os-release is unavailable".into()))?;
    let _ = install_plan(&version, &metadata)?;
    Ok(())
}
