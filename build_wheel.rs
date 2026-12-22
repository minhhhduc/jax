//! Frontend contract for `jax/build_wheel.py`.

use std::{fs, io, path::{Path, PathBuf}};
use jaxlib::tools::build_utils::{self, BuildToolsError, WheelBuildPlan};

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WheelOptions {
    pub sources_path: Option<PathBuf>,
    pub output_path: PathBuf,
    pub jaxlib_git_hash: String,
    pub srcs: Vec<PathBuf>,
    pub build_wheel_only: bool,
    pub build_source_package_only: bool,
    pub editable: bool,
}

pub fn source_is_packaged(path: &Path) -> bool {
    !path.components().any(|component| matches!(component.as_os_str().to_str(), Some("bazel-out" | "external" | "jaxlib")))
}

pub fn copy_file(src: &Path, dst_dir: &Path) -> io::Result<PathBuf> {
    let parent = src.parent().filter(|parent| !parent.is_absolute()).unwrap_or_else(|| Path::new(""));
    let destination_dir = dst_dir.join(parent);
    fs::create_dir_all(&destination_dir)?;
    let destination = destination_dir.join(src.file_name().ok_or_else(|| io::Error::other("source has no filename"))?);
    fs::copy(src, &destination)?;
    #[cfg(unix)] { use std::os::unix::fs::PermissionsExt; fs::set_permissions(&destination, fs::Permissions::from_mode(0o644))?; }
    Ok(destination)
}

pub fn prepare_sources(deps: &[PathBuf], dst: &Path) -> io::Result<Vec<PathBuf>> {
    deps.iter().filter(|path| source_is_packaged(path)).map(|path| copy_file(path, dst)).collect()
}

pub fn plan(options: &WheelOptions) -> Result<WheelBuildPlan, BuildToolsError> {
    let source = options.sources_path.as_deref().unwrap_or_else(|| Path::new("<temporary>"));
    if options.editable {
        build_utils::build_editable(&source.to_string_lossy(), &options.output_path.to_string_lossy(), "jax")
    } else {
        build_utils::build_wheel(&source.to_string_lossy(), &options.output_path.to_string_lossy(), "jax", &options.jaxlib_git_hash)
    }
}

pub fn default_options(output_path: PathBuf, jaxlib_git_hash: String) -> WheelOptions {
    WheelOptions { sources_path: None, output_path, jaxlib_git_hash, srcs: vec![], build_wheel_only: false, build_source_package_only: false, editable: false }
}

#[cfg(not(test))]
fn main() {
    let mut args = std::env::args().skip(1);
    let mut options = default_options(PathBuf::from(args.next().unwrap_or_else(|| "dist".into())), args.next().unwrap_or_default());
    for value in args {
        match value.as_str() {
            "--editable" => options.editable = true,
            "--build-wheel-only" => options.build_wheel_only = true,
            "--build-source-package-only" => options.build_source_package_only = true,
            value if value.starts_with("--sources_path=") => options.sources_path = Some(value[15..].into()),
            value if value.starts_with("--srcs=") => options.srcs.push(value[7..].into()),
            _ => {}
        }
    }
    if let Err(error) = plan(&options) { eprintln!("{error}"); std::process::exit(2); }
}
