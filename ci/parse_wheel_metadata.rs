//! Contract for `jax/ci/parse_wheel_metadata.py`.

use std::{collections::BTreeMap, fs, path::{Path, PathBuf}};

pub const SUPPORTED_PACKAGES: &[&str] = &[
    "jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda12-pjrt",
    "jax-cuda13-plugin", "jax-cuda13-pjrt", "jax-rocm-plugin", "jax-rocm-pjrt",
];

pub fn extract_wheel_package_name(name: &str) -> Option<String> {
    let mut parts = name.splitn(3, '-');
    let package = parts.next()?;
    parts.next()?;
    parts.next()?;
    Some(package.replace('_', "-").to_ascii_lowercase())
}

pub fn extract_wheel_version(name: &str) -> Option<&str> {
    let mut parts = name.splitn(3, '-');
    parts.next()?;
    let version = parts.next()?;
    parts.next()?;
    Some(version)
}

pub fn parse_expected_wheel_versions(wheel_dir: &Path) -> Result<BTreeMap<String, String>, String> {
    if !wheel_dir.exists() {
        return Err(format!("Wheel directory does not exist: {}", wheel_dir.display()));
    }
    let mut names = fs::read_dir(wheel_dir)
        .map_err(|error| error.to_string())?
        .filter_map(Result::ok)
        .filter(|entry| entry.path().extension().is_some_and(|ext| ext == "whl"))
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .collect::<Vec<_>>();
    names.sort();

    let mut versions: BTreeMap<String, String> = BTreeMap::new();
    for name in names {
        let Some(package) = extract_wheel_package_name(&name) else { continue };
        if !SUPPORTED_PACKAGES.contains(&package.as_str()) { continue }
        let Some(version) = extract_wheel_version(&name) else {
            return Err(format!("Could not extract a wheel version from {name}"));
        };
        if version.is_empty() {
            return Err(format!("Could not extract a wheel version from {name}"));
        }
        if let Some(previous) = versions.get(&package).filter(|previous| previous.as_str() != version) {
            return Err(format!("Found conflicting versions for package {package}: {previous} vs {version}"));
        }
        versions.insert(package, version.to_owned());
    }
    if versions.is_empty() {
        return Err(format!("No supported JAX wheels were found in {}", wheel_dir.display()));
    }
    Ok(versions)
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Options { pub wheel_dir: PathBuf, pub pretty: bool }

pub fn parse_args<I, S>(args: I) -> Result<Options, String>
where I: IntoIterator<Item = S>, S: Into<String> {
    let mut wheel_dir = PathBuf::from("dist");
    let mut pretty = false;
    let mut args = args.into_iter().map(Into::into);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--pretty" => pretty = true,
            "--wheel-dir" => wheel_dir = args.next().ok_or("argument --wheel-dir: expected one argument")?.into(),
            value if value.starts_with("--wheel-dir=") => wheel_dir = value[12..].into(),
            value => return Err(format!("unrecognized arguments: {value}")),
        }
    }
    Ok(Options { wheel_dir, pretty })
}

pub fn render(options: &Options) -> Result<String, String> {
    let versions = parse_expected_wheel_versions(&options.wheel_dir)?;
    let value = serde_json::to_string(&versions).map_err(|error| error.to_string())?;
    if options.pretty {
        serde_json::to_string_pretty(&versions).map_err(|error| error.to_string())
    } else {
        Ok(value)
    }
}

#[cfg(not(test))]
fn main() {
    let options = match parse_args(std::env::args().skip(1)) {
        Ok(options) => options,
        Err(error) => { eprintln!("{error}"); std::process::exit(2); }
    };
    match render(&options) {
        Ok(json) => println!("{json}"),
        Err(error) => { eprintln!("{error}"); std::process::exit(1); }
    }
}
