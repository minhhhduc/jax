//! Rust replacement for `jax/build/check_copyright.py`.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

pub fn check_copyright(path: impl AsRef<Path>) -> io::Result<bool> {
    let bytes = fs::read(path)?;
    let header = String::from_utf8_lossy(&bytes[..bytes.len().min(2048)]);
    Ok(header.contains("Copyright ")
        && header.contains(" The JAX Authors")
        && header.contains("Licensed under the Apache License, Version 2.0"))
}

pub fn missing_copyright(paths: impl IntoIterator<Item = PathBuf>) -> io::Result<Vec<PathBuf>> {
    paths
        .into_iter()
        .map(|path| check_copyright(&path).map(|valid| (path, valid)))
        .collect::<io::Result<Vec<_>>>()
        .map(|checked| checked.into_iter().filter_map(|(path, valid)| (!valid).then_some(path)).collect())
}

pub fn main() -> io::Result<()> {
    let paths = std::env::args_os().skip(1).map(PathBuf::from).collect::<Vec<_>>();
    let failed = missing_copyright(paths)?;
    if failed.is_empty() {
        return Ok(());
    }
    println!("Missing or incorrect copyright notice in the following files:");
    for path in failed {
        println!("  {}", path.display());
    }
    std::process::exit(1)
}

#[cfg(not(test))]
fn run() -> io::Result<()> {
    main()
}

#[cfg(not(test))]
fn main_entry() -> io::Result<()> {
    run()
}
