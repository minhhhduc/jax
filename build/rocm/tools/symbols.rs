//! Rust replacement for `jax/build/rocm/tools/symbols.py`.

use std::io;
use std::path::Path;
use std::process::Command;

pub fn parse(version: &str) -> Result<(u32, u32), std::num::ParseIntError> {
    let mut parts = version.split('.');
    Ok((parts.next().unwrap_or_default().parse()?, parts.next().unwrap_or_default().parse()?))
}

pub fn highest_for_text(output: &str) -> Option<(u32, u32)> {
    output.lines().filter_map(|line| {
        let start = line.find("(GLIBC_")? + 7;
        let end = line[start..].find(')')? + start;
        parse(&line[start..end]).ok()
    }).max()
}

pub fn highest_for_file(path: &Path) -> io::Result<(u32, u32)> {
    let path = path.display().to_string();
    let output = Command::new("objdump").args(["-T", path.as_str()]).output()?;
    if !output.status.success() { return Err(io::Error::new(io::ErrorKind::Other, "objdump failed")); }
    highest_for_text(&String::from_utf8_lossy(&output.stdout)).ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "no GLIBC symbol version found"))
}

pub fn main() -> io::Result<()> {
    let path = std::env::args_os().nth(1).ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "missing object file"))?;
    println!("{}: {:?}", path.to_string_lossy(), highest_for_file(path.as_ref())?);
    Ok(())
}
