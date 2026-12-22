//! Rust port of the generated-stub normalizer.

use std::io;
use std::path::Path;

pub fn normalize(content: &str, jaxlib_build: bool) -> String {
    let mut content = content
        .replace("mlir._mlir_libs._mlir.ir", "mlir.ir")
        .replace("_mlir.ir", "mlir.ir");
    if jaxlib_build {
        content = content.replace("mlir.ir", "jaxlib.mlir.ir");
    }
    content = content
        .replace("import jaxlib.mlir.ir", "from jaxlib.mlir import ir")
        .replace("import mlir.ir", "from mlir import ir")
        .replace("jaxlib.mlir.ir.", "ir.")
        .replace("mlir.ir.", "ir.");

    let had_trailing_newline = content.ends_with('\n');
    let mut seen_import = false;
    let mut lines = Vec::new();
    let mut classmethod = false;
    for line in content.lines() {
        if line == "from mlir import ir" || line == "from jaxlib.mlir import ir" {
            if seen_import {
                continue;
            }
            seen_import = true;
        }
        if line.trim() == "@classmethod" {
            classmethod = true;
        } else if classmethod && line.contains("def ") && line.contains("-> object:") {
            classmethod = false;
        }
        let line = if classmethod && line.contains("def ") && line.contains("-> object:") {
            line.replace("-> object:", "-> Self:")
        } else {
            line.to_owned()
        };
        lines.push(line);
    }
    content = lines.join("\n");
    if had_trailing_newline {
        content.push('\n');
    }

    if content.contains("-> Self") && !content.lines().any(|line| {
        line.starts_with("from typing import") && line.contains("Self")
    }) {
        let mut inserted = false;
        let mut lines = Vec::new();
        for line in content.lines() {
            if !inserted && line.starts_with("from typing import") {
                lines.push(format!("{line}, Self"));
                inserted = true;
            } else {
                lines.push(line.to_owned());
            }
        }
        content = lines.join("\n");
        if had_trailing_newline {
            content.push('\n');
        }
        if !inserted {
            content = format!("from typing import Self\n\n{content}");
        }
    }

    if !content.contains("_mlir.") {
        content = content
            .lines()
            .filter(|line| *line != "import _mlir")
            .collect::<Vec<_>>()
            .join("\n");
        if had_trailing_newline {
            content.push('\n');
        }
    }
    content
}

pub fn normalize_files(paths: &[impl AsRef<Path>], jaxlib_build: bool) -> io::Result<()> {
    for path in paths {
        let path = path.as_ref();
        let content = std::fs::read_to_string(path)?;
        std::fs::write(path, normalize(&content, jaxlib_build))?;
    }
    Ok(())
}

pub fn main() -> io::Result<()> {
    let mut args = std::env::args().skip(1);
    let mut files = Vec::new();
    let mut jaxlib_build = false;
    while let Some(arg) = args.next() {
        if arg == "--jaxlib-build" {
            jaxlib_build = true;
        } else {
            files.push(arg);
        }
    }
    normalize_files(&files, jaxlib_build)
}
