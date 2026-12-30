//! Boundary fence for issue #911: the Pallas HLO interpreter is a reference
//! interpreter over host values, never a public execution fallback.
//!
//! The decision is recorded in `docs/architectures/ndarray-host.md`
//! ("Pallas HLO reference-interpreter boundary"). The contract is
//! architectural -- "public execution does not reach the host evaluator or the
//! Pallas interpreter" -- so it is enforced as a source call-site audit:
//! a behavioral probe can only sample paths, while one new
//! `eval_primitive_host` call site in a public module silently reintroduces
//! the host-eval fallback for every execution that flows through it.
//!
//! Failing these tests means the boundary moved. Extending it is allowed, but
//! requires updating the decision record and the pinned call sites together.

use std::fs;
use std::path::{Path, PathBuf};

use jax::_src::core::SourceErrorClass;
use jax::_src::ndarray_host::{NdArrayStorage, NdArrayValue};
use jax::_src::pallas::hlo_interpreter::{
    eval_jaxpr_recursive, kernel_to_hlo_jaxpr, pallas_call_hlo_interpret,
};
use jax::Array;

const HOST_EVALUATOR: &str = "eval_primitive_host";

/// Files whose production code may reach the host reference evaluator, with
/// the exact number of code lines that reference it.
///
/// - `src/_src/lax/eval/mod.rs`: the evaluator definition itself (port seam).
/// - `src/_src/pallas/hlo_interpreter.rs`: the Pallas reference interpreter
///   (`dynamic_slice`/`dynamic_update_slice` block-body interpretation).
const HOST_EVALUATOR_CALL_SITES: &[(&str, usize)] = &[
    ("src/_src/lax/eval/mod.rs", 1),
    ("src/_src/pallas/hlo_interpreter.rs", 2),
];

/// Public execution modules: public eager arrays, `jax.numpy`, `jax.jit`
/// lowering, PJRT dispatch, and the StableHLO lowering helpers.
const PUBLIC_EXECUTION_FILES: &[&str] = &[
    "src/array.rs",
    "src/numpy/mod.rs",
    "src/numpy/array_api/mod.rs",
    "src/numpy/array_api/aliases.rs",
    "src/numpy/array_api/elementwise.rs",
    "src/numpy/array_api/operands.rs",
    "src/numpy/array_api/ops.rs",
    "src/numpy/lax_numpy.rs",
    "src/numpy/linalg.rs",
    "src/numpy/fft.rs",
    "src/_src/numpy/lax_numpy/mod.rs",
    "src/_src/numpy/lax_numpy/array_ops.rs",
    "src/_src/numpy/lax_numpy/extras_into.rs",
    "src/_src/api/jit.rs",
    "src/_src/dispatch.rs",
    "src/_src/interpreters/mlir/array_ops.rs",
    "src/_src/interpreters/mlir/elementwise.rs",
    "src/_src/interpreters/mlir/indexing.rs",
];

/// Symbols that only the reference interpreter layer may define or reference.
const PALLAS_INTERPRETER_SYMBOLS: &[&str] = &[
    "pallas_call_hlo_interpret",
    "kernel_to_hlo_jaxpr",
    "eval_jaxpr_recursive",
];

fn manifest_dir() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

fn collect_rust_sources(dir: &Path, out: &mut Vec<PathBuf>) {
    let entries = fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", dir.display()));
    for entry in entries {
        let path = entry.expect("readable directory entry").path();
        if path.is_dir() {
            collect_rust_sources(&path, out);
        } else if path.extension().is_some_and(|ext| ext == "rs") {
            out.push(path);
        }
    }
}

fn rust_sources(dir: &Path) -> Vec<PathBuf> {
    let mut sources = Vec::new();
    collect_rust_sources(dir, &mut sources);
    sources.sort();
    sources
}

fn relative_path(root: &Path, path: &Path) -> String {
    path.strip_prefix(root)
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/")
}

fn source_text(path: &Path) -> String {
    fs::read_to_string(path).unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()))
}

/// 0-based line indices whose code (comments stripped) references `needle`.
fn code_reference_lines(text: &str, needle: &str) -> Vec<usize> {
    text.lines()
        .enumerate()
        .filter(|(_, line)| line.split("//").next().unwrap_or("").contains(needle))
        .map(|(index, _)| index)
        .collect()
}

fn cfg_test_line(text: &str) -> Option<usize> {
    text.lines()
        .position(|line| line.trim_start().starts_with("#[cfg(test)]"))
}

fn read_source(path: &Path) -> String {
    if path.is_file() {
        source_text(path)
    } else {
        panic!("fenced file {} is missing", path.display())
    }
}

#[test]
fn host_evaluator_stays_out_of_public_execution() {
    let root = manifest_dir();
    let sources = rust_sources(&root.join("src"));
    assert!(
        sources.len() > 100,
        "source audit found only {} files under src/",
        sources.len()
    );

    let mut problems = Vec::new();
    for path in &sources {
        let rel = relative_path(root, path);
        let text = source_text(path);
        let lines = code_reference_lines(&text, HOST_EVALUATOR);
        if lines.is_empty() {
            continue;
        }
        if let Some((_, expected)) = HOST_EVALUATOR_CALL_SITES
            .iter()
            .find(|(file, _)| *file == rel)
        {
            if lines.len() != *expected {
                problems.push(format!(
                    "{rel}: {} code references to {HOST_EVALUATOR}, decision record pins {expected}. \
                     Host evaluation may only grow through an explicit update of \
                     docs/architectures/ndarray-host.md and this test.",
                    lines.len()
                ));
            }
            continue;
        }
        // Test-only modules appended to a source file or split into `tests.rs` may use the evaluator.
        if rel.ends_with("/tests.rs") {
            continue;
        }
        if let Some(cfg) = cfg_test_line(&text) {
            if lines[0] >= cfg {
                continue;
            }
        }
        problems.push(format!(
            "{rel}:{}: production code references {HOST_EVALUATOR} outside the reference/\
             interpreter layers",
            lines[0] + 1
        ));
    }

    assert!(
        problems.is_empty(),
        "Pallas host-eval boundary broken (see docs/architectures/ndarray-host.md):\n{}",
        problems.join("\n")
    );
}

#[test]
fn public_execution_does_not_reference_the_pallas_interpreter() {
    let root = manifest_dir();
    let mut problems = Vec::new();
    for rel in PUBLIC_EXECUTION_FILES {
        let text = read_source(&root.join(rel));
        let mut symbols: Vec<&str> = vec![HOST_EVALUATOR];
        symbols.extend_from_slice(PALLAS_INTERPRETER_SYMBOLS);
        for symbol in symbols {
            if let Some(line) = code_reference_lines(&text, symbol).first() {
                problems.push(format!("{rel}:{}: {symbol}", line + 1));
            }
        }
    }

    assert!(
        problems.is_empty(),
        "public execution modules must not reach host evaluation or the Pallas interpreter:\n{}",
        problems.join("\n")
    );
}

#[test]
fn pallas_interpreter_entry_points_stay_inside_the_reference_layer() {
    let root = manifest_dir();
    let mut problems = Vec::new();
    for path in rust_sources(&root.join("src")) {
        let rel = relative_path(root, &path);
        if rel.starts_with("src/_src/pallas/") || rel.starts_with("src/pallas/") {
            continue;
        }
        let text = source_text(&path);
        let cfg = cfg_test_line(&text);
        for symbol in PALLAS_INTERPRETER_SYMBOLS {
            for line in code_reference_lines(&text, symbol) {
                if cfg.is_some_and(|cfg| line >= cfg) {
                    continue;
                }
                problems.push(format!("{rel}:{}: {symbol}", line + 1));
            }
        }
    }

    assert!(
        problems.is_empty(),
        "the Pallas HLO interpreter is a reference interpreter; no module outside \
         src/_src/pallas may reference its entry points:\n{}",
        problems.join("\n")
    );
}

#[test]
fn pallas_interpreter_reports_the_native_boundary() {
    for (name, result) in [
        ("pallas_call_hlo_interpret", pallas_call_hlo_interpret()),
        ("kernel_to_hlo_jaxpr", kernel_to_hlo_jaxpr()),
        ("eval_jaxpr_recursive", eval_jaxpr_recursive()),
    ] {
        let error = result.expect_err("the reference interpreter has no execution path yet");
        assert_eq!(
            error.source_class(),
            Some(SourceErrorClass::NotImplementedError),
            "{name}: {error}"
        );
    }
}

#[test]
fn public_eager_execution_never_falls_back_to_host_evaluation() {
    let plugin_configured = ["PJRT_CPU_PLUGIN_PATH", "JAX_PJRT_PLUGIN_PATH"]
        .into_iter()
        .filter_map(std::env::var_os)
        .any(|path| !path.is_empty() && std::path::Path::new(&path).exists());
    let operand = Array::from_host(NdArrayValue::from_vec_f32(vec![-1.0, 2.5]));
    let outcome =
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| jax::lax::abs(&operand)));
    match outcome {
        Ok(result) => {
            assert!(
                plugin_configured,
                "public eager execution succeeded without a PJRT plugin; public operations must \
                 lower through StableHLO/PJRT (see docs/architectures/ndarray-host.md)"
            );
            let host = result.as_host().expect("eager result must materialize");
            match host.storage() {
                NdArrayStorage::F32(values) => assert_eq!(values, &[1.0, 2.5]),
                other => panic!("unexpected abs storage: {other:?}"),
            }
        }
        Err(payload) => {
            assert!(
                !plugin_configured,
                "public eager execution failed with a PJRT plugin configured: {}",
                panic_message(payload)
            );
            let message = panic_message(payload);
            assert!(
                message.contains("requires a StableHLO/PJRT backend"),
                "public eager execution failed for an unexpected reason: {message}"
            );
        }
    }
    // The reference interpreter still refuses to execute, so it cannot be the
    // path behind a public result.
    assert!(pallas_call_hlo_interpret().is_err());
}

fn panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
    match payload.downcast::<String>() {
        Ok(message) => *message,
        Err(payload) => match payload.downcast::<&'static str>() {
            Ok(message) => (*message).to_owned(),
            Err(_) => "<non-string panic payload>".to_owned(),
        },
    }
}
