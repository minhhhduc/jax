[Index](README.md) | [Requirements](../requirements.md)

# Source paths follow JAX

Upstream paths below are relative to the cloned repository root `./jax/`; Rust paths are relative to this repository's root. Map the Python `jax/` package to `src/`, preserving names and subdirectory structure. Areas outside the main package retain corresponding directories at the repository root.

| Upstream path | Corresponding Rust path |
| --- | --- |
| `jax/__init__.py` | `src/lib.rs` |
| `jax/_src/api.py` | `src/_src/api.rs` |
| `jax/_src/core.py` | `src/_src/core.rs` |
| `jax/_src/interpreters/ad.py` | `src/_src/interpreters/ad.rs` |
| `jax/_src/interpreters/batching.py` | `src/_src/interpreters/batching.rs` |
| `jax/numpy/__init__.py` | `src/numpy/mod.rs` |
| `jax/_src/numpy/lax_numpy.py` | `src/_src/numpy/lax_numpy.rs` |
| `tests/api_test.py` | `tests/api_test.rs` |
| `benchmarks/api_benchmark.py` | `benchmarks/api_benchmark.rs` |
| `examples/<name>.py` | `examples/<name>.rs` |
| `build/<path>.py` | `build/<path>.rs` |
| `ci/<path>.py` | `ci/<path>.rs` |
| `jaxlib/<path>.py` | `jaxlib/<path>.rs` |
| `jax_plugins/<path>.py` | `jax_plugins/<path>.rs` |
| `jaxlib/<path>.cc` or `.h` | Preserve `jaxlib/<path>.cc` or `.h` and the native implementation |
| `jaxlib/pytree.cc` / `_jax.pytree` (R-23/R-24) | `jaxlib/_jax/rusttree.rs` (Rust-owned `RustTree` implementation; original native file unchanged) |
| `jax/experimental/array_serialization/pytree_serialization*.py` (R-24) | `src/experimental/array_serialization/rusttree_serialization*.rs` |
| Python decorators & macro facades (R-10/R-11) | `jax-macros/src/lib.rs` (attribute proc-macros re-exported at `jax::*`) and `src/macros.rs` (`jax::macros::*!` bang facade) |
| Operator overloading seam (R-08/R-26) | `src/_src/core_ops.rs` (`JaxValue`, `JaxExpr`, `jax_val` re-exported at `jax::*`) |
| Public Array/callable adapters (R-08/R-26) | `src/array.rs`, `src/api.rs`, `src/numpy/array_api.rs` (Rust ownership/signature adapters over the unchanged `_src` implementation) |

The first native PJRT slice is the `jaxlib` Cargo workspace member. Its
`native/xla/pjrt/c/pjrt_c_api.h` is an unchanged, hash-pinned XLA reference
fixture; `pjrt_c_api.rs` models only the C API table prefix needed for version
validation. Cargo-specific crate files are an explicit mapping exception, and
the complete PJRT client/function-pointer surface remains a later native
interop slice. `jaxlib/lib.rs` is its Cargo entry point; `pjrt_loader.rs`
owns OS library loading, and `pjrt_error.rs` owns the bounded native error
transport. These three native adapter modules are explicit Rust/FFI additions,
not translations of similarly named Python files. They do not replace the
required upstream-shaped `jaxlib/xla_client.rs` or other Python wrapper
translations. C fixtures under `jaxlib/native/tests/` and their Rust harnesses
under `jaxlib/tests/` verify the adapters; they are not backend implementations.

- Apply these rules recursively to all paths, including experimental modules, helpers, scripts, and Python outside the examples listed above. The `<path>` placeholders preserve relative directory trees.
- Subpackages use `mod.rs` instead of `__init__.py`. Merge `.pyi` stub definitions into the corresponding `.rs` module to avoid duplicate module names.
- Preserve corresponding API namespaces and re-exports. Keep `_src` as a separate implementation path. Mapping the package root to `src/` does not add `src` to user-facing API paths.
- Cargo manifests, build entry points, test/benchmark harnesses, and procedural macro crates are Rust-specific additions. Add them only when needed, document their mappings, and keep implementations at upstream-equivalent locations where possible.
- Export/re-export macros through the corresponding API namespaces. A procedural macro's separate crate requirement does not change the computational module hierarchy.
- Map embedded or generated Python to the corresponding source area rather than collecting it in one translation directory.
- The root `/jax/` remains an ignored reference clone and contains no Rust implementation.

## Scoped Rust implementation submodules

The exact path rules above remain the default. Under requirement R-26, a
Rust-specific implementation or helper may be split into cohesive submodules
when a corresponding Rust file becomes too large to maintain safely. The
upstream-shaped facade, public and internal namespaces, source-to-Rust mapping,
and re-export paths must remain recognizable; the split must not regroup
unrelated upstream modules or create a second public API. Keep visibility as
narrow as possible, keep function and function-like macro forms on one shared
implementation, and use the smallest established Rust-specific seam required
by Cargo, procedural macros, or the implementation itself. This scoped
exception does not authorize speculative abstraction, global restructuring, or
changes to preserved native code.

Current R-26 helper submodules:

* `src/_src/interpreters/mlir.rs` remains the upstream-shaped MLIR lowering
  facade. `src/_src/interpreters/mlir/lapack.rs` owns the CPU LAPACK custom-call
  lowering, while `array_ops.rs`, `elementwise.rs`, and `indexing.rs` own the
  corresponding `emit_eqn` arm groups.
* `src/_src/api.rs` remains the upstream-shaped API facade; `src/_src/api/jit.rs`, `transforms.rs`, `ad_rules.rs`, and `batch_rules.rs` are R-26 implementation submodules.
* `src/_src/lax/mod.rs` and `src/_src/lax/control_flow/mod.rs` mirror the
  upstream package `__init__.py` re-exports; `src/lax/mod.rs` mirrors
  `jax/lax/__init__.py` and re-exports the translated `_src::lax` modules.
* Transcribed algorithms such as LAPACK/Eigen/FFT kernels stay in the
  preserved native backend/FFI path, not in Rust `ndarray_host` helpers (R-29).
* The custom `src/_src/ndarray_host.rs` engine is legacy and must not gain new
  users; approved reference/test host values use `ndarray` (R-21/R-29), and
  translated JAX modules must not depend on a host-array execution backend.

## Current layout and proposed Rust tree

```text
./
  .gitignore
  docs/
    requirements.md
    architectures/
      README.md
  src/          # proposed: corresponds to upstream jax/ package
    lib.rs      # corresponds to jax/__init__.py
    _src/
    numpy/
    scipy/
    lax/
    experimental/
  tests/        # proposed: corresponds to upstream tests/
  benchmarks/   # proposed: corresponds to upstream benchmarks/
  examples/     # proposed: corresponds to upstream examples/
  build/        # proposed: translate Python; preserve non-Python components
  ci/           # proposed: corresponds to upstream ci/
  jax-macros/   # Rust procedural macro crate for #[jax::*] and #[register_rusttree_*] attributes
  jaxlib/       # Rust wrappers (including _jax/rusttree.rs) and preserved native implementations
  jax_plugins/  # proposed: corresponds to upstream jax_plugins/
  jax/          # upstream reference clone; gitignored
  .gitnexus/    # local indexes, registry, and query results; gitignored
  .degraph/     # local graphs and query results; gitignored
```

This tree illustrates the main branches without limiting translation scope. Translation has started with Cargo package `rust-jax`, library name `jax`, edition 2024, and the upstream-shaped `src/` tree. Other branches are created as their files are translated; see [translation progress](../migration/progress.md). Monitoring uses pure-Rust `num-bigint` to preserve Python integer range. Native binding details, backend/platform support, and the eventual crate split remain to be designed and verified.
