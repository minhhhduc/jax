# Requirements: JAX for Rust

Status: translating all Python to Rust without using Python is confirmed. On 2026-12-19 the user switched the initial real native backend target priority (Q-04) to Linux/WSL2 CPU first (to avoid the Windows MSVC/clang-cl and missing-export blockers on unchanged XLA build files), keeping Windows CPU in scope for later. Note: in this Windows shell session `wsl --status` reports `Ubuntu` (WSL 2), while `wsl --list --verbose` returned `Wsl/E_ACCESSDENIED`, so WSL execution still requires a shell/environment with WSL access. Diagnostic process termination for malformed PJRT callback-error factories remains confirmed (Q-06). The composable public Rust API/operator facade (R-08), attribute and bang transformation macros (R-10/R-11), and the Rust-owned `PyTree` -> `RustTree` naming migration (R-24) are implemented while preserving upstream `/jax/` attribution and unchanged native C/C++ files.

Architecture documentation: [docs/architectures](architectures/README.md).

## Objective

Build JAX for Rust by translating all Python code within the baseline JAX scope into Rust, including public APIs and internal implementations. Preserve the native C/C++ implementations and other non-Python components. Replace the connection from Python APIs to native code with a connection from Rust APIs to native code.

This repository does not use Python: no Python runtime, embedded interpreter, bridge that calls Python, or Python scripts for building, testing, benchmarking, or operating the Rust implementation. The upstream clone in `/jax/` is ignored reference source, not an executable or distributed component of the Rust implementation.

Keep API names, namespaces, parameters, operators, and transformation composition as close as possible to JAX's Python syntax within Rust's constraints. Where equivalent expressions are impossible, document the differences and alternatives. Exact Python syntax is not promised.

Map Python decorators to Rust attribute macros. Function APIs provide both function and macro forms, with macros sharing the implementation used by functions.

The Rust directory, file, and module hierarchy must follow upstream JAX. Preserve names and parent-child relationships, adapting only what Rust/Cargo requires. Do not regroup the source into a different directory architecture.

The final target covers the entire agreed API scope, beyond a subset such as `jit`, `grad`, and `vmap`. Incremental implementation is allowed, but missing functionality must remain explicit.

## Reference source

- Upstream: https://github.com/jax-ml/jax.
- Reference checkout: `../jax/`, relative to `docs/`.
- Baseline release: [JAX 0.12.1](https://github.com/jax-ml/jax/releases/tag/jax-v0.12.1), tag `jax-v0.12.1`.
- Analyzed commit: `f89b64d60e936e8612f15d8d5dd0c0003d5007fb`.
- The reference checkout is detached at the release tag to avoid following development-branch changes.
- The upstream clone is excluded by `/jax/` in `.gitignore`. Do not implement the Rust port in that directory.
- When changing the upstream baseline, update the documentation and reassess compatibility. New upstream APIs are not automatically supported.

## Confirmed requirements

| ID | Requirement |
| --- | --- |
| R-01 | Translate all baseline JAX Python into Rust: public/internal APIs, experimental APIs, wrappers, plugins, tests, executable fixtures, build logic, CI scripts, tools, benchmarks, and examples. |
| R-02 | Preserve non-Python components and native implementations. Keep original JAX/XLA native C/C++, headers and build files unchanged; do not patch them to force compiler compatibility or rewrite backend algorithms in Rust. The user-approved Rust PyTree equivalent in R-23 is a narrowly scoped exception for the Python-coupled tree layer. If the selected toolchain cannot build the unchanged native code, report the concrete incompatibility before choosing a workaround. |
| R-03 | Python wrappers that handle arguments, types, tracing, or orchestration require Rust equivalents. Calling native code does not place an entire wrapper outside the translation scope. |
| R-04 | Keep upstream reference source separate from the project's implementation. |
| R-05 | Store analysis data in `/.gitnexus/` and `/.degraph/` at the workspace root, outside `/jax/`. |
| R-06 | Connect Rust APIs to native C/C++ through Rust bindings/FFI, without going through Python APIs, CPython, or Python bindings. |
| R-07 | The Rust implementation's build, tests, benchmarks, tools, and runtime must not require Python. Replace Python dependencies needed for those tasks with alternatives that do not use Python. |
| R-08 | Keep API usage and syntax as close to upstream Python as Rust allows while preserving behavior. Document every difference required by the language. |
| R-09 | Do not exclude a Python subsystem from the final target because translation is difficult. Track untranslated parts as incomplete rather than silently removing them from scope. |
| R-10 | Function APIs provide both functions and function-like macros, such as `jax::jit(f)` and `jax::jit!(f)`. APIs used as Python decorators also provide attribute macros, such as `#[jax::jit]`. |
| R-11 | Function/macro forms with equivalent inputs and configuration share logic and preserve behavior, options, and transformation composition. Verify application order for stacked decorators/macros. |
| R-12 | Preserve upstream-like paths throughout translated code: public/internal modules, tests, tools, benchmarks, examples, plugins, and documentation. Map the Python `jax/` package to the Rust crate's `src/` to keep it separate from the `/jax/` clone, preserving package-relative paths. |
| R-13 | Map `.py` files to `.rs` files with the same base name. Map `jax/__init__.py` to `src/lib.rs`, and subpackage `__init__.py` files to `mod.rs`. Exceptions required by Cargo, procedural macros, or embedded data must have explicit mappings and preserve upstream API namespaces. |
| R-14 | Use upstream graphs parsed by depgraph and GitNexus to support translation: inspect definitions, callers/callees, dependencies, execution flows, and related tests, then compare them with the Rust equivalents. Check graph coverage and freshness before use. |
| R-15 | Use GitNexus to support inspection of this repository's Rust code, excluding all of `/jax/`. Keep the Rust index separate from the upstream JAX index and do not overwrite reference data. |
| R-16 | Use depgraph's persisted states for translation progress: `active` means translation or verification remains; `deactive` means the entire affected owned subtree is translated and verified. Inspect subtree/edge effects before updates and preserve baseline evidence separately from mutable working graphs. |
| R-17 | Delegate bounded source-file translations to subagents with the owned file, source-to-Rust path mapping, verification contract, and only the dependency context needed for correctness. Use GitNexus for targeted searches instead of supplying the full repository context. |
| R-18 | Declare the project complete only when the full Python inventory is covered, every node of the full-scope depgraph working graph is deactive, and a current Rust-only GitNexus check/review has no unresolved findings. Rust builds and behavior tests must also pass; a partial graph, filtered index, stub, or blanket state change cannot satisfy completion. |
| R-19 | When the handling of a source construct or dependency is unresolved, ask the user before choosing a solution. This explicitly includes imports such as NumPy: do not silently remove them, select a replacement library, or change their behavior. Keep dependent work pending while continuing independent work. Existing source-defined, established technical decisions remain usable. |
| R-20 | The Rust JAX implementation must be independent of external NumPy; porting the NumPy library is outside this project. JAX's own `jax.numpy` remains fully in scope and must preserve JAX tracing, transformation, and native execution behavior. Investigate individual external-NumPy usages in JAX to preserve their required behavior without adding a NumPy runtime; ask the user when the handling is unresolved. |
| R-21 | For the external NumPy host-array operations used by `mesh_utils.py`, use Rust `ndarray` for the array operations and a thin `DeviceGrid` wrapper for JAX-specific identity, provider, and compatibility behavior. Reuse ndarray reshape, transpose, views, strides, and indexing instead of writing a new array engine. Preserve source view/copy behavior, device identity, errors, conversion order, and integer arithmetic semantics through the wrapper. This user-approved boundary does not port or require NumPy, replace `jax.numpy`, or implement a traced JAX array or native backend. |
| R-22 | Use the existing GCC/G++ Windows GNU toolchain for the initial Windows CPU investigation/build. Do not install or silently substitute Visual Studio/MSVC/Windows SDK or another platform/compiler. Native source edits and unapproved compatibility shims are not a fallback; investigate and ask when unchanged-source compatibility is unresolved. |
| R-23 | Implement an equivalent PyTree layer in Rust without Python, as authorized by the user on 2026-12-14. Preserve baseline registry, flatten/unflatten, tree-definition, identity, ordering and error behavior. Keep the original PyTree C/C++ files and all XLA/PJRT backend algorithms unchanged. This exception does not authorize rewriting other native subsystems. |
| R-24 | After the entire baseline translation is finished, rename PyTree to RustTree in the Rust-owned implementation and API as the final plan task. Keep PyTree naming during translation. Preserve original upstream/native files and reference attribution, update affected Rust exports, macros, callers, tests and documentation consistently, and repeat final acceptance checks after the naming migration. |
| R-25 | Separate the nanobind/CPython coupling out of the configuration path as authorized by the user on 2026-12-14: provide the global plus thread-local algorithm in a nanobind-free native core, publish a thin C ABI over it, and connect Rust through that ABI. Because `/jax/` is an unversioned embedded checkout, the core lives in the tracked `jaxlib/native/config` tree and reproduces the pinned algorithm; upstream native files stay unmodified. XLA/PJRT backend algorithms and all other native subsystems stay unchanged. |
| R-26 | Rust-specific machinery that must be implemented rather than translated may use cohesive Rust-owned implementation/helper submodules when files become large. The upstream-corresponding public/internal facade and API namespaces must remain recognizable, source-to-Rust mappings must remain explicit, visibility must stay narrow, shared function and macro logic must remain unified, and this is not permission for speculative abstraction, global restructuring, or native rewrites. |
| R-27 | For nanobind-coupled native caches, the user confirmed that the existing C++ algorithm must remain a Python-free tracked core connected to Rust through a thin C ABI. Original upstream files and native algorithms remain unchanged; Rust must not rewrite the cache algorithm or add a Python dependency. |
| R-28 | Accept the current Rust-equivalent `PartitionSpec` in `src/_src/partition_spec.rs`, including its `String` mesh-axis domain and Rust canonicalization of the pinned native rules, as the bounded exception authorized on 2026-12-24 for issue #52, analogous to R-23; preserve upstream C++ and do not extend this exception to other native helpers. |
| R-29 | Use the existing Rust `ndarray` crate (per R-21) and existing numerical/FFI crates for external-NumPy/reference/test host values instead of inventing a new host-array engine or reimplementing NumPy/backend algorithms. `ndarray_host`-style execution is not an execution path for translated JAX operations; `jax.numpy`, `jax.lax`, `jax.scipy`, `jax.nn`, and `jax.random` modules must call the translated primitives and lower through StableHLO/PJRT or native FFI. Missing native lowering is an explicit provider/backend gap, not a host fallback. |
| R-30 | Match Python JAX 0.12.1 logic exactly, including promotion, argument order, defaults, aliasing, dtype/shape rules, errors and transformation composition. Do not add behavior, wrappers, fused paths, host-only shortcuts, or logic not defined by the pinned source. Test expectations and golden fixtures must follow the source-derived generation rules; never edit tests or fixtures to fit current Rust behavior. Parity mismatches fail honestly. |

## Functional areas to inventory

The following areas must be checked against the baseline. This is not a complete API inventory:

- Arrays, shapes, dtypes, type promotion, and tree structures.
- Primitives, tracing, the Jaxpr program representation, and transformation rules.
- `jit`, `grad`, `value_and_grad`, JVP/VJP, `vmap`, and transformation composition.
- Numerical APIs including `jax.numpy`, `jax.scipy`, `jax.lax`, random, and neural networks.
- Devices, data transfers, sharding, distributed execution, and configuration.
- Lowering, compilation, caching, and native backend orchestration.
- Custom derivatives, callbacks, extensions, and all experimental APIs.
- Python modules in `jaxlib` and plugins. Do not exclude them merely because they are outside the `jax` package.
- Tests, helpers, fixtures with Python logic, build/CI tools, benchmarks, examples, and utility scripts.
- Python embedded in notebooks, documentation, templates, or generated code also requires Rust equivalents. Reference documentation may retain upstream examples for comparison, but must not execute them using Python.

"All Python" refers to baseline JAX code and behavior, not rewriting every external Python library. Any behavior supplied by a Python dependency that the Rust implementation needs must be replaced by Rust or a native interface that does not depend on Python.

Distinguish external NumPy (`import numpy as np`) from JAX's own
`jax.numpy` (`import jax.numpy as jnp`). The latter is part of the full JAX
API translation scope, including tracing and transformation behavior. The
investigation of individual external NumPy usages does not remove `jax.numpy`
from scope or authorize replacing its operations with host NumPy behavior.
Resolve import provenance rather than classifying operations by alias alone.

## Proposed verification approach

The following criteria are proposals to finalize alongside the design:

1. Maintain an upstream-to-Rust API mapping with implementation status and accepted differences.
2. Use baseline source, specifications, and existing expected data as references for results, shapes, dtypes, errors, and transformation behavior. Translate test logic into Rust. Do not run Python JAX or use a Python oracle in this repository's tests/CI. Record missing reference data and obtain it through methods that do not use Python.
3. Test transformation combinations such as `jit(grad(f))` and `vmap(grad(f))`, as well as individual APIs.
4. Define numerical tolerances by dtype, operation, and backend. Do not assume all results must be bitwise identical.
5. Document dynamic Python behavior that cannot yet be represented in Rust. Do not silently omit it or change its behavior.
6. Verify complete flows from Rust APIs to native backends and back on each selected platform.
7. Inventory `.py` files, embedded Python, and generated code. Every item needs a Rust mapping and status. Incremental delivery does not reduce the final scope.
8. Verify the Rust build, tests, and runtime in an environment without Python. Native components that require CPython are integration blockers, not grounds for falling back to Python.
9. Compare corresponding function, function-like macro, and attribute macro forms for results, shapes, dtypes, configuration, and transformation combinations. Add compilation checks for valid/invalid macro syntax, distinguishing compile-time syntax errors from runtime data errors.
10. Check path mappings against the upstream tree: preserve modules and directory relationships, and justify structural differences required by Rust/Cargo. The responsibility groups in the architecture do not authorize reorganizing the source tree.
11. For each translated part, compare upstream graph symbols and relationships with Rust symbols, recording dependencies, callers, and tests that remain untranslated. Relationships may pass through wrappers, macros, or adapters; the graphs need not match node for node or edge for edge.
12. Once Rust code exists, create/update a separate GitNexus index for this repository and verify that it contains no files under `/jax/`. Use the graph to support caller/callee inspection, change impact analysis, and Rust execution-flow tracing. Cross-check results against source and executable tests.

## Confirmed platform and native error decisions

| ID | User decision | Impact |
| --- | --- | --- |
| Q-04 | On 2026-12-19 the user switched the initial real native backend target priority from Windows CPU directly to **Linux/WSL2 CPU** first (Option 2), keeping Windows CPU in scope for later. The earlier 2026-12-13 MSYS2 MinGW GCC/G++ decision remains historical evidence for Windows. | Unblocks the standard XLA Linux ELF target `//xla/pjrt/c:pjrt_c_api_cpu_plugin.so` without requiring Windows export patches or MSVC/`clang-cl`. Unchanged native sources remain required. In this shell session `wsl --list --verbose` returned `Wsl/E_ACCESSDENIED`, so executing the Linux/WSL2 native build still requires a shell with WSL access. |
| Q-06 | If a native PJRT callback cannot materialize an error because its factory is absent or invalid, terminate the process with a diagnostic; confirmed on 2026-12-13. | Do not return null as false success or invent a foreign error allocator. The client/device branch can proceed to fresh integration verification under this policy; the decision alone is not technical or backend acceptance. |
| Q-07 | The user permits an equivalent Rust PyTree layer, confirmed on 2026-12-14, followed by renaming PyTree to RustTree only after the full translation is finished. | Resolves the Python-coupled PyTree boundary in issue #13 under R-23. Both the Rust tree implementation (R-23) and the R-24 `PyTree`-to-`RustTree` naming migration across Rust-owned modules, exports, macros, callers, tests, and documentation are implemented while preserving original native `PyTree` files, C ABI boundaries, wire literals, and upstream attribution. |
| Q-08 | For the nanobind-coupled native configuration boundary, the user selected on 2026-12-14 to split the native core away from nanobind and connect Rust through a C ABI, explicitly permitting edits to `jax/jaxlib/config.h` and `config.cc`. | Resolves the boundary question under R-25. The permission could not be used as written: `/jax/` is ignored and embedded, so files staged inside it are not versioned. The tracked `jaxlib/native/config` core carries the algorithm instead, and the upstream nanobind layer is left untouched. Connecting the Rust option registry remains a separate translation task. |

Resolved Q-05 scope: the user confirmed that external NumPy is not to be
ported and Rust JAX must stand independently of it, while `jax.numpy` must
exist in full. The earlier NumPy-wide implementation alternatives are
superseded by R-20. Individual unresolved host-value/coercion operations still
require source investigation and a concrete question before choosing their
handling. R-21 selects Rust `ndarray` with a thin DeviceGrid/provider wrapper
for host mesh-array operations; this is separate from `jax.numpy` execution.

Confirmed: no Python, translation of all Python, an upstream-like path structure, APIs close to Python, and parallel function/macro forms with attribute macros for decorators. The top-level public API facade, `JaxValue`/`JaxExpr` operator overloading, and attribute/bang macro syntax are implemented (see [APIs and macros](architectures/api-macros.md)); remaining dynamic Python representations and performance commitments remain open.
