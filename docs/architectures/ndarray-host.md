[Index](README.md) | [Requirements](../requirements.md)

# Host values for reference and test layers

Status: approved extension of R-21, originally 2026-12-16, narrowed and
realigned by R-29 on 2026-12-28. Scope: external-NumPy operations in
`jax/_src/hashable_array.py`, `jax/_src/lax_reference.py`, and
`jax/_src/public_test_util.py`.

## Decision

Use the existing Rust `ndarray` crate (as required by R-21) and the existing
numerical/FFI crates for host/reference/test values. Do not add a second custom
host-array engine or hand-written NumPy reimplementation (`ndarray_host`-style
substrate). Wrap `ndarray` only with the thin dtype/view/ownership adapter
needed at the reference/test boundary; keep backend and JAX operation logic out
of the host-value layer.

This boundary is **not** an execution path for translated JAX operations.
`jax.numpy`, `jax.lax`, `jax.scipy`, `jax.nn`, and `jax.random` must call the
translated primitives and lower through StableHLO/PJRT or native FFI. Native
LAPACK/Eigen/FFT/convolution/random/statistical algorithms stay in the
preserved native components or their existing crates/FFI handlers; missing
native lowering is an explicit provider/backend gap, not permission to add a
host fallback or fast path.

The Pallas HLO interpreter remains a reference interpreter over host values;
its `eval_primitive_host` calls are not a public eager execution fallback and
are outside the translated public-operation path.

### Pallas HLO reference-interpreter boundary (issue #911)

Decided 2026-12-29: the Pallas HLO interpreter is a reference interpreter, not
a public execution fallback. Public eager/JIT execution never selects it, and
it is never reached when a native/StableHLO lowering is missing.

* Host evaluation seam: `src/_src/lax/eval.rs` defines `eval_primitive_host`
  (line 1512). Its module doc records that this is the port's reference
  execution path and not a replacement for PJRT/XLA lowering.
* Interpreter use: `src/_src/pallas/hlo_interpreter.rs` calls that seam only
  from `dynamic_slice` (line 147) and `dynamic_update_slice` (line 186), which
  interpret one block body over host values.
* No public entry: `initialize_output_vals`, `kernel_to_hlo_jaxpr`,
  `eval_jaxpr_recursive`, and `pallas_call_hlo_interpret`
  (`src/_src/pallas/hlo_interpreter.rs:302-326`) return `NotImplementedError`
  until the state-discharge jaxpr interpreter exists. Nothing in the public
  symbol path resolves to them; `src/_src/pallas/mod.rs` re-exports only the
  pure `initialize_output_values` helper.
* Public execution: `jax.jit` lowers through `src/_src/api/jit.rs`
  (`jit_compile_jaxpr`, line 180) and runs compiled buffers through
  `src/_src/dispatch.rs` (`execute_compiled`, line 641). `jax.numpy`/`jax.lax`
  array operations dispatch through `src/_src/numpy/lax_numpy.rs` (`apply`,
  line 48): concrete operands compile and run through XLA rather than a
  host kernel, and a missing backend is an explicit `RuntimeError`
  ("requires a StableHLO/PJRT backend"), never a host evaluation. None of
  these reference the Pallas interpreter.
* Remaining host-evaluator callers: the eager host-value wrappers for
  `bitcast_convert_type` (`src/lax/mod.rs:225`), `dynamic_slice` (`:838`),
  `dynamic_update_slice` (`:861`), and `stop_gradient` (`:1052`). Each
  evaluates its own primitive on host values; none routes through Pallas.
* Enforcement: `tests/pallas_hlo_interpreter_boundary_test.rs` fails when
  `eval_primitive_host` appears in production code outside the layers above,
  when the pinned per-file call-site counts change, or when a public execution
  module references a Pallas interpreter entry point. Its behavioral checks pin
  that the interpreter entry points keep returning `NotImplementedError` and
  that public eager execution either produces a device-backed array or fails
  with the explicit `requires a StableHLO/PJRT backend` error, never a host
  result. Growing the boundary requires updating this decision and the test
  together.
* Rationale (R-29/R-30): a missing native lowering stays an explicit
  provider/backend gap. The interpreter is opt-in reference behavior and is
  never a silent fallback chosen by public execution.

## Coverage and constraints

* Use `ndarray` arrays/views for supported numeric/bool/complex dtypes; reject
  unsupported JAX dtypes explicitly instead of silently widening.
* Preserve source shapes, dtypes, copies/views, and error behavior at the
  `hashable_array`, `lax_reference`, and `public_test_util` boundary.
* `hashable_array` hashes `(shape, dtype, tobytes())` in little-endian C order,
  matching the source.
* Reference-layer external dependencies remain governed by the existing
  decision: `scipy.special` → `so-special` 0.4.0; `opt_einsum` →
  `ndarray-einsum` 0.9.0 (over `ndarray` 0.17).
* No new hand-written host linear algebra, FFT, convolution, random, or
  statistical kernels in translated JAX modules; use the native FFI/backend or
  existing crates.

