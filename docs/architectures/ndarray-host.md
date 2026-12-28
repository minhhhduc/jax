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

