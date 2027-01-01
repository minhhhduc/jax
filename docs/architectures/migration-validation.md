[Index](README.md) | [Requirements](../requirements.md)

# Graphs support migration and validation

| Scope | Tools | Purpose |
| --- | --- | --- |
| Upstream JAX in the `/jax/` clone | GitNexus and optional read-only depgraph | Understand the original implementation, dependencies, callers/callees, flows, and tests to translate into Rust. |
| This repository's Rust code, outside `/jax/` | GitNexus | Inspect Rust implementation structure and relationships, assess change impact, and trace execution flows. |

## Translating a Python component into Rust

1. Identify the baseline source path and symbol. Query the upstream GitNexus index with repository `jax` explicitly selected.
2. Verify the pinned checkout and graph coverage. Check source directly for opaque or missing dependencies. See [optional depgraph lookup](depgraph-navigation.md).
3. Follow callers, callees, and related tests to identify the complete translation scope. Map them to Rust paths using the repository's path rules. Perform Rust symbol, caller, context, and impact queries through the project-local GitNexus `rust-jax` index; refresh it with `.agent/skills/review-rust-jax/scripts/analyze-rust.ps1` and verify the storage path/commit/freshness before relying on results (FTS is disabled in this guarded index).
4. Once implemented, use the Rust GitNexus index to compare corresponding call paths. Identify paths through functions, macros, and FFI so structural differences between the language graphs are not mistaken for missing logic.
5. Verify with Rust builds and tests. Graphs support inspection but do not prove behavioral equivalence or numerical correctness.

## Exact behavior and test-generation rules

- Match pinned Python JAX 0.12.1 logic exactly: promotion, argument order, defaults, validation, errors, aliasing, and transformation composition; do not invent wrappers, fused paths, host shortcuts, or extra behavior (R-30).
- External-NumPy/reference/test host values use the existing Rust `ndarray` crate and existing numerical/FFI crates (R-21/R-29); do not add a custom `ndarray_host` engine or Rust reimplementations of backend kernels. Translated JAX operations execute through translated primitives → StableHLO/PJRT/native FFI; missing native lowering is an explicit provider gap.
- Golden fixtures for parity tests are generated from pinned Python JAX 0.12.1 using the recorded source-derived generator procedure and must represent `Py -> native` for the same inputs/dtypes/precision. Tests do not run Python at runtime.
- Never modify tests, assertions, tolerances, fixtures, or expectations to fit current Rust behavior. Do not add allowlists or known-gap exceptions. A mismatch must be fixed at the source-logic or fixture-generation level (with source evidence), never by weakening the test.

Depgraph is optional for read-only upstream dependency lookup. Preserve all graph states. GitHub issues and linked PRs track current work. Verify affected callers and tests against the issue acceptance criteria before closing it.

## Regenerating elementwise goldens

From the repository root with CPU JAX and jaxlib both at 0.12.1, run
`python3 tools/generate_jax_goldens.py`. This manual step is the R-07 exception.
Builds and tests consume the checked-in JSON without invoking Python.

`tests/fixtures/jax_goldens_manifest_v1.json` describes shapes, dtypes, samplers,
options and seed 1025. Like JAX's JaxTestCase, the generator initializes a
NumPy RandomState using Adler-32 of a case name, prefixed here by the seed.
Groups with a list of calls also run with two additional deterministic seeds.
Python builds the helper and bitwise groups directly from these seeds,
including compatible operand shapes and operation lists. Bitwise inputs
follow JAX's `rand_fullrange` and shift counts use `rand_int(high=8)`.
The generator follows the floating-point branches of `jax/_src/test_util.py`
(`rand_default`, `rand_positive`, `rand_nonzero`). Named edge samplers force
zeros, non-finite values or mixed signs to guarantee coverage on small shapes.
The generator evaluates the sampled inputs with Python JAX and writes the
inputs and Python results to `tests/fixtures/jax_goldens_v1.json`. Rust passes
the recorded inputs and options to its own JAX implementation on PJRT. The
comparator checks the Rust output against the recorded Python output.
For finite floats with absolute tolerance only, the maximum absolute
difference must be strictly below `atol`. With relative tolerance, each
difference must be below `atol + rtol * abs(expected)`. Failures report
the maximum absolute difference and its flat index. NaN positions and
infinity signs must agree. Outputs without a tolerance require exact equality.
Change the sampling specification and regenerate, never edit the recorded arrays.
Compare two runs byte for byte before committing. The Rust runner requires
a CPU PJRT plugin. It checks float32 values, shapes, dtypes, top-level
`make_jaxpr` primitives and exception classes and messages. Regular cases
also check the gradient of the output sum with respect to the first input.

The elementwise cases use x64 disabled. The `numeric` section enables x64 for
the float64 tests and preserves explicit float32 for SVD. It covers transpose
and broadcast_to in `lax_test.rs`, expm, trace, norm and outer in
`lax_scipy_test.rs`, and singular values in `svd_test.rs`.

The same fixture records `operator_primitives` for `tests/core_ops_test.rs`.
The generator traces five arithmetic expressions with x64 disabled and enabled.
It creates the typed array inputs before switching modes so float64 and int64
operands retain their original dtypes. The Rust test selects the corresponding
trace using the active dtype configuration.

Coverage in `tests/numpy_lax_test.rs`:

- Generated elementwise examples cover `add`, `subtract`, `multiply`,
  `true_divide`, `maximum`, `minimum`, `negative`, `abs`, `square`,
  `positive`, `sin`, `log`, `sqrt` and `floor`. Extra cases exercise
  scalars, empty arrays, NaN, infinities and invalid broadcasting.
- Generated groups also cover comparisons, logical operations, reshape,
  transpose, squeeze, expand_dims, broadcast_to, concatenate, stack and
  reductions (sum, prod, mean, max, min, any and all).
- Randomized call groups cover dot, matmul, pad, eye, cumsum, cumprod, take,
  ravel, moveaxis, swapaxes, repeat, tile, triu, tril, diag, trace, outer,
  argmin, argmax, atleast_1d/2d/3d, hstack, vstack, isnan, isinf and isfinite.
- The helpers group covers inverse hyperbolic functions, rounding, division,
  interpolation, indexing, splitting and NaN reductions. For tuple and list
  results Rust checks the output count, then compares each result in order.
- Generated cases also check selection, clipping, bit packing, partitioning,
  open meshes and float decomposition. Spacing and nextafter require exact
  float32 results, including the smallest subnormal for spacing at zero.
- Generated creation cases cover array views, fills, arange diagnostics,
  fractional steps and linspace/logspace endpoints in float32 and float64.
- For square float32 matrices, QR and SVD must also reconstruct the recorded
  input and satisfy the orthogonality checks in JAX's `tests/linalg_test.py`.
  With machine epsilon e and matrix order n, QR requires Frobenius residuals
  below 60ne for reconstruction and 10ne for orthogonality. SVD requires
  relative reconstruction error below 200e and checks both Gram matrices
  against identity with absolute and relative tolerances of 300e.
  Direct comparisons of previously shape-only decompositions additionally
  use relative tolerance ne. The generator records the limits in JSON.
- Generated statistics cases include set operations, signal processing,
  histograms, index round trips and covariance. The updates group covers
  indexed writes, complex division, integer arithmetic and cubic roots.
  Root comparisons sort both outputs before comparing real and imaginary parts.

## A separate GitNexus index for Rust

- Analyze this repository, excluding `/jax/` even while the clone exists locally. Do not accidentally exclude this repository's `/jaxlib/` or `/jax_plugins/` implementations.
- Include relevant Rust library code, macros, bindings/adapters, tests, benchmarks, examples, and tools. Check scanner configuration so default filters do not omit those areas.
- Do not analyze index/graph data or build artifacts under `/.gitnexus/`, `/.degraph/`, or `target/` as source code.
- Use a separate repository/index name, provisionally `rust-jax`, and a separate storage slot within `/.gitnexus/`, provisionally `/.gitnexus/rust-jax/`. Preserve the existing upstream index sourced from `/jax/`; do not reuse its storage slot for Rust.
- Explicitly identify the upstream or Rust repository, commit/revision, and index freshness when querying. Refresh the index after relevant changes before relying on inspection results.
- Verify that the Rust index's file list contains no `jax/` prefix. Compare it with the intended `.rs` file inventory to detect omissions.
- Translation has started; consult [progress](../migration/progress.md) for actual Rust files, checks, and Rust index status. Do not infer Rust index availability from the existence of upstream graphs.
