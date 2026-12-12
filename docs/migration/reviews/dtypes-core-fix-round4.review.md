# Dtypes core round-4 fix review

Status: bounded review of the round-4 error-family fix, 2026-12-11.

## Scope and provenance

This review covers only the previous `to_floating_dtype` invalid-error
finding. The reviewed source is the pinned JAX 0.12.1 tree at `f89b64d`,
especially `jax/jax/_src/dtypes.py:362-365` and its `finfo = ml_dtypes.finfo`
provider binding at line 510. Provider behavior was checked against the
installed `ml_dtypes/_finfo.py` and NumPy `_core/getlimits.py` source. The
Rust index receipt was fresh before this fix (`2026-12-11T18:48:02Z`, 123
files, 2344 nodes, 4847 edges); this error-fix slice changes the source hash,
so no whole-index-fresh claim is made here.

## Prior finding disposition

The prior P1 error-family defect is addressed at the type and chain level.
`to_floating_dtype` now routes all six unsupported closed-catalog branches
(`int1`, `int2`, `uint1`, `uint2`, `float0`, and `string`) through
`DtypeError::Finfo(FinfoValueError)`. `DtypeError::source()` returns the
typed `FinfoValueError`, and `InvalidDtype` remains the separate family used
by `itemsize_bits`, `scalar_type_of`, `check_valid_dtype`, and other
coercion/type-like paths. The focused 21-test and 3-unit-test runs verify the
variant, dtype identity, wording marker, and chain for every branch.

There is one residual P1 compatibility defect within that same finding:
the displayed provider value is not source-exact. `FinfoValueError::for_dtype`
currently formats `data type {DType} not inexact`, producing, for example,
`data type int1 not inexact` and `data type string not inexact`. NumPy's
provider path first calls `obj2sctype` and formats `data type {dtype!r}` in
`getlimits.py`; the source-derived displays are:

| input | provider scalar representation | expected provider message |
| --- | --- | --- |
| `int1`, `int2`, `uint1`, `uint2` | `<class 'ml_dtypes.<name>'>` | `data type <class 'ml_dtypes.<name>'> not inexact` |
| `float0` | `<class 'numpy.void'>` (JAX defines `float0` as a zero-width structured `np.void` dtype) | `data type <class 'numpy.void'> not inexact` |
| `string` | `<class 'str'>` (`StringDType()` has no numeric scalar type) | `data type <class 'str'> not inexact` |

The installed NumPy source tests document `StringDType()`'s repr, while
`obj2sctype`'s source maps it to `str`; this is why the string provider error
must not be represented as the Rust enum spelling `string`. The current test
only checks `not inexact` and the Rust dtype name, so it does not expose this
display mismatch. This is a concrete source-derived repro, not a request to
change unrelated dtype behavior.

The new typed inner error is otherwise correct: its `Display` carries the
provider template, and the outer `DtypeError::Finfo` exposes it through the
standard error chain. The existing `InvalidDtype` display (`dtype "..." not
understood`) and non-`to_floating_dtype` invalid paths are unchanged.

## Verification

- `cargo check --tests --message-format short`: passed.
- `cargo test --test dtypes_test`: 21 passed, 0 failed.
- `cargo test --lib dtypes::tests`: 3 passed, 0 failed.
- `cargo clippy --all-targets -- -D warnings`: passed.
- `cargo fmt --all -- --check`: passed.
- Owned rustfmt checks for `src/_src/dtypes.rs`, `tests/dtypes_test.rs`, and
  `src/macros/_src/dtypes.rs`: passed.

No production, graph, configuration, native, or prior review files were
changed by this review.

## Verdict

Round-4 fixes close the invalid-error variant and source-chain defect, but the
P1 remains open for exact provider display compatibility until the six
provider scalar representations above are preserved (and asserted) without
changing the separate `InvalidDtype` family.
