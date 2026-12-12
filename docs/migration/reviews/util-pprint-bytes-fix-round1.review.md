# `util.pprint_bytes` fix round-1 review

Review target: `0061823603faad72d8884fa33a7195f4389351ac` in the isolated
`util-pprint-bytes` worktree. The bounded source is JAX 0.12.1
`jax/_src/util.py:808-814`; the prior candidate findings are recorded in the
primary `util-pprint-bytes-initial.review.md`. This review made no production,
graph, index, commit, or push changes.

## Result

No actionable findings remain in the reviewed bounded helper. The fix removes
the prior quotient-plus-remainder double rounding and performs one exact
nearest-even rational-to-binary64 conversion. It also preserves the source
operation order for float scaling and prefix lookup, including the distinct
zero-division and index-error cases.

## Source and numerical audit

- `PprintBytesInput` accepts `BigInt`, `f64`, and the existing primitive
  integer conversions to `BigInt`; no fixed-width range is used at the public
  integer boundary.
- Positive finite integers first attempt the direct exact integer-to-f64 path.
  Only a conversion that cannot produce a finite binary64 value uses the
  rounded frexp-style mantissa/exponent fallback. The fallback computes
  `log(mantissa) + exponent * log(2)` as separate operations, with no fused
  multiply-add substitution.
- Integer scaling computes the exact `BigInt / 1000**exponent` rational and
  rounds once with guard/remainder and ties-to-even handling. The exact
  `2**1024 - 2**971` finite maximum and the next rounding boundary are
  covered; the half-ulp counterexample from the prior review produces
  `9007199254740994.00TB`.
- For floats, scaling is performed before prefix indexing. The least positive
  subnormal (`f64::from_bits(1)`) reports shared
  `ZeroDivisionError("float division by zero")`; a smaller-but-nonzero
  denominator such as `1e-18` reaches the negative tuple index and reports
  `IndexError("tuple index out of range")`. Signed zero, NaN, and infinity
  preserve the source results and messages.
- Errors use the shared `SourceError`/`SourceErrorClass` family. The function
  and `$crate` bang macro share one implementation and evaluate the input
  expression once.

The CPython 3.12 reference supports these boundaries: `mathmodule.c` first
uses `PyLong_AsDouble`, falling back to `_PyLong_Frexp` only on conversion
overflow and then adding separate logarithm terms; `longobject.c` documents
correctly rounded integer true division, its rounding procedure, and the
exact overflow diagnostic. References:

- [CPython v3.12 `mathmodule.c`](https://raw.githubusercontent.com/python/cpython/v3.12.0/Modules/mathmodule.c), `loghelper`;
- [CPython v3.12 `longobject.c`](https://raw.githubusercontent.com/python/cpython/v3.12.0/Objects/longobject.c), `long_true_divide`.

No Python execution was used.

## Checks

Passed in the candidate worktree:

- `cargo test --test util_pprint_bytes_test --test util_test`: 8 + 33 tests;
- strict Clippy for both targets (`-D warnings`); and
- `cargo fmt --all -- --check`.

The helper remains bounded to `pprint_bytes`; MLIR callers, native behavior,
and the wider utility subtree remain active. No graph or index state was
refreshed or changed.

## Coordinator addendum

The final candidate `cdcddb082e7818c32694e5b1bc27f58617485075` adds the
source bool-as-int mapping and documents the private rational converter's
normal-result domain. Direct false/true and bang true cases preserve 0.00B
and 1.00B. The coordinator inspected this small delta independently and ran
all 8 pprint and 33 util tests, strict Clippy and formatting successfully.
Logs: primary `.gitnexus/rust-jax/leader-pprint-final-review-{test,clippy}-20261213.log`.
No new actionable finding remains. Integrated source/index gates and exact
owned-subtree review are required before changing graph status.
