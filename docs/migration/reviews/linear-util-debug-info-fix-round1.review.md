# `jax._src.linear_util` debug-info fix round-1 review

Review date: 2026-12-12.

Scope: commit `b8ac772` (`src/_src/linear_util.rs` and its focused regression
tests), re-reviewed against the three findings in
`linear-util-debug-info.review.md` and the pinned
`jax/jax/_src/linear_util.py` source. This is a bounded fix review; the
remaining `linear_util`, `api_util`, `WrappedFun`, pytree, and native work stay
active.

## Finding status

No remaining actionable findings in the submitted fix.

- The `DebugInfo` storage fields are private, and read-only accessors preserve
  Arc identity while `replace` remains the update path. The doctest's
  `compile_fail` case resolves `DebugInfo` and its field, and the privacy
  failure is exercised by `cargo test --doc`; it is not a missing-name or
  missing-type check. The pre-fix code exposed the same field as `pub`, so the
  assignment would have compiled before this change.
- The parser strips exactly one terminal `\n`, rejects embedded newlines in
  the greedy filename, and retains literal-space matching, greedy colon
  handling, Unicode `Nd`, and arbitrary-precision lines. Focused regressions
  cover embedded newline rejection, one terminal newline acceptance, and
  multiple terminal newline rejection. The first `([^ ]+)` group remains
  source-compatible for no-location names; only the location's `(.+)` newline
  restriction and `$` terminal-newline behavior are adapted.
- The cleaning loop now leaves `<flat index >` unchanged while still
  replacing nonempty Unicode-`Nd` payloads. Malformed tokens without `>` and
  subsequent tokens retain their prior behavior.

## Regression and interaction checks

- The singleton marker remains identity-based (`Arc::ptr_eq`), and the
  initial-marker assertion precedes callback execution. Callback success is
  evaluated only by `resolve_result_paths`; callback `SourceError` class,
  message, and cause propagation are unchanged.
- Replacement still shares unchanged `traced_for` and `arg_names` allocations;
  the accessor migration does not alter field order or unknown-name and
  asymmetric safe/filter behavior.
- The shared warning provider path remains covered by the existing
  `missing_debug_info` test, including category and warning-as-error
  promotion. Macro forwards remain hygienic and single-evaluation.

## Verification

- `cargo test --test linear_util_test`: **8 passed**.
- `cargo clippy --test linear_util_test -- -D warnings`: **passed**.
- `cargo test --doc`: **1 compile-fail doctest passed**, exercising the
-  private-field diagnostic path. The snippet resolves the existing
  `DebugInfo` type and `traced_for` field, so the expected privacy diagnostic
  is E0616 rather than a missing-name failure; the pre-fix `pub` field would
  have made that assignment compile.
- `cargo test --test deprecation_test`: **17 passed**.
- `cargo clippy --test deprecation_test -- -D warnings`: **passed**.
- `cargo fmt --all -- --check`: **passed**.

The pinned upstream checkout remains JAX 0.12.1 at commit
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`. The connected GitNexus registry
still exposes neither a current `rust-jax` index nor the upstream `jax`
repository, so this review makes no graph-backed caller/completeness claim.
No source, Cargo, Git metadata, graph, or index files were modified; only the
owned review artifact and the original review's status note were updated.
