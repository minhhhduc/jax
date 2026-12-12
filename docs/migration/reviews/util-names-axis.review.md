# Callable names and named-axis review

Review date: 2026-12-12.

## Verdict

No actionable findings in the bounded `fun_name`, `fun_qual_name`, and
`maybe_named_axis` translation at candidate commit
`400bc4e92880fa3d35f2458530c2ce948a56c9e6`. The implementation matches the
pinned JAX 0.12.1 source behavior at `f89b64d60e936e8612f15d8d5dd0c0003d5007fb`
under the documented fallible typed-provider adaptation.

## Behavior checked

- `fun_name` probes `__name__` first, suppresses only classified
  `AttributeError`, preserves every non-`None` `CoreIrValue` by `Arc` identity
  (including false/empty/non-string values), and otherwise probes the partial
  hook before returning the caller default.
- A partial fallback recursively calls `fun_name` with the source standard
  default, and does not probe the outer default eagerly. Provider failures,
  including partial-hook failures, retain their class, message, and cause.
- `fun_qual_name` probes `__qualname__` before partial recursion, then falls
  back to `fun_name` and therefore performs the source-equivalent second
  attribute lookup only after the earlier branches fail.
- `maybe_named_axis` performs one `IndexProtocol::source_index` call, passes
  exact `BigInt` results to the positional callback, dispatches only exact
  `TypeError` to the named callback using the original axis, and propagates
  all other index and callback errors unchanged.
- The three function-like macros are single `$crate` forwards. They share the
  function implementations and preserve evaluation-once/order behavior.

The Rust boundary intentionally does not claim arbitrary Python callable
subclass behavior, dynamic partial construction, string coercion, or a Python
runtime. `CoreIrValue` and the fallible provider traits are the established
typed adapter for this slice.

## Evidence and checks

- Upstream source was read directly from the detached JAX checkout at the
  pinned commit; its working tree was not changed.
- Author contract: `docs/migration/contracts/util-names-axis.author.md`.
- Focused tests: `cargo test --test util_names_axis_test --test util_test` -
  **40 passed** (7 source-derived callable/axis tests and 33 utility
  regressions).
- Strict lint: `cargo clippy --test util_names_axis_test --test util_test --
  -D warnings` - passed.
- Formatting: `cargo fmt --all -- --check` - passed.
- The candidate worktree was clean before this review; the only new file is
  this review document.

The connected GitNexus registry did not expose the requested `jax` repository,
and the candidate Rust index is stale as reported by the coordinator. I used
direct pinned-source inspection and executable Rust tests; no index refresh,
graph mutation, Python execution, commit, or push was performed. The review
does not claim native/backend equivalence or completion of remaining `util.py`
callers.
