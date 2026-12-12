# Core Jaxpr construction fix round-1 review

Review target: commit `430584b` (`Fix Jaxpr constructor validation and
replacement diagnostics`) on `work/core-ir`, compared with JAX 0.12.1 commit
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb` and the initial review in
`core-jaxpr-construction.review.md`.

## Findings

### P1 — legacy unknown-key precedence still validates malformed known fields first

The pinned legacy branch pops `jaxpr` and `consts`, checks the remaining
kwargs, and raises the unknown-key `ValueError` before it constructs or
validates the replacement Jaxpr. In the fix, `replace_named` at
`src/_src/core.rs:1422-1447` validates the `jaxpr` and `consts` variants before
collecting unknown entries. Therefore an input such as
`[("jaxpr", JaxprField::IsHigh(true)), ("unknown", JaxprField::IsHigh(true))]`
returns the new TypeError for the malformed `jaxpr`, while the source must
return `ValueError("Unknown keyword arguments: {'unknown': True}")` first.
The same ordering defect exists for a malformed `consts` variant.

Suggested fix: in the legacy branch, collect/repr unknown entries and reject
them before interpreting either legacy value. Only after the unknown check
should `jaxpr`/`consts` type validation and `from_legacy` run. Add mixed
malformed-known-plus-unknown tests for both fields.

### P1 — classified debug-count errors do not preserve the source DebugInfo repr

The fix correctly routes constructor count failures through
`try_assert_arg_names`/`try_assert_result_paths` and preserves the
`AssertionError` class, cause slot, check-read count, and order. However, the
new error text at `src/_src/linear_util.rs:267-274` and `:313-320` uses
`format!("({}, {:?})", expected_count, self)`. `DebugInfo` derives Rust
`Debug`, producing a struct-style value such as
`DebugInfo { traced_for: ..., arg_names: Some(...), ... }`, whereas the pinned
source assertion uses the Python NamedTuple repr inside the assertion tuple:
`(expected_count, DebugInfo(traced_for='...', func_src_info='...',
arg_names=(...), result_paths=(...)))`.

The focused regression tests check only class and `source()` presence, so this
diagnostic mismatch is not detected. Suggested fix: add a source-compatible
`DebugInfo` representation (including tuple/`None` forms and result-path
variants) and use it for these assertion messages; test exact argument and
result mismatch strings. Keep the fallible checks and the two independent
runtime reads unchanged.

### P2 — “value-preserving” unknown diagnostics still use guessed/lossy reprs

The fix preserves entry order, but `JaxprField::source_repr` at
`src/_src/core.rs:1027-1050` returns placeholders (`"[...]"`, `"<Jaxpr>"`) for
lists and Jaxprs and Rust `Debug` output for `Effects`/`DebugInfo`. The key
formatter at `:1515-1528` also always chooses single quotes and does not
match the existing project `python_repr` behavior for keys containing quotes,
NUL/control characters, or non-printable Unicode. Thus the claim that unknown
diagnostics retain source values is true only for the tested `None`/boolean
subset, not for the public `JaxprField` variants generally.

Suggested fix: reuse the existing source-compatible string repr helper and
provide an explicit value-representation boundary for every accepted dynamic
field, or document a deliberately narrow accepted input contract and call the
diagnostic adapted rather than exact. Do not infer Python values from Rust
type names or placeholders.

### P2 — the generic ordered input accepts duplicate keyword names without a contract

`replace_named<I>` now accepts any `IntoIterator<Item=(String, JaxprField)>`
(`src/_src/core.rs:1411-1419`), although Python `**kwargs` is a unique-key
mapping. With duplicate names, normal replacement silently uses the last
entry, while legacy replacement uses the first matching `jaxpr`/`consts` and
ignores duplicate recognized entries. This has no source equivalent and is
not documented in the author contract.

Suggested fix: reject duplicate names at the dynamic boundary, or explicitly
document and test a unique-key ordered-entry contract (including which
container callers must use). Do not let duplicate handling vary between the
normal and legacy branches.

## Verified fixes and residual scope

## Follow-up fix status (`7ccd9b6`)

The second fix resolves the round-1 findings: legacy unknown keys are now
reported before malformed legacy values, DebugInfo uses the source NamedTuple
repr for ordinary known/unknown-path checks, opaque values require an explicit
fallible representation provider, key quoting reuses the shared Python repr,
and duplicate ordered entries use mapping last-value/first-position semantics.
It also fixes legacy replacement to retain the receiver's constants when
`jaxpr` changes and `consts` is omitted or `None`. The remaining public
`InitialResultPaths`/callable DebugInfo check issue is recorded in
`core-jaxpr-construction-fix-round2.review.md`.

The subsequent `d3a1581` fix resolves that DebugInfo branch diagnostic; see
`core-jaxpr-construction-fix-round3.review.md` for bounded acceptance and the
explicit bare-callable repr-provider boundary.

- Explicit normal `consts=None` now normalizes to zero constants; legacy
  `jaxpr=` with `consts=None` still uses the selected Jaxpr’s current
  constants.
- Normal unknown keys are still reported only after the normal constructor;
  recognized wrong variants no longer silently default and are classified as
  TypeError. Legacy unknown-key precedence is the P1 exception above.
- The source `resolve_result_paths` call remains before either independent
  `enable_checks` read; the fix did not make checks eager or collapse the two
  reads.
- Pretty printing, evaluator/context providers, full equation construction,
  and external-NumPy literal operations remain active frontiers.

## Evidence and checks

- Upstream source read directly at `jax/jax/_src/core.py:99-311` and
  `jax/jax/_src/linear_util.py`’s `DebugInfo` assertions/repr behavior.
- `cargo test --test core_jaxpr_test` passed (10 tests).
- `cargo test --test core_ir_test` passed (11 tests), `core_shape_test` passed
  (23 tests), and `linear_util_test` passed (8 tests).
- `cargo clippy --test core_jaxpr_test -- -D warnings` passed.
- `cargo fmt --all -- --check` passed.
- Upstream GitNexus is the pinned `jax` baseline with FTS unavailable. The
  current project-local depgraph reference snapshot is all-active; the
  canonical working snapshot records 135 deactive/285,399 active nodes and
  114 deactive/355,033 active edges (mutation revision
  `b7a28e2d765db6def1206f49cdf41986e5a237eb11ee44ac0e3b950b0f477f8e`) in
  `.degraph/canonical-store-location-verification-20261211.json`.
- The Rust GitNexus index was not refreshed; current primary metadata is
  `285 files / 6,193 nodes` at `540672d`, and this constructor branch is not
  indexed. No source, Cargo, graph, index, or production changes were made by
  this review.

