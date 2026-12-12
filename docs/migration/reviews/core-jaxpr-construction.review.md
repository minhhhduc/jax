# Core Jaxpr construction review

Review target: commit `96c42ea7a90514c976fd9666c823d8139ef5fb66` on
`work/core-ir`, compared with JAX 0.12.1 commit
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`.

## Findings

### P1 — explicit `consts=None` is rejected instead of meaning an empty list

At `src/_src/core.rs:1285-1300`, `JaxprReplacement.consts` uses
`Option<Option<Vec<CoreIrValue>>>`, but the `Some(None)` case is not normalized.
The fallback only handles the field being absent; an explicitly supplied
`consts=None` reaches `let Some(consts) = consts else` and returns
`JaxprError::Assertion { "consts cannot be None" }`.

This is observable through `replace_named` with
`JaxprField::Consts(None)`, and through a typed `JaxprReplacement` with
`consts: Some(None)`. Upstream `replace` passes an explicit `consts=None`
through `Jaxpr(...)`, whose constructor normalizes it to `[]`; the legacy
branch also treats `consts=None` as the current constants. This breaks valid
calls such as `replace(constvars=..., consts=None)` and the corresponding
normal/legacy named forms.

Suggested fix: distinguish an omitted field from an explicitly supplied
`None`, then normalize explicit `None` to an empty constant vector before the
normal constructor. Add tests for both `replace(consts=None)` and
`replace(constvars=..., consts=None)`.

### P1 — constructor validation can panic and loses the source error class

`Jaxpr::new_normal` returns `Result`, but its two enabled-check branches at
`src/_src/core.rs:1050-1055` call
`DebugInfo::assert_arg_names` and `assert_result_paths`. Those methods use
`assert!`/`assert_eq!` and panic at `src/_src/linear_util.rs:258-266` and
`:292-303` on mismatches. An invalid argument-name or result-path count
therefore unwinds instead of returning a `JaxprError` carrying the source
`AssertionError` class. The other explicit `JaxprError::Assertion` variants
also have no `SourceErrorClass`/cause accessor, unlike the existing
`CoreError` and `UtilError` families.

Suggested fix: expose fallible count checks (or an equivalent checked helper)
and map their failures to a classified `SourceError`/`JaxprError`, preserving
the source diagnostic text and cause chain. Exercise both count failures with
`enable_checks=true`; the current tests only cover successful checks.

### P2 — named replacement does not preserve the source kwargs diagnostic

`replace_named` accepts a `BTreeMap` and `unknown_jaxpr_fields` at
`src/_src/core.rs:1424-1428` formats only sorted names, for example
`["mystery"]`. JAX raises
`ValueError(f"Unknown keyword arguments: {kwargs}")`, retaining the original
dict insertion order and each unknown key's value representation. The current
API has no value-representation hook and therefore cannot preserve that
source-facing diagnostic; sorting also changes multi-key output order.

This affects both the normal unknown-key path (after construction) and the
legacy path (before construction). It is especially visible for two or more
unknown keys, or when the supplied value's representation is meaningful.
Suggested fix: retain ordered keyword entries and a source-compatible value
representation boundary, or explicitly narrow the API contract before callers
depend on the current name-only message. Add multi-key and value-format tests.

### P2 — malformed dynamic field variants are silently defaulted

In the normal `replace_named` matcher at `src/_src/core.rs:1400-1415`, a field
whose name is recognized but whose `JaxprField` variant is wrong falls through
to the unknown-name list. For example, `("invars", JaxprField::IsHigh(true))`
does not pass `true` to construction or produce a type/assertion error; it
constructs a replacement with the old `invars`, then reports an unknown-key
`ValueError`. Python receives the malformed value as a known keyword and its
constructor validation runs before the unknown-key check. The same issue
exists for each recognized normal field.

Suggested fix: reject recognized-name/wrong-variant pairs at the typed
boundary with the corresponding source type/assertion error, while retaining
the existing unknown-key ordering for genuinely unknown names.

## Behavior coverage

## Follow-up fix status (`430584b`)

The follow-up fixes the four findings above for the covered cases: normal
explicit `consts=None` now becomes an empty list, constructor count checks
return classified `AssertionError` values without unwinding, ordered unknown
entries retain the tested boolean/`None` diagnostic form, and malformed normal
field variants no longer silently default. Remaining concerns are recorded in
`core-jaxpr-construction-fix-round1.review.md`; the subsequent `7ccd9b6` and
`d3a1581` follow-up statuses are recorded there and in the round-2/round-3
reviews.

The implementation correctly covers the reviewed happy paths: normal
construction creates fresh structure containers; result-path callbacks run
before the two independent check reads; unattached constvars shift names;
legacy construction and `with_consts` share structure/effects while copying
constants; zero-constant `invars` aliases `all_invars`; sliced properties are
independent; normal replacement freshens lists and invalidates names by value;
legacy unknown-key ordering differs from normal ordering as in source; literal
and equation replacement retain handle identity without evaluating providers.

The source methods intentionally still active are pretty printing, evaluation,
effect resolution/new-equation construction, native context interning,
`SourceInfo` providers, and NumPy-backed literal operations. The review treats
those as explicit frontiers, not as successful implementations.

## Evidence and checks

- Upstream source read directly at `jax/jax/_src/core.py:99-311`,
  `:411-473`, and `:522-559`; the source `replace` branch is at
  `:269-299` and `_shift_arg_names` at `:303-310`.
- Focused tests: `cargo test --test core_jaxpr_test` (6 passed),
  `core_ir_test` (11 passed), `core_shape_test` (23 passed), and
  `linear_util_test` (8 passed).
- Focused Clippy: all four targets passed with `-D warnings`.
- `cargo fmt --all -- --check` passed.
- Upstream GitNexus baseline is `jax` at the pinned commit, with FTS
  unavailable. The current project-local depgraph reference snapshot is
  all-active; the canonical working snapshot records 135 deactive/285,399
  active nodes and 114 deactive/355,033 active edges (mutation revision
  `b7a28e2d765db6def1206f49cdf41986e5a237eb11ee44ac0e3b950b0f477f8e`). Both
  are the verified full-scope
  snapshots recorded in
  `.degraph/canonical-store-location-verification-20261211.json`.
- The Rust GitNexus index was not refreshed; current primary metadata is
  `285 files / 6,193 nodes` at `540672d`, and this constructor branch is not
  indexed. No graph, index, source, Cargo, or production changes were made by
  this review.

