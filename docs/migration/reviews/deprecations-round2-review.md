# Deprecations round-2 independent review

Review date: 2026-12-10

Scope was limited to the author's round-2 changes in
`src/_src/deprecations.rs` and `tests/deprecation_test.rs`, compared with the
pinned source `jax/jax/_src/deprecations.py`. This is a scoped re-review, not a
whole-module or whole-project completion claim.

## Prior finding status

All six reported round-1 findings are addressed in the changed implementation
and covered by the focused checks, with the source-parity limits noted below.

1. **Missing-lookup/error display used Rust Debug instead of Python `repr`:
   addressed.** `AttributeLookupError::Missing` and `KeyError` now call the
   shared `python_repr` helper (`src/_src/deprecations.rs:72-85`).
   `RegistryError` also uses it (`:503-509`). The test at
   `tests/deprecation_test.rs:110-132` covers mixed quotes and control bytes.

2. **Control-character escaping used the wrong `\\u`/`\\x` form: addressed.**
   The shared helper (`src/_src/deprecations.rs:513-588`) emits Python-style
   `\\xNN` for ASCII controls and `\\u`/`\\U` for non-printable Unicode. Its
   quote-selection rule counts single and double quotes and chooses double only
   when single quotes are more numerous, matching CPython's repr heuristic;
   ties remain single quotes. The focused quote/control test passed.

3. **Warning deduplication omitted the effective callsite/category/module:
   addressed for the represented Rust location model.** `WarningKey` now
   contains message, category, module, file, and line
   (`src/_src/deprecations.rs:296-303,333-353`). Default, Once, and Module
   filters derive their keys from those fields. The test at
   `tests/deprecation_test.rs:278-301` confirms distinct callsites and the
   Once/Module scopes.

4. **Warnings were queue-only: addressed.** Delivered warnings are still
   captured in the shared store and now go to the installed callback or the
   default stderr fallback (`src/_src/deprecations.rs:364-388`). The callback
   test at `tests/deprecation_test.rs:257-276` passed. Filter Ignore and Error
   behavior remains explicit (`:321-331`).

5. **Stacklevel arithmetic used narrow/saturating arithmetic: addressed.**
   Public warning APIs accept `Into<BigInt>` and add the source offset exactly
   (`src/_src/deprecations.rs:635-698`); `Warning.stacklevel` is a `BigInt`
   (`:391-405`). Existing warning/error tests passed, including the
   category-aware provider check at `tests/deprecation_test.rs:303-320`.

6. **Unknown accelerated attributes were not typed as a KeyError-shaped
   failure: addressed.** `accelerate` and `is_accelerated` return
   `AttributeLookupError::KeyError` for unknown names (`:144-167`), and the
   test at `tests/deprecation_test.rs:89-107` checks both the variant and
   category.

## Regression checks

- Successful lookup caching remains identity-preserving through acceleration:
  `DeprecationLookup::get` returns the same `Arc` and does not warn again after
  the first successful lookup (`src/_src/deprecations.rs:110-137`; test
  `tests/deprecation_test.rs:70-87`).
- Failed accelerated and missing lookups are not inserted into the cache and
  remain repeatable (`tests/deprecation_test.rs:135-157`).
- Accelerated warnings still use the requested built-in or custom error class;
  `CustomErrorFactory` retains the source class name and the macro routes to
  the same factory core (`src/_src/deprecations.rs:440-477,647-669`; test
  `tests/deprecation_test.rs:201-221`). No regression found.
- The pinned upstream source checkout is unchanged and detached at JAX
  `0.12.1`, commit `f89b64d60e936e8612f15d8d5dd0c0003d5007fb`. Its source hash
  for `jax/jax/_src/deprecations.py` is
  `4CAB42DF9081BFA4B8DBBA95550437487C006C50EE6024479310DC1C50FF9DDA`.

## Remaining source-parity limits (not regressions from this fix)

The warning provider records a Rust `Location::caller()` and the logical
BigInt stacklevel, but it does not walk the Rust call stack to select the frame
specified by an arbitrary Python `stacklevel`. For example,
`warn(..., stacklevel=10)` records 11 but still identifies the immediate Rust
caller at `src/_src/deprecations.rs:667-669`; `DeprecationLookup::get`
similarly uses its immediate caller at `:127-132`. Consequently, Python
warnings-stack module resolution is not fully represented: plain
`warn`/`warn_with_category` calls use `module: None`, and lookup warnings use
the lookup's configured module rather than deriving the caller's module
dynamically. The callsite/file and filter tests validate the implemented Rust
identity model; they do not prove full Python warnings-stack traversal.

`CustomErrorFactory` preserves a source class name but cannot validate Python's
`issubclass(error_class, Exception)` assertion at runtime. This is an explicit
Rust representation limit, not a new regression in the round-2 changes.

## Verification

On Windows:

- `cargo test --test deprecation_test`: **13 passed**.
- `cargo clippy --test deprecation_test -- -D warnings`: **passed**.

The fresh pinned partition manifest `.degraph/partition-coverage-20261210.json`
still identifies `jax/_src/deprecations.py` in the active
`jax-v0-12-1-partition-src-root-20261210` partition. No graph/index state was
changed by this review.

