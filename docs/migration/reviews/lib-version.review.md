# `jax._src.lib` version-gate review

Review date: 2026-12-11.

Scope: the bounded pure `check_jaxlib_version` translation from pinned
`jax/jax/_src/lib/__init__.py:48-74`, its Rust implementation in
`src/_src/lib/mod.rs`, parent exports, the function-like forward in
`src/macros/_src/lib/mod.rs`, and `tests/lib_version_test.rs`. Native module
discovery, installed-version acquisition, bindings, feature guards, and the
rest of the native bootstrap remain outside this review and active.

## Findings

No actionable translation or forwarding defects found.

The parser matches the source regex's ASCII dotted-numeric prefix semantics:
it rejects leading text and non-ASCII digits, accepts arbitrary suffixes, and
stops at malformed optional dotted components. Thus inputs such as `1!2`,
`1.2rc1`, and `1.2.abc` retain the parsed prefix rather than being rejected.
Components remain `BigInt`, so no version component is narrowed. `Vec`
comparison supplies the same lexicographic tuple ordering as Python, including
length-sensitive ordering with no zero-padding.

Parsing order is JAX version, minimum jaxlib version, then jaxlib version, as
in the source. Original input strings are retained in bound diagnostics, and
the exact below-minimum and newer-than-JAX messages match the source. The
source exception classes are represented by the Rust enum discriminants:
`JaxlibVersionError::Parse` corresponds to `ValueError`, while
`BelowMinimum` and `NewerThanJax` correspond to `RuntimeError`; the enum keeps
these cases pattern-matchable without inventing a native/provider error.

The result is `Vec<BigInt>` rather than Python's `tuple[int, ...]`, a documented
Rust static-container adaptation. This does not alter parsing, ordering, or
comparison behavior. The implementation imports no native module and does not
invent an installed jaxlib version.

The macro has one `$crate` call to the canonical function. Each of its three
input expressions appears once, preserving evaluation order and avoiding
duplicate parsing; the `$crate` path is hygienic. `src/_src/mod.rs` and
`src/macros/_src.rs` expose the expected internal namespaces, with no extra
aliases obscuring the function/macro pair.

## Verification

- `cargo test --test lib_version_test`: **6 passed**.
- `cargo clippy --test lib_version_test -- -D warnings`: **passed**.
- `rustfmt --edition 2024 --check src/_src/lib/mod.rs
  src/macros/_src/lib/mod.rs tests/lib_version_test.rs`: **passed**.

The upstream checkout is JAX 0.12.1 at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`. Direct source inspection and the
local upstream GitNexus helper were used; the helper resolves
`check_jaxlib_version` at `jax/_src/lib/__init__.py:48-74` and reports its
module/test callers. The Rust GitNexus index is stale after current edits, so
no Rust graph freshness claim is made and no index was refreshed or changed.

This is acceptance of only the pure eight-line-equivalent gate and its macro
facade. Native bootstrap/provider acquisition and integration callers remain
active; this review does not claim the complete `jax._src.lib` module.
