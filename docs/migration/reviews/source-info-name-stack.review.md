# Source-info NameStack review

Review target: commit `aa270aafc41856f07f924e9bc94ceb6040bb2900` on
`work/source-info`, compared with JAX 0.12.1 commit
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`.

## Finding

### P2 — multi-entry `NameStack` repr has an extra tuple comma

`src/_src/source_info_util.rs:342-352` always formats a non-empty stack as
`NameStack(stack=({entries},))`. The trailing comma is correct for a one-entry
Python tuple, but not for two or more entries. The pinned dataclass repr uses
the normal tuple form, so a two-entry stack is
`NameStack(stack=(Scope(name='a'), Transform(name='b')))` rather than
`NameStack(stack=(Scope(name='a'), Transform(name='b'),))`.

This changes `Debug` output and any diagnostics or snapshot/cache text that
uses it. The focused tests exercise only the empty and one-entry repr cases.
Suggested fix: append the tuple comma only when `entries.len() == 1`, and add
a multi-entry exact-repr test containing both entry kinds.

## Bounded behavior accepted

The reviewed implementation matches the pinned source for the bounded API:

- `Scope` and `Transform` compare and hash by their single tuple field across
  kinds, while retaining variant-specific wrapping and repr.
- `NameStack` equality is entry-value based; `extend`, `transform`, slicing,
  addition, and reverse addition return fresh immutable values.
- String rendering walks entries in reverse, wraps the most recent scope or
  transform correctly, and reverses the accumulated segments before joining.
- Empty construction and an empty initial name produce an empty stack; named
  bang and function forms forward to the same constructor core with `$crate`
  hygiene.
- Slice bounds stay as `BigInt` through Python-style negative/clamping rules;
  default bounds, reverse steps, huge bounds, and zero-step `ValueError` are
  covered. The integer-index overload is explicitly left out as documented in
  the author contract.

The Rust `PyIndex` boundary is the project’s established infallible,
arbitrary-precision adapter for these sequence helpers; this review does not
claim support for Python’s arbitrary user-defined `__index__` callbacks.

Traceback capture/filtering, `SourceInfo`, thread-local current context,
context managers, and native traceback adapters remain active frontiers and
are not treated as implemented by this slice.

## Evidence and checks

- Upstream source read directly at `jax/jax/_src/source_info_util.py:75-133`;
  the relevant `NameStack` dataclass and `new_name_stack` are at `:100-133`.
- `cargo test --test source_info_util_test` passed (8 tests).
- `cargo clippy --test source_info_util_test -- -D warnings` passed.
- `cargo test --test sourcemap_test` passed (7 tests), and its focused Clippy
  check passed.
- `cargo fmt --all -- --check` passed.
- Upstream GitNexus is the pinned `jax` baseline with FTS unavailable. The
  project-local depgraph reference snapshot is all-active; the canonical
  working snapshot records 121 deactive/285,413 active nodes and 101
  deactive/355,046 active edges, as recorded in
  `.degraph/canonical-store-location-verification-20261211.json`.
- The Rust GitNexus index was not refreshed and records commit
  `94f1982eca7297155c984d84190ddef71deb9ccb`; it predates this branch and
  cannot establish current Rust caller or coverage evidence. No source,
  Cargo, graph, index, or production files were changed by this review.

