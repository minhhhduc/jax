# Review: SourceMap macro facade

Candidate reviewed: `e9d8c4b1d74c92dbe5789de51977996b4c20c227` in
`work/sourcemap-macro-facade`. The pinned source is JAX 0.12.1 at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`; the relevant class and methods
are `jax/jax/_src/sourcemap.py:36-65`. This review is limited to the approved
function-like facade and does not claim general `classmethod`, subclass, or
factory semantics.

## Findings

### P2 — decorator map cites an unrelated commit for SourceMap dataclass integration

`docs/migration/decorator-macro-map.md:117` says the SourceMap shared macro
application is integrated at `85436b3`. That commit is
`Format integrated mesh macro exports` and changes only
`src/macros/_src/mesh_utils.rs`; it is not evidence for SourceMap's dataclass
macro. The SourceMap `#[dataclass(frozen, slots, init = preserve, eq =
preserve, hash = preserve, repr = preserve)]` application is introduced in
the SourceMap generator-error chain (`37198d7`), while the reviewed JSON/value
and source-hash integration is `5070252`, both ancestors of this candidate.
The row's upstream evidence lines 36 and 46 are correct, and the bounded
JSON/hash status is otherwise supported, but the incorrect commit pointer
misstates migration provenance. Replace `85436b3` with the SourceMap commit(s)
that actually establish the stated status (for example `5070252`, with the
dataclass introduction retained as `37198d7`). This is documentation-only;
it does not indicate a runtime macro defect.

## Verified macro behavior

- `jax::_src::sourcemap::SourceMap!` is the source-module re-export of the
  root-exported constructor macro. `jax::SourceMap!` is also provided by the
  `#[macro_export]` definition. The Rust-only facade exposes the constructor at
  `jax::macros::_src::sourcemap::SourceMap!` and the class-named JSON forwards
  at `SourceMap::from_json!` and `SourceMap::to_json!`.
- The constructor, JSON forwards, and existing VLQ/segment/mapping aliases
  all delegate to the existing functions. They add no defaults, coercions,
  parser behavior, or error paths. `$crate` paths are hygienic, and each
  argument is captured once in source order.
- The constructor regression mutates a retained list-backed `SourceSequence`
  handle and observes the change through the constructed `SourceMap`; the
  JSON regressions evaluate each input expression once. Borrowed JSON input
  and borrowed/owned SourceMap calls follow the existing function signatures,
  with no extra move or conversion layer.
- `src/_src/mod.rs` and `src/macros/_src.rs` wire the modules, while the
  source and facade namespaces coexist with the `SourceMap` type through Rust's
  separate macro/type/module namespaces. The broader Python classmethod,
  subclass-binding, and factory frontiers remain active as documented.

## Verification

- `cargo test --test sourcemap_macro_facade_test -- --nocapture`: 4 passed.
- `cargo test --test sourcemap_test -- --nocapture`: 18 passed.
- `cargo clippy --test sourcemap_macro_facade_test -- -D warnings`: passed.
- `cargo fmt --all -- --check`: passed.
- `git diff --check`: passed.

The candidate is otherwise clean and this review adds only this document. No
production, test, Cargo, Python, native, graph, or index files were changed;
no commit or push was performed.
