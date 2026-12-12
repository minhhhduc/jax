# Core Jaxpr parameter-order review

Review target: commit `d15057b5668f713cdf3991a06ce02f43e7672e36` on
`work/core-params`, compared with JAX 0.12.1 commit
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`.

## Findings

No actionable findings in the bounded `JaxprEqn.params` order and identity
slice.

The pinned constructor stores the supplied parameter mapping directly and
`replace` reuses it when `params` is omitted. Rust's canonical
`JaxprParams = Arc<RwLock<IndexMap<String, CoreIrValue>>>` preserves those
semantics at the typed boundary: an owned `IndexMap` is moved into a fresh
shared handle in its existing insertion order, an existing `JaxprParams`
retains exact `Arc` identity, and a `BTreeMap` is converted in its own
iteration order without an additional sort or reset. Explicit replacement
handles are stored as given; omitted replacement aliases the receiver's
parameter handle.

The affected constructor and replacement callers were inspected. No user
callback or destructor runs while a parameter `RwLock` is held, and the
change does not alter equation identity, variable/equation storage, context,
effects, primitive identity, or the existing shared-field replacement rules.
The API remains intentionally typed rather than pretending to support an
arbitrary Python mapping runtime.

## Evidence and checks

- Pinned source was read directly at `jax/jax/_src/core.py:411-473`; it
  assigns `self.params = params` and selects `self.params` when replacement
  `params` is omitted.
- Rust implementation and all affected callers were inspected at
  `src/_src/core.rs:874-1012` and the repository-wide `JaxprEqn::new` /
  `JaxprEqnReplacement` call sites.
- `cargo test --test core_jaxpr_util_test`: **12 passed**.
- `cargo test --test core_jaxpr_test`: **15 passed**.
- `cargo test --test core_ir_test`: **11 passed**.
- Focused Clippy for all three targets with `-D warnings`: **passed**.
- `cargo fmt --all -- --check`: **passed**.
- No Python execution was used. No source, Cargo, graph, or index files were
  changed by this review.

The canonical project graph currently records 135 deactive and 285,399 active
nodes, with 114 deactive and 355,033 active edges. The primary Rust index is
the verified 310-file/6,610-node snapshot covering all 83 Rust files at
`75ce458`; this branch is not indexed. No graph or index refresh was
performed, and these limitations do not change the direct source and
executable-test evidence above.

