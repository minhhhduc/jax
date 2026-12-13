# SourceMap current-group identity fix review

Candidate: `406122a9b6bfc272a4b1d49cdb446232de12bf56`, following the
independent review at `2e55500`. Pinned source: JAX 0.12.1 at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`.

No remaining finding in the bounded current-group identity fix. The generator
now retains a cloned handle to the actual list created by `new_group`, as
Python retains `_cur_group`; it no longer looks up a mutable outer-list index.
Clearing, removing, reordering or replacing outer entries therefore cannot
redirect a later segment or turn an existing group into a missing/tuple group.
Old groups and handles are released outside sequence guards. The unused index
lookup helper was removed.

Root independently inspected the implementation/test delta and ran
`cargo test --test sourcemap_test` (14 passed), strict focused Clippy and
`cargo fmt --all -- --check` successfully. Regression tests retain the detached
original handle and prove the append target and live outer-list contents;
they cover clear/remove, reorder and tuple replacement.

Acceptance is limited to the reviewed field-kind/live-alias batch. SourceMap
and MappingsGenerator remain active: permissive/exact JSON, arbitrary sequence
providers, segment kind representation and malformed `new_segment` state/error
order require further work. `source_hash` uses Rust DefaultHasher, not exact
CPython numeric hash output; bounded hashability/error behavior must not be
presented as full hash parity. Generic custom comparison/identity protocols
are outside the tested String/BigInt field model.

This review does not establish a real native backend, whole SourceMap
completion, or freshness of the primary Rust index for this isolated branch.
No graph state change is authorized by this review alone. Combined workspace
gates and a guarded Rust index refresh are required after integration.
