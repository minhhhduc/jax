# Compilation cache interface canonical audit

Review date: 2026-12-11. Read-only audit of
`jax/jax/_src/compilation_cache_interface.py` ->
`src/_src/compilation_cache_interface.rs`, with focused test
`tests/compilation_cache_interface_test.rs`. No source, Rust, Cargo, queue,
or graph status was changed.

## Authority and graph scope

Selected graph: `jax-v0-12-1-full-working-20261211`, source
`D:/work/projects/rust-jax`, revision
`1b023c38462339b73882e2563159e44a09e4212176c07bad04a3925a7fbb9e00`;
285,534 active nodes and 355,147 active edges.

Source node: `file:jax/jax/_src/compilation_cache_interface.py` (active,
lines 1-32, one owned child). Its complete owned subtree has 11 active nodes,
10 internal active edges, and no deactive nodes:

- `CacheInterface`;
- `self` and `_path` metadata;
- `get` and `put`;
- both `abc.abstractmethod` decorators; and
- the `key`/`value` parameters.

There are 12 active crossing edges. Boundaries include
`CacheInterface -> util.StrictABC`, callers in
`jax/jax/_src/compilation_cache.py` (`get_executable_and_time`,
`is_executable_in_cache`, `put_executable_and_time`, `reset_cache`, and
`VerificationCache` methods), plus folder/project ownership. Consumers remain
active and must not be deactivated as a side effect. Exact IDs, statuses,
edges, and MCP revisions are in
`.degraph/cache-interface-canonical-status-preview-20261211.json`.

The source inventory's historical `deactive` entry is not evidence; the
current full-scope working graph and this source/test audit are authoritative.

## Source-to-Rust reconciliation

The source's lines 23-32 define `CacheInterface(util.StrictABC)`, the
`_path: pathlib.Path` annotation, and abstract `get(self, key: str)` and
`put(self, key: str, value: bytes)`. `StrictABCMeta` at
`jax/jax/_src/util.py:779-796` uses `abc.ABCMeta` with virtual subclass checks
disabled.

The Rust trait at `src/_src/compilation_cache_interface.rs:24-40` requires
`get` and `put`, so it cannot be implemented without both methods. Its
associated `Error` preserves typed operation failure; `get` returns owned
`Result<Option<Vec<u8>>, Error>` and `put` borrows `&[u8]`. This is the
bounded source-compatible contract consumed by `LruCache`.

The source `_path` annotation is metadata used by active
`VerificationCache` (`compilation_cache.py:147-152`, `449`). The Rust
interface intentionally has no required `path()` accessor; `LruCache` retains
its public path metadata and a future verification wrapper can forward it.
This is documented contract scope, not an omitted abstract method.

Rust's borrowed-cache implementation (`45-55`) and helpers (`57-65`) forward
owned and borrowed cache expressions. The canonical map records
`jax::cache_get!` and `jax::cache_put!`; macros at lines 67-77 call the same
helpers without duplicating behavior.

## Verification

`cargo test --test compilation_cache_interface_test` passed all 10 tests:
miss/hit behavior, empty values, typed errors, helper forwarding,
exactly-once cache/key/value evaluation, and owned/borrowed inputs for both
macros.

Local GitNexus context confirms Rust trait
`Trait:src/_src/compilation_cache_interface.rs:CacheInterface`, incoming
implementations `src/_src/lru_cache.rs:LruCache` and test `MemoryCache`, and
zero cycles (`cycleCount=0`, `componentCount=0`). The guarded index receipt is
`.gitnexus/rust-jax/analyze-rust-guard.last.json` (111 files, 2,005 nodes,
4,187 edges, full retention, upstream unchanged at 2026-12-10T18:18:39Z).
The cache files existed before that refresh and their hashes are in the
status preview. The whole Rust index is not claimed fresh because dtype files
were edited afterward.

## Findings and completion preview

No source-faithful behavior gap was found in this owned interface. The
associated error and ownership choices are tested and consumed by `LruCache`.

The verified macro forms are crate-root `jax::cache_get!` and
`jax::cache_put!`, as recorded in the existing canonical map. The established
internal macro convention used by the source-shaped facade is
`jax::macros::_src::<module>::<name>!`; the actual paths
`jax::macros::_src::compilation_cache_interface::get!` and `put!` are not
present. If R-10/R-11 requires that convention for these helpers, this is a
real minimal API gap, not merely a documentation detail. The smallest fix is
to add only `src/macros/_src/compilation_cache_interface.rs`, register it from
`src/macros/_src.rs`, retain the existing root aliases, and add facade-path
tests for forwarding and exactly-once evaluation. No cache semantics need to
be duplicated or changed.

The entire 11-node owned subtree has source mapping, Rust implementation,
caller/provider evidence, and focused tests, but the source-shaped macro
facade decision/evidence is unresolved. Keep the subtree `active` pending
that narrow R-10/R-11 decision or fix; no `set_node_status` operation was
called. After resolution, root may review bounded deactivation against the 12
active crossing edges. It must not deactivate active consumers or imply
whole-project completion. The machine-readable preview is
`.degraph/cache-interface-canonical-status-preview-20261211.json`.
