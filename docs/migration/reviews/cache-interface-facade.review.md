# Compilation-cache interface facade review

Status: read-only review of the bounded cache-interface slice, 2026-12-11.

This review covers the source-shaped function-like macro facade added for the
already-implemented compilation-cache interface. It does not change Rust,
Cargo, runtime behavior, graph status, or the immutable upstream graph.

## Scope and source contract

The pinned upstream source is JAX 0.12.1 at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`. The canonical local working graph
is `jax-v0-12-1-full-working-20261211`, revision
`1b023c38462339b73882e2563159e44a09e4212176c07bad04a3925a7fbb9e00`, with
285,534 active nodes and 355,147 active edges. The source node
`file:jax/jax/_src/compilation_cache_interface.py` is active and remains the
authority for the bounded 11-node subtree; its 12 crossing edges and all
consumers remain active.

The source contract is `CacheInterface(util.StrictABC)` with `_path` metadata,
abstract `get(self, key: str)` and `put(self, key: str, value: bytes)`, and
`@abc.abstractmethod` on both methods. The Rust core preserves this as the
`CacheInterface` trait with an associated error, owned `Option<Vec<u8>>` from
`get`, and borrowed `&[u8]` input to `put` in
`src/_src/compilation_cache_interface.rs:24-40`.

## Facade evidence

The new source-shaped facade is exactly:

- `src/macros/_src.rs:3` exports `pub mod compilation_cache_interface`.
- `src/macros/_src/compilation_cache_interface.rs:3-8` re-exports
  `crate::cache_get` as `get` and `crate::cache_put` as `put`.
- The existing root aliases remain `jax::cache_get!` and `jax::cache_put!`;
  the facade aliases share those implementations rather than introducing a
  second runtime path.

`tests/compilation_cache_interface_test.rs:212-263` directly exercises
`jax::macros::_src::compilation_cache_interface::{get!,put!}` with owned and
borrowed cache expressions. It checks left-to-right order (`cache`, `key`,
then `value` for `put!`; `cache`, then `key` for `get!`) and typed `Get`/`Put`
errors. The complete focused test file passes 12/12. The companion
`tests/lru_cache_test.rs` passes 15/15, including the shared cache-interface
and function-like macro backend test. No runtime cache implementation was
changed by the facade.

## Fresh Rust-index evidence

The required guarded refresh ran only through
`.agent/skills/review-rust-jax/scripts/analyze-rust.ps1` and passed at
`.gitnexus/rust-jax/analyze-rust-guard.last.json` (`2026-12-10T18:48:02.9376134Z`):
123 files, 2,344 nodes, and 4,847 edges. The upstream GitNexus metadata and
lbug SHA-256 values were unchanged:

- `meta.json`: `645159B2C650316F1D0DA5A298E2AD754AB9A8E3BF71405B1028A181C6D1B3C0`
- `lbug`: `212E88DBABF31070DEE90BAF030B211EA91D055218223B81AF9307DF0E35E938`

The five-file cache slice had identical hashes before and after the refresh,
so no slice rerun was required:

| File | SHA-256 before and after |
| --- | --- |
| `src/lib.rs` (crate parent) | `01B84CDFA3FEBFD067241D6F98DA8377491705F62D9C86055576410CFEE82C74` |
| `src/macros.rs` (macro parent) | `33ECDBE9D4878BB207E9BB30FE2D741B5F996933FC23C98A04BD33CB6A657C26` |
| `src/_src/mod.rs` (core parent) | `02F6C8219B19F8BFA271E9A9D20829057B9E3FE58B411BA6281B5D6FCAABE1DA` |
| `src/_src/compilation_cache_interface.rs` | `74E90E361D990276E1058F55F801C5AFC429157629BF5083ECD075162C283528` |
| `src/macros/_src.rs` | `A7A905D263E67AA876197A20A618EFE59E06DCBF66F0EBE1C41F9318EB2CD354` |
| `src/macros/_src/compilation_cache_interface.rs` | `48F8BC77D06BE9E8D618AF218F2D10E5FB6F446F894FDBC1C2CC4FABB51F3BD1` |
| `tests/compilation_cache_interface_test.rs` | `5F8B2C39DAADE93D55C7539F67427B65329C40E5E962FEC37917DBC08FA0E7F6` |
| `tests/lru_cache_test.rs` | `573F30F52635B1468CAA9B9AE457CCF429A6B8E9743C9C0A4DAB48917DEF0511` |

The refreshed local `rust-jax` graph contains all eight cache/core parent and
facade/test file nodes, has zero files whose path contains `jax/`, and reports `cycleCount: 0`,
`componentCount: 0`, with complete cycle enumeration. The `CacheInterface`
context is exact and includes incoming implementations
`src/_src/lru_cache.rs:LruCache` and
`tests/compilation_cache_interface_test.rs:MemoryCache`, plus the `get` and
`put` methods. Method-level incoming-call context is lower-bound because the
index reports receiver-typing drops (14 for `get`, 1 for `put`); this is an
analysis limitation, not evidence that consumers are absent.

The whole Rust index must not be called globally clean: concurrent non-cache
work (notably dtype/config edits) makes whole-index freshness unknown. The
guard and hashes establish only the cache-slice receipt above.

## Canonical graph deactivation preview

The source-owned subtree remains active and consists of exactly 11 nodes:
the file, `CacheInterface`, its `self` and `_path`, `get`/`put`, two abstract
method decorators, and the `key`/`key`/`value` parameters. Its 10 internal
edges are active. The 12 crossing edges remain active: `StrictABC`, folder
and project ownership, the compilation-cache callers, `VerificationCache`
accesses/calls, and the two method consumers. The complete IDs and edge list
are persisted in `.degraph/cache-interface-canonical-status-preview-20261211.json`.

Verdict: the facade gap is closed, and the bounded 11-node source subtree is
eligible for root’s explicit deactivation review. This review does not call
`set_node_status`; root must decide any mutation, and all crossing consumers
must remain active. This slice is not a whole-project completion claim.
