# Latest Rust GitNexus Check

This receipt records a fresh Rust-only GitNexus index and scoped queries. It
does not claim whole-project translation completion.

## Index run

- Repository: `rust-jax`
- Source: `D:/work/projects/rust-jax`
- Storage: `D:/work/projects/rust-jax/.gitnexus/rust-jax`
- Command: `gitnexus.cmd analyze --skip-git --name rust-jax --index-only --workers 2 --skip-fts`
- CLI: GitNexus `1.6.12`; Node `v24.15.0`; Windows `x64`
- Indexed at: `2026-12-10T11:36:13.981Z`
- Analyzer command exit: `0`; query command/tool exit: `0`
- Query results: no `isError: true` result was returned
- Index stats: 39 files, 430 nodes, 888 edges, 17 clusters, 26 flows
- Cycle check: `clean`, enumeration `complete`, 0 cycles
- FTS: unavailable because `--skip-fts` was requested; no installation was attempted

The upstream `jax` index remained separate and unchanged in the registry:
revision `f89b64d60e936e8612f15d8d5dd0c0003d5007fb`, 1,816 files, 65,337
nodes, 170,934 edges, indexed at `2026-12-09T17:31:44.918Z`.

## Coverage checks

The Rust query returned 11 current `.rs` files:

```text
src/_src/compilation_cache_interface.rs
src/_src/frozen_dict.rs
src/_src/mod.rs
src/_src/monitoring.rs
src/_src/path.rs
src/lib.rs
src/monitoring.rs
tests/compilation_cache_interface_test.rs
tests/frozen_dict_test.rs
tests/monitoring_test.rs
tests/path_test.rs
```

The file query found zero paths with a `jax/` prefix. The pending, unapproved
hardware draft was not counted as Rust coverage; it appears separately as
`tests/hardware_utils_test.rs.pending` and is the only file returned by the
`hardware_utils` path query.

## Path function/macro context

The exact context query found both `make_jax_dump_dir` symbols in
`src/_src/path.rs`:

- Function, lines 38–40: two incoming test calls and one outgoing call to
  `make_jax_dump_dir_with_env`.
- Macro, lines 80–82: exact symbol found, but no incoming/outgoing edges were
  reported. Macro expansion relationships are therefore not proven by this
  graph query.

## Hashes

Selected source and index metadata hashes from the same workspace state:

| Path | SHA-256 |
| --- | --- |
| `.gitnexus/rust-jax/meta.json` | `B97CAF3B834900065A09CC9A172AB810A7C5FF52B1891A8712B32DA4E545CDAF` |
| `.gitnexus/rust-jax/gitnexus.json` | `B97CAF3B834900065A09CC9A172AB810A7C5FF52B1891A8712B32DA4E545CDAF` |
| `src/_src/path.rs` | `041B2F3AFF079C82F1457E047ED24D0240B22140CEF234150A2BA9378435B065` |
| `tests/path_test.rs` | `6B75DBDAFB0F927EE4630658A8A188C42094B93F328F9D60F64C4B282BB677A0` |
| `src/_src/compilation_cache_interface.rs` | `74E90E361D990276E1058F55F801C5AFC429157629BF5083ECD075162C283528` |
| `tests/compilation_cache_interface_test.rs` | `03B23A21622EC03040158DE5DF95916BEF08DC55A5FC2719BC036F3534DF27F4` |
| `tests/hardware_utils_test.rs.pending` | `1DB2A13D67FFF94AEE1ECD4883ECEB037FF9947AE437FD62E2EE8D74DA1E647C` |

The machine-readable query receipt is
`.gitnexus/rust-jax/rust-check-latest.json`, with requests in
`.gitnexus/rust-jax/rust-check-requests-latest.json`.

## Limitations

- The Rust index includes project documentation and the pending draft in its
  39-file graph; the 11-file `.rs` query is the implementation coverage view.
- `docs/migration/work-queue.json` was skipped by the analyzer as a large
  generated file.
- Rust name-fallback resolution guessed 178 call edges across 26 caller/name
  pairs; these relationships require source confirmation.
- The graph is clean and complete for its enumerated scope, but this does not
  establish behavioral parity, native ABI compatibility, or whole-repository
  completion.
