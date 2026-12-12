# GitNexus index recovery record

Date: 2026-12-10  
GitNexus CLI: 1.6.12  
Scope: `.gitnexus` index/storage/registry artifacts only.

## Incident

The root `.gitnexus` database was no longer the upstream `jax` index. Its
metadata identified `D:\work\projects\rust-jax` and reported a Rust graph
(54 files, 919 nodes, 1,995 edges, indexed at `2026-12-10T12:40:41.153Z`).
The separate `.gitnexus\rust-jax` slot was an older Rust graph (39 files, 430
nodes, 888 edges, indexed at `2026-12-10T11:36:13.981Z`). The registry still
associated the root slot with `jax`, so the slots were both unusable for their
intended repositories. The cause was a Rust refresh with
`GITNEXUS_STORAGE_PATH` unset; the analyzer selected the root storage path.

The original upstream database bytes were not available as an unchanged
snapshot after that overwrite. The upstream graph below was rebuilt from the
immutable checkout at the pinned commit; this record does not claim an
unchanged original DB was preserved.

## Recovery and retention

Before either rebuild, the overwritten artifacts were moved to:

```
.gitnexus/recovery-archive-20261210-194842/
```

That archive contains the wrong root `lbug`, `meta.json`, `gitnexus.json`,
`graph-csv`, `parse-cache`, and `parsedfile-cache`, the previous complete
`rust-jax` slot, and `registry-before-rebuild.json`. Existing baseline receipts
(`baseline.json`, `analysis*.log`, findings/flows, request/result files, and
the local MCP helper) remained in place.

## Rebuilt slots

Rust was rebuilt with the storage path explicitly set to
`.gitnexus\rust-jax`:

```
GITNEXUS_HOME=D:\work\projects\rust-jax\.gitnexus
GITNEXUS_STORAGE_PATH=D:\work\projects\rust-jax\.gitnexus\rust-jax
gitnexus.cmd analyze D:\work\projects\rust-jax --name rust-jax --skip-git \
  --index-only --skip-fts --workers 2 --force
```

The resulting metadata reports 55 files, 934 nodes, 2,011 edges, 44
communities, and 80 flows. A Rust MCP file query returned 21 `.rs` paths;
the explicit `jax/`-prefix count was zero. The Rust `check` query reported
`status: clean`, `enumeration: complete`, and `cycleCount: 0`.

After the Rust source changed during the first verification pass, that
intermediate Rust slot was also retained as
`rust-jax-before-refresh-20261210-200132/` in the archive. The final refresh
used the same isolated command and current source, and reports 57 files, 955
nodes, 2,062 edges, 44 communities, and 82 flows. Its final MCP receipt is
`mcp-rust-verify-final.jsonl` (with the matching stderr log).

`cargo test --all` was also run against that current source: all listed Rust
tests passed (including the LRU-cache, deprecation, FrozenDict, hardware,
monitoring, path, sourcemap, and version suites), with no failures.

## Refresh guardrail

To prevent a future Rust refresh from selecting the upstream root slot, the
repository-local wrapper
`.agent/skills/review-rust-jax/scripts/analyze-rust.ps1` was added. It resolves
the workspace from `$PSScriptRoot`, asserts that the source is the Cargo
workspace and that `.gitnexus/rust-jax` is distinct from the upstream root,
snapshots upstream `meta.json` and `lbug` SHA-256 identities, and restores the
caller's process environment in `finally`. It runs the installed CLI with the
following arguments and no global configuration changes:

```
gitnexus.cmd analyze D:\work\projects\rust-jax --name rust-jax --skip-git \
  --index-only --skip-fts --skip-skills --skip-agents-md --workers 2 --force
```

The first end-to-end wrapper attempt intentionally failed closed after native
exit `0` because Windows PowerShell 5.1 wrapped the registry JSON array and
the wrapper's alias check rejected the resulting nested value. The registry
and upstream hashes were unchanged. The parser was corrected to explicitly
enumerate the array, and the same wrapper then passed at
the `completed_at_utc` recorded in that receipt; the caller's sentinel
environment values were
observed restored. Its exact receipt is
`.gitnexus/rust-jax/analyze-rust-guard.last.json`, with upstream metadata and
database hashes equal before and after. The post-guard Rust graph reports 60
files, 1,062 nodes, 2,296 edges, 51 communities, and 91 flows.

This guard receipt validates storage isolation for that run only. It does not
claim that later source edits cannot make the graph stale; rerun the wrapper
after relevant Rust changes and repeat explicit `repo: "rust-jax"` MCP checks.

The upstream graph was rebuilt from `jax/`, whose checkout is detached at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`, with the recorded 2048 KB source
threshold (from the preserved analysis log):

```
GITNEXUS_HOME=D:\work\projects\rust-jax\.gitnexus
GITNEXUS_STORAGE_PATH=D:\work\projects\rust-jax\.gitnexus
GITNEXUS_MAX_FILE_SIZE=2048
gitnexus.cmd analyze D:\work\projects\rust-jax\jax --name jax --skip-git \
  --index-only --skip-fts --workers 2 --force
```

The resulting root metadata and registry report 1,816 files, 65,337 nodes,
170,934 edges, 2,874 communities, and 990 flows, with `lastCommit` equal to
the pinned commit. FTS remains unavailable because the extension download
returned HTTP 404; this is a known limitation and does not invalidate graph
or context queries.

## Verification receipts

Fresh explicit-repository MCP requests were run through
`.gitnexus/query-mcp.mjs` with `GITNEXUS_HOME` and the appropriate absolute
`GITNEXUS_STORAGE_PATH` set for each slot. Receipts are preserved in the
recovery archive:

* `mcp-upstream-verify.jsonl` and its stderr log: `jax` list/context/schema,
  `make_jit`, `value_and_grad_f`, `vmap_f`, lowering trace, relation counts,
  and the expected FTS-disabled warning from `query`.
* `mcp-rust-verify-final.jsonl` and its stderr log: `rust-jax` list, clean
  cycle check, no upstream-prefixed files, Rust path inventory, and
  `FrozenDict` context. The earlier `mcp-rust-verify.jsonl` is retained as an
  intermediate pre-refresh receipt.

Both commands exited with status 0; no `isError` result was observed.

