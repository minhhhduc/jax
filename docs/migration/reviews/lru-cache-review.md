# LRU cache independent review

Review date: 2026-12-10

Scope: `jax/jax/_src/lru_cache.py`, `src/_src/lru_cache.rs`,
`jax/tests/lru_cache_test.py`, and `tests/lru_cache_test.rs`, with the
`docs/migration/contracts/lru-cache.md` contract and the existing
`CacheInterface`/local `Path` providers.

## Actionable findings

### P1 — Canonical `file:///C:/...` paths are normalized to the wrong Windows path

`src/_src/lru_cache.rs:335-340` only removes the literal `file://` prefix. On
Windows, `LruCache::new("file:///C:/cache", ...)` therefore passes
`/C:/cache` to `PathBuf`; this is a root-relative path whose first component is
`C:`, not the `C:\cache` drive path represented by the URI. The cache can be
created/read in an unintended directory, violating the contract's local
`file://` normalization and making a cache appear to lose entries when opened
through a canonical file URI.

Fix by parsing the local file URI through the existing local path provider (or
by handling the Windows drive/UNC forms explicitly), preserving the host and
drive semantics. Add Windows tests for both `file:///C:/...` and the accepted
`file://C:/...` spelling, and verify that the resulting `cache.path` is the
same directory as a direct `C:\...` path.

### P1 — Lock-release failures are silently discarded and can leave a live cache locked

`src/_src/lru_cache.rs:305-309` ignores the result of `File::unlock()` in
`LockGuard::drop`. If the operation body returns an I/O error and the unlock
also fails, the caller sees only the body result (or apparent success), while
the `LruCache` still owns the file handle and subsequent operations can time
out. The source's `finally: self.lock.release()` propagates a release failure;
the Rust RAII implementation must preserve cleanup/error visibility rather
than silently losing it.

Fix the operation boundary so unlock is attempted on every path and its error
is returned or combined with the body error (while retaining RAII as the
fallback for panic/unwind paths). Add a provider-level test that injects or
simulates release failure if the lock adapter permits it, and at minimum test
that body errors are followed by a successful operation after guard cleanup.

### P2 — Eviction sizes symlink entries differently from the source

`src/_src/lru_cache.rs:222-238` uses `DirEntry::metadata().len()`. Rust's
`DirEntry::metadata` reports metadata for a symlink itself rather than
following it, whereas the source uses `os.stat(cache_path)` at
`jax/jax/_src/lru_cache.py:180-186`, which follows a symlink. A pre-existing
`<key>-cache` symlink to a large payload can consequently be counted as only
the link size and remain in a bounded cache beyond `max_size`.

Fix the size query to follow symlinks (`fs::metadata(entry.path())`) to match
`os.stat`, or explicitly reject symlink cache entries with a documented parity
decision. Add a test covering a symlink when the target platform supports it.

### P2 — Oversize warning text does not preserve Python `repr` quoting

`src/_src/lru_cache.rs:342-360` always renders keys with single quotes. The
source interpolates `key!r` at `jax/jax/_src/lru_cache.py:138`, and Python picks
the quote style that minimizes escaping. For example, an oversized key
containing a single quote produces a double-quoted Python representation but a
backslash-escaped single-quoted Rust representation. This is externally
observable warning text and becomes relevant when the shared warning provider
is wired.

Fix by reusing the project's source-compatible Python string representation
helper (or porting its quote-selection and non-printable-Unicode rules), and
add a warning-message test for keys containing single and double quotes.

## Behavior checked with no finding

- Empty keys are rejected before filesystem work.
- Duplicate-key no-op ordering matches the source: the oversize check occurs
  before checking whether the cache key already exists.
- `max_size == -1` alone disables locking, atime files, and eviction. Other
  negative `BigInt` limits retain the source's oversize behavior; zero-length
  values remain valid for non-`-1` limits.
- Access times are eight-byte little-endian nanoseconds. Missing atimes sort as
  zero, malformed/short/long atime byte strings are accepted as unsigned
  little-endian integers, and the heap tuple preserves `(atime, key, size)`
  ordering.
- Lock acquisition uses a real cross-process file lock, finite/zero/negative,
  NaN, and infinity timeout handling follows the source's timeout predicate,
  and the guard releases on normal and error returns.
- `CacheInterface`, function-like macros, borrowed cache inputs, and argument
  evaluation-once behavior route through the same implementation. The focused
  macro/interface checks passed in the full all-target run.

## Integration residuals (not claimed complete)

These are known cross-slice items and are not counted as additional findings
against the bounded cache implementation:

- `WarningSink` at `src/_src/lru_cache.rs:41-46` is optional and string-only,
  so it cannot yet carry the source `warnings.warn(msg)` `UserWarning`
  category or reach the shared warning provider. The independent
  `full_scope_queue_luna` integration owner is addressing this; no completion
  claim is made here.
- Rust does not yet deliver the source's debug logger events for hits, misses,
  and evictions. Logging-provider integration remains active.
- Non-local/cloud paths are explicitly rejected as the untranslated
  `etils[epath]` capability, as required by the contract; they are not treated
  as successful local caches.

## Verification

Fresh checks on Windows:

- `cargo test --test lru_cache_test`: 12 passed.
- `cargo test --all-targets`: all current targets passed, including the 12 LRU
  tests.
- `cargo clippy --test lru_cache_test -- -D warnings`: passed.
- `cargo clippy --all-targets -- -D warnings`: passed.
- `cargo fmt --all -- --check`: passed.

## Graph/source evidence and limits

- The upstream checkout is detached at JAX `0.12.1`, commit
  `f89b64d60e936e8612f15d8d5dd0c0003d5007fb`. The source file's last source
  change is commit `f2587f795023b10fc908d44cc296af365ceca087`.
- The fresh `.degraph/partition-coverage-20261210.json` manifest includes
  `jax-v0-12-1-partition-src-root-20261210`, which contains
  `jax/_src/lru_cache.py` (all 23,689 nodes and 34,511 edges active in that
  root partition). The old connected depgraph `jax` store reports a different,
  stale 279,857-node graph and was not used for parity claims.
- Connected GitNexus exposes `rust-jax` at
  `D:/work/projects/rust-jax/.gitnexus`, indexed 2026-12-10T12:37:50Z with 54
  files, 914 nodes, and 1,972 edges. Its file list excludes `/jax/`; FTS is
  unavailable and the index has no commit because this checkout has no root
  git commits. Symbol context confirms `LruCache` implements `CacheInterface`;
  interface dispatch is a known lower-bound boundary. File impact reports no
  direct callers, which is not evidence of no callers.
- The connected GitNexus registry does not expose an upstream repository named
  `jax`; `.gitnexus/query-mcp.mjs` is configured for the Rust alias
  `rust-jax`. Therefore exact upstream source inspection and the fresh pinned
  partition manifest are the authoritative upstream evidence for this review.

## Round-1 scoped re-review receipt

Review date: 2026-12-10. Scope was limited to the four prior findings and the
author's changed LRU/test/provider lines.

- **Windows `file://` normalization: addressed for the submitted scope.**
  `src/_src/lru_cache.rs:369-388` now handles both `file:///C:/...` and
  `file://C:/...` drive spellings. The Windows-only test at
  `tests/lru_cache_test.rs:297-315` opened the same entry through both forms
  and compared canonical paths and values; it passed on this Windows host.
  A standard UNC URI (`file://server/share`) is not covered by the new test and
  remains a provider edge to verify before declaring all file-URI forms done.

- **Unlock-error precedence: addressed on normal and returned-error paths.**
  `src/_src/lru_cache.rs:289-303` explicitly calls `LockGuard::release()` and
  returns its error ahead of the operation result, matching Python `finally`
  precedence. `LockGuard::drop` remains an unwind/panic fallback where Rust
  cannot return a cleanup error. The new body-error/next-operation test at
  `tests/lru_cache_test.rs:160-170` passed, and no new lock regression was
  observed.

- **Symlink target sizing: addressed.**
  `src/_src/lru_cache.rs:238-240` now uses `fs::metadata(entry.path())`, which
  follows the target like Python `os.stat`. The Unix symlink eviction test at
  `tests/lru_cache_test.rs:172-186` passed when compiled for the current target
  (the target is Windows, so the Unix-only case is source-verified here rather
  than executed).

- **Shared Python repr: addressed.** `lru_cache.rs:178-182` now calls the
  shared `deprecations::python_repr`, made `pub(crate)` at
  `src/_src/deprecations.rs:513`. The new quote-selection assertions in
  `tests/lru_cache_test.rs:133-153` passed for single, double, and mixed quote
  keys.

### Round-1 residual warning-provider note

The default no-sink path now calls
`deprecations::warn_with_category(..., "UserWarning", ...)` and maps provider
promotion to `LruCacheError::Warning` (`src/_src/lru_cache.rs:184-189`), so the
shared category-aware provider path is present. The optional
`WarningSink = Arc<dyn Fn(&str)>` path at `src/_src/lru_cache.rs:42-47,184-186`
still cannot carry the `UserWarning` category or return a provider-promoted
error. This is an existing integration seam, not a regression introduced by
the four fixes; keep it with the independent warning/deprecation integration
owner and do not claim warning-provider parity complete.

### Round-1 verification

- `cargo test --test lru_cache_test`: **14 passed** on Windows.
- `cargo clippy --test lru_cache_test -- -D warnings`: **passed**.

No source or graph files were edited during this re-review; this receipt is the
only review update. This scoped result does not claim whole-project JAX
completion.

