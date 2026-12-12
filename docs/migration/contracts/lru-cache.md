# LRU cache contract

Source: `jax/jax/_src/lru_cache.py` (JAX 0.12.1). Rust mapping:
`src/_src/lru_cache.rs`, tests in `tests/lru_cache_test.rs`.

The Rust cache implements the existing `CacheInterface` with owned byte
vectors. Local cache entries retain the source names `<key>-cache`, optional
`<key>-atime`, and `.lockfile`. `max_size == -1` disables eviction, locking,
and atime files. Other limits use unbounded `BigInt` arithmetic; oversized
values are skipped, while empty values remain valid entries. Negative limits
other than `-1` therefore retain the source's oversized-value behavior rather
than being normalized.

Eviction scans direct cache files, treats missing atime files as zero, and
orders `(atime, key, file_size)` so equal timestamps have the source's
deterministic key tie-break. Access times are eight-byte little-endian Unix
nanoseconds. `std::fs::File` locking provides a real cross-process lock on the
current target; timeout polling returns a structured timeout error and an RAII
guard releases the lock on every success/error path.

The existing local path provider is reused for local directories. URI-like
nonlocal paths are rejected as an explicit untranslated `etils[epath]`
capability; no cloud path is treated as a successful local cache. `file://`
paths retain the source's local classification and are normalized to their
local path component.

Python `warnings.warn` for oversized values uses the shared
`deprecations::warn_with_category` provider with category `UserWarning` and
the source's default logical stack level. The injectable `WarningSink` remains
an adapter for tests or an embedding provider; the LRU module does not create
a second global warning policy or print directly to stderr. Debug logger
delivery remains an active runtime logging-provider concern; cache behavior
does not depend on logs.

The Python class method API is expressed by inherent Rust methods and the
existing `CacheInterface` function/macro forms; `lru_cache_get!` and
`lru_cache_put!` route through the same interface core. Coordinator wiring is
required in `src/_src/mod.rs`.
