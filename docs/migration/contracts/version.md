# Version contract

Source: `jax/jax/version.py` (JAX 0.12.1, release commit
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`). Rust mapping:
`src/version.rs`, with focused checks in `tests/version_test.rs`.

The Rust module keeps the source constants at `0.12.1` and minimum jaxlib
version `0.12.1`. Runtime selection has the same priority as the source:
release metadata, wheel suffix, source-tree git metadata, then a local-date
development version. Build selection additionally checks release/nightly
environment flags in their source order. Environment, Git, and local-date
providers are injectable for deterministic tests; the default path uses the
native process environment, direct `git` invocation, and platform local-time
APIs. Git/date failures fall back to the source-date version.

`_version_as_tuple` returns `BigInt` components so Python's unbounded integer
behavior is retained. It accepts Unicode decimal digits and preserves the
source's filtering of nonnumeric dotted components; invalid digit-like
components return a Rust error instead of panicking.

The Python `_build_py` and `_sdist` setuptools subclasses map to explicit Rust
callbacks: `run_build_py` removes an existing unreleased build copy before the
base copy, then rewrites metadata; `run_sdist` invokes the base release-tree
operation first, then rewrites metadata for unreleased builds. Released builds
leave copied files unchanged. `write_version_file` rewrites Rust
`RELEASE_VERSION` and optional `GIT_HASH` declarations, requiring exactly two
source markers and validating before writing.

Rust differences are limited to explicit callbacks and `Result` errors in
place of setuptools subclass dispatch and Python exceptions. Coordinator
wiring remains separate: `src/_src/mod.rs` must export the module when the
integration owner accepts the slice.

The source's setuptools-specific command classes are represented by the
adapter functions and remain active until an actual Rust packaging/build
caller uses and verifies them. No Python runtime or Python build helper is
used.
