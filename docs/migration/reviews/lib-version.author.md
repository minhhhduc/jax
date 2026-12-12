# `jax._src.lib` pure version gate — author review

Baseline: JAX 0.12.1 (`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`),
`jax/jax/_src/lib/__init__.py:48-81`.

Implemented the bounded pure translation at `src/_src/lib/mod.rs` and its
function-like forward at `src/macros/_src/lib/mod.rs`. The function parses the
same ASCII dotted numeric prefix as the source regex, accepts arbitrary
suffixes, rejects leading text/non-ASCII digits, preserves arbitrary-length
components with `BigInt`, and compares tuples without padding. Parsing order is
JAX, minimum, then native; parse diagnostics retain the offending original
input while intentionally using the source text `jaxlib`. Bound failures retain
original strings and match the source messages exactly.

The macro is a one-call forward to the function, so each input expression is
evaluated once and all validation/error behavior stays shared. Native module
discovery, feature guards, bindings, and provider/version acquisition remain
active pending the native bootstrap and platform decisions; this slice adds no
native imports or fake installed version.

Focused checks are in `tests/lib_version_test.rs`, covering suffixes,
non-ASCII and leading-text rejection, malformed dotted suffix stopping,
tuple ordering, parse order, huge components, exact bound errors, and macro
evaluation order. After the coordinator released the temporary wiring freeze,
the author added the `lib` exports in `src/_src/mod.rs` and
`src/macros/_src.rs`.

Verification: `cargo test --test lib_version_test` passed all six tests;
`cargo clippy --test lib_version_test -- -D warnings` and
`cargo fmt --all -- --check` passed at the author handoff.
