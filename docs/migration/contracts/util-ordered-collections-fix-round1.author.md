# Ordered collection second-probe fix round 1

Status: bounded source-faithful correction for the pinned JAX 0.12.1
checkout (`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`), 2026-12-12. This
round owns the `OrderedSetProtocol::add` path in `src/_src/util.rs`, its
focused regressions in `tests/util_test.rs`, and this evidence note. It does
not change macros, Cargo configuration, core/native code, graph/index data, or
the broader utility module.

## Correction

`OrderedSetProtocol` now owns each value once and stores membership and
insertion order as indices into that owned entry vector. `add` performs the
source sequence exactly: a full membership probe, an independent full
`set.add` probe (including a second hash and equality callback), then the
ordered-list append. A second-probe error is propagated before any state is
mutated, preserving the original `SourceError` class, message, and cause.

When the first probe is absent but the second probe finds an equal value, the
entry is appended to ordered storage while remaining absent from membership,
matching the source's branch decision and separate `elts_set`/`elts_list`
state. Identity checks remain first on hash matches, including `Arc` alias
identity; `update` still stops at the first item error and retains prior
state.

## Verification

- `cargo test --test util_test`: 33 passed.
- `cargo clippy --test util_test -- -D warnings`: passed.
- The focused regression records candidate callback order
  `hash, equality, hash, equality`, asserts the second equality error and
  unchanged ordered state, and separately covers the second-probe-found
  duplicate state by asserting that the appended candidate remains absent from
  membership. Existing identity and second-hash failure tests remain green.

This evidence is bounded to the ordered collection/protocol implementation
and does not claim completion of the broader `util` callers, native/provider
boundaries, or active translation graph.
