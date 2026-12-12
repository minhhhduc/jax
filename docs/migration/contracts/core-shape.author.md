# Core shape slice author handoff

Owner: `core_shape_contract_luna`

Source: `jax/jax/_src/core.py`, JAX 0.12.1 commit
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`.

Rust files owned by this handoff:

- `src/_src/core.rs`: shape/dimension predicates, canonicalization, and
  memory-space helpers only;
- `src/_src/effects.rs`: the shared `ShapeDim::Owned` owner payload and
  comparison bridge required to retain source behavior;
- `src/macros/_src/core.rs`: seven direct function-like macro forwards;
- `tests/core_shape_test.rs`: source-derived focused tests;
- `docs/migration/contracts/core-abstract-shape.md`: contract and frontier;
- this author handoff.

The approved chunk does not implement `AbstractValue`, `ShapedArray`,
`typeof`, `shaped_abstractify`, tracing, AD, arrays, mesh, sharding, config
storage, native bindings, graph/index updates, or Cargo changes. `src/_src/mod.rs` adds only the minimal `pub mod core;` wiring after
the new source file exists.

## Required behavior

- `operator.index` is attempted first. `JAXTypeError`,
  `ConcretizationTypeError`, and `TracerIntegerConversionError` are TypeError
  subclasses and enter the source fallback; non-TypeError failures propagate.
- `is_symbolic_dim` is a fallible `dimension_as_value` attribute probe.
  `is_constant_dim` returns false for a non-concrete tracer and swallows all
  later index-probe failures. A second successful index probe returns the
  original dimension object, not the second integer.
- Shape iteration is lazy, stops at the first failure, and is repeated over the
  same provider for source diagnostic checks. Whole-shape text uses the source
  string projection; it is not an unconditional debug/repr conversion.
- Scalar shorthand exists only for the source integer family, including bool;
  bool maps to 0/1, integers retain arbitrary precision and negative values.
- `MemorySpace::{Device, Host, Any}` maps to provider-owned memory-kind values;
  `pinned_host` is Host, all other input strings are Device, custom attribute
  lookup preserves `hasattr` then `getattr`, and Any retains the source
  assertion error family.

## Shared-type blocker

The existing `effects::ShapeDim` is the shared dimension type. Real symbolic
dimensions require an owner-backed payload retaining type identity, source
equality, source hash, original value, and protocol behavior. The shared type
preserves `Symbolic(String)` metadata and adds
`ShapeDim::Owned(OwnedDimensionValue)`; it is never reduced to a display
string.

## Verification

The focused target passed 13/13 after the owner and macro additions. Full
workspace formatting, Clippy, and tests remain coordinator-owned verification.
No graph state or index status is changed by this handoff.
