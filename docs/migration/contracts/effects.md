# Effects migration contract

Source: `jax/jax/_src/effects.py` at JAX 0.12.1 (`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`).
The source partition is `jax-v0-12-1-partition-src-root-20261210`; its
`effects.py` nodes remain active until the coordinator verifies downstream
callers.

## Rust surface

- `Effect` is a marker trait. Its default policy is object identity, matching
  the empty Python base class. A unit-like Rust effect must not derive `Eq` by
  default, because distinct Python marker instances are distinct objects.
- `EffectValue` is the type-erased element for heterogeneous effect values.
  `Effects` is a source-hash-bucket collection, not a standard
  `HashSet<EffectValue>`: it uses explicit source hashes and source equality so
  Python's cross-subclass hash/equality quirk remains observable without
  violating Rust's `Hash`/`Eq` contract. Cloning a marker value keeps the same
  identity.
- `EffectTypeSet` is a synchronized process-global-compatible registry. Its
  `contains`, `filter_in`, and `filter_not_in` operations use
  `Effect::is_instance_of`, so a derived effect can report its base type just
  as Python `isinstance` does. Exact `TypeId` matching is not sufficient for
  derived effects.
- `JaxprInputEffect<I>` is generic rather than importing `core`: `I` can be an
  integer abstract-evaluation position now and a future `core::Var` adapter
  later. `replace` constructs the concrete class with the new input, rather
  than copying unrelated fields.
- `ErrorEffect` stores typed/erased `ErrorType` and `ShapeDtype` values, so
  equality and hashing retain the original value/type identity. Its ordering
  key alone projects exactly `(str(error_type), tuple((shape, str(dtype))))`;
  `source_cmp` and `source_lt`/`le`/`gt`/`ge` expose the source
  `total_ordering` behavior. These return a comparison error when symbolic
  dimensions need an owner-provided comparator; no lexical symbolic ordering
  is invented. No Rust `Ord` implementation invents a different tie-break for
  distinct values with the same source key.

## Python compatibility notes

Python `JaxprInputEffect.__eq__` accepts any subclass and compares only
`input`, while its hash includes the concrete class. That source combination
can violate Python's hash/equality contract across subclasses. The Rust
adapter compares compatible derived values by input and hashes only input for
standard collections, so equal values always hash equally;
`EffectValue::source_hash` retains the explicit class-sensitive source
projection for compatibility. Derived implementations declare compatible
membership/equality through `Effect`.

`JaxprInputEffectClass` and `JaxprInputEffectAdapter` preserve the concrete
source class ID across `replace` operations independently of the Rust input
generic. `ShapeComparisonProvider` and `ErrorEffect::source_cmp_with` provide
the future owner hook for symbolic dimensions. `source_sort_with` is the
fallible stable sorting adapter for `ErrorEffect`, and `source_sort` wraps the
default provider. On provider failure, the already-processed prefix may have
been rearranged; no transactional rollback is claimed.
ordinary Rust comparison operators are intentionally absent because the source
ordering key and dataclass equality are not a total-order law when distinct
typed errors have the same display string.

Python's `typing.Any` input is represented by the generic `I`; no `core` or
native backend type is fabricated in this module. Error/dtype values use
typed erased adapters, while shape dimensions support arbitrary-precision
integers and symbolic strings. Their owning modules can provide richer
adapters without changing the effect contracts.

The global registries are preserved with source names:
`no_effects`, `ordered_effects`, `shardable_ordered_effects`,
`lowerable_effects`, `control_flow_allowed_effects`,
`custom_derivatives_allowed_effects`, `remat_allowed_effects`, and
`partial_eval_kept_effects`. `ErrorEffect` is initially registered in the
four source registries that register it.

## Verification

`tests/effects_test.rs` covers marker identity, value equality and ordering,
input replacement, derived-class membership, safe cross-subclass hashing,
registry filtering, and default global registrations. The test uses no Python
oracle. The module is wired into `src/_src/mod.rs`; downstream integration
remains active until its consumers are translated.

