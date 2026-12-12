# Effects round-one review

Source reviewed: `jax/jax/_src/effects.py` from JAX 0.12.1
(`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`). Rust scope:
`src/_src/effects.rs`, `tests/effects_test.rs`, and the effects contract.

## Findings and resolutions

1. **Source-hash buckets.** A `HashSet<EffectValue>` cannot reproduce the
   source behavior where `JaxprInputEffect` equality can cross subclasses while
   its class-sensitive hash selects a different bucket. `Effects` now stores
   `HashMap<u64, Vec<EffectValue>>` buckets and uses explicit
   `source_hash`/`source_eq`; Rust's ordinary `EffectValue` `Eq`/`Hash` remain
   internally consistent.
2. **Registry callback reentrancy.** `EffectTypeSet::contains` snapshots the
   registered `TypeId`s and releases the mutex before calling
   `is_instance_of`, so a callback can register another type without
   deadlocking. A reentrant test covers this path.
3. **Error ordering.** Rust `Ord`/`PartialOrd` are not implemented because
   Python's `total_ordering` comparison key can tie for values that are unequal
   by dataclass equality. `source_cmp` and explicit `source_lt`, `source_le`,
   `source_gt`, and `source_ge` preserve the source behavior; `source_sort`
   provides the ordering-key adapter.
4. **Input-effect class preservation.** `JaxprInputEffectClass` and
   `JaxprInputEffectAdapter` retain a concrete source class ID across
   replacement independently of the Rust input type parameter. Standard Rust
   equality/hash use input-only equality/hash, while the explicit source
   projections retain class-sensitive source behavior.
5. **Typed metadata.** `ErrorType` and `DtypeValue` retain typed erased
   equality/hash values while ordering uses their display strings. `ShapeDim`
   supports arbitrary-precision integers and symbolic values; no lexical
   ordering is claimed for symbolic dimensions beyond the current metadata
   adapter.

## Verification

- `cargo test --test effects_test`: 13/13 passed.
- `cargo clippy --all-targets -- -D warnings`: passed.
- `cargo fmt -- --check`: passed.
- Regression tests cover marker identity, typed error identity versus display
  ties, source comparison quirks, source-hash bucket behavior, reentrant
  registry callbacks, concrete-class-preserving replacement, derived-type
  membership, large/symbolic shapes with an owner comparator hook, and global
  registry defaults.

Downstream effects consumers remain active until their Rust translations are
available; no graph/index state was changed by this review.

