# `jax._src.util` ordered collections

## Source mapping

This bounded slice translates the pinned JAX 0.12.1 implementation at commit
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`:

| Python source | Rust implementation |
| --- | --- |
| `jax/_src/util.py:617-623`, `stable_unique` | `src/_src/util.rs::stable_unique` |
| `jax/_src/util.py:625-649`, `OrderedSet.__init__`, `add`, `update`, `__iter__`, `__len__`, `__contains__` | `src/_src/util.rs::OrderedSet` |
| Function-like source-facing forms | `src/macros/_src/util.rs::stable_unique!`, `ordered_set!`, `stable_unique_fallible!`, `stable_unique_protocol!`, `ordered_set_protocol!`, `fallible_ordered_set!` |

The upstream `stable_unique` expression is `dict.fromkeys(it).keys()`: input
iteration is eager during dictionary construction, and the resulting keys view
iterates in first-insertion order. Rust returns an ordered `Vec<T>` for this
homogeneous static equivalent. `OrderedSet` stores a `HashSet<T>` for
membership and a `Vec<T>` for source-order iteration; duplicate additions are
ignored and `update` visits its input in encounter order.

## Ownership and dynamic-protocol limits

Rust requires `T: Eq + Hash + Clone`. The clone is explicit: Python stores
object references in both the dictionary/set and ordered list, while this
homogeneous Rust adapter owns values in both containers. The source class has
no custom `__repr__`, `__eq__`, or `__hash__` implementation, so this slice
does not invent `Debug`, value equality, or hashing for `OrderedSet` itself.
`Default` and `is_empty` are Rust ergonomics only.

Python user-defined `__hash__` and `__eq__` methods may raise while
`dict.fromkeys`, `set.add`, membership, or update executes. The static
`stable_unique`/`OrderedSet` adapters retain their infallible `Hash`/`Eq`
contracts. The source-backed `HashProtocol`/`EqProtocol` seam provides the
fallible equivalent when a consumer needs those dynamic callbacks: errors are
returned as the original `SourceError`, including its class and cause. The
fallible iterator form also propagates an input iterator's `SourceError`.

`stable_unique_fallible` eagerly consumes its input and returns the first value
for each key. `OrderedSetProtocol` owns each value once in an entry vector and
uses index views for membership and ordered iteration; the value used for
iteration is therefore the same owned object used for membership when it is in
the source set. `Arc` adapters preserve shared identity explicitly. Membership
computes the candidate hash first, checks identity before equality on hash
collisions, and `add` performs an independent second set probe before mutating
state. Thus a hash/equality failure cannot leave a partial append, while
`update` stops at its first failure and retains prior entries. In the
stateful-protocol edge case where the first probe is absent and the second probe
finds an equal value, the ordered list can contain an entry that is not in the
membership view, matching the source's separate containers.

## Graph/caller evidence

The upstream GitNexus/depgraph evidence identifies `stable_unique` callers in
`jax/_src/interpreters/pxla.py:1008-1012` (`lower_sharding_computation`) and
`OrderedSet` construction/use in `jax/_src/interpreters/partial_eval.py:50,
874-875`. The persisted interpreter graph records the four `stable_unique`
calls as unresolved cross-file calls; the full reference graph records the
class methods and their `elts_set`/`elts_list` relationships. These callers
remain outside this bounded util implementation and graph state remains
active.

## Verification

- `cargo test --test util_test`: 31 passed.
- `cargo clippy --test util_test -- -D warnings`: passed.
- `rustfmt --edition 2024` passed for the three owned Rust files.

Focused tests cover eager one-shot input consumption, first-occurrence order,
one-time macro evaluation, duplicate suppression, update order, membership,
length, iteration, constructor macro forwarding, dynamic identity-before-equality,
collision failures, hash failures, and fallible iterator/update propagation.
The broader `util.py` helpers, callers, and native/provider utility boundaries
remain active.
