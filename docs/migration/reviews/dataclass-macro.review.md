# Dataclass macro review

Candidate reviewed: `c7186416287e0351ebb0aebe532c11416a056432` in the
`dataclass-macro` worktree. The comparison target is the pinned JAX 0.12.1
source at `f89b64d60e936e8612f15d8d5dd0c0003d5007fb` and the corrected
`dataclass-macro` contract.

## Findings

### P1 — generated equality does not add field bounds

`jax-macros/src/lib.rs:377-387` emits `PartialEq` and `Eq` using the
struct's original generics and where-clause verbatim. It does not add the
bounds required by the generated field comparisons. A minimal external
fixture is:

```rust
extern crate jax;

#[jax::_src::deprecations::dataclass(eq = derive)]
struct Generic<T> { value: T }
```

Compiling this against the candidate fails in the macro expansion with
`E0369: binary operation == cannot be applied to type T`, requiring
`T: PartialEq`. The macro's documented generated `eq=derive` path therefore
cannot compile an otherwise valid generic dataclass. The existing generic
fixture uses `eq=preserve` and does not exercise this path. Generate bounds
from the field types (including `PartialEq`/`Eq` and any existing where
predicates), or reject this unsupported shape with an explicit macro
diagnostic rather than emitting an uncompilable impl.

### P2 — `order = preserve, eq = none` is accepted despite being invalid

The option parser at `jax-macros/src/lib.rs:141-148` accepts `order =
preserve` but discards the option and never checks it against `eq`. The
following candidate compiles successfully (with only an unused-struct
warning):

```rust
#[jax::_src::deprecations::dataclass(order = preserve, eq = none)]
struct Incompatible { value: bool }
```

The corrected contract requires `order` with `eq = none` to be a compile-time
macro error. Retain an order mode long enough to validate this combination;
`order = preserve` may still emit no ordering impl, but it must enforce the
source-compatible option constraint.

### P2 — contradictory generated derives produce downstream duplicate impls

The macro does not diagnose generated impls already requested on the item.
For example:

```rust
#[derive(Debug, PartialEq, Eq)]
#[jax::_src::deprecations::dataclass(eq = derive, repr = rust_debug)]
struct Duplicate { value: bool }
```

The compiler reports three `E0119` conflicting-implementation errors for
`PartialEq`, `Eq`, and `Debug`, originating in the expansion. The contract
requires contradictory/duplicate generation to be diagnosed or avoided, and
the compile-fixture requirements explicitly include duplicate generated impl
diagnostics. Add a narrowly scoped derive/option conflict check (or an
explicit preserve mode requirement) and an individual fixture; do not rely on
opaque downstream errors.

## Bounded acceptance

The generated `DeprecationState` path is source-faithful for its current
slice: declaration-order constructor/default handling, boolean source repr,
equality, `Default`, direct constructor, and both bang forms are covered and
pass. Boolean defaults and factory paths are evaluated in the generated
constructor, with the focused factory test confirming one call per instance.

`NameStack` and `GenericEffect` use `init/eq/hash/repr = preserve`; their
manual constructors, identity/value equality and hashing, debug/source repr,
and defaults remain intact. `ErrorEffect` is not falsely claimed as a macro
consumer: its source comparator and manual equality/hash/debug behavior stay
in the existing implementation. `SourceMap`, source hash adapters, generic
reflection, slots replacement identity, and dynamic frozen assignment remain
active frontiers as documented; no broad runtime or native behavior was
introduced.

The compile-fixture harness is sound for the checked path: it selects the
current `jax` rlib from Cargo JSON compiler-artifact messages, gathers
dependency directories from those artifacts, and invokes each invalid fixture
independently while rejecting missing-crate failures. The repository's shared
fixture coverage also exercises a custom target directory; this dataclass
suite itself uses the default target. The missing generic-bound, order
compatibility, and duplicate-impl cases are coverage gaps, not artifact
selection failures.

## Verification

Focused checks passed in the candidate worktree:

- `cargo test --test dataclass_macro_test --test dataclass_macro_compile_fixtures --test deprecation_test --test source_info_util_test --test effects_test --test core_generic_effects_test` — 64 tests passed.
- The same six targets under `cargo clippy ... -- -D warnings` — passed.
- `cargo fmt --all -- --check` — passed.

No source, test, Cargo, graph, index, commit, or push changes were made by
this review.
