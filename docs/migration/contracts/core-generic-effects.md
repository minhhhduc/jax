# Core generic abstract-evaluation effects contract

Status: source-verified bounded implementation handoff, 2026-12-12. This
document does not implement callback storage, tracing, arrays, or a Primitive
evaluator.

## Authority and mapped symbols

The source authority is JAX 0.12.1 at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`:

| Source | Rust target | Bounded role |
| --- | --- | --- |
| `jax/jax/_src/core.py:729-732` `_effect_free_abstract_eval` | `src/_src/core.rs` | lazy callback wrapper returning the callback result and `no_effects` |
| `jax/jax/_src/core.py:735-739` `GenericEffect` and registrations | `src/_src/core.rs`, reusing `src/_src/effects.rs` | frozen primitive-identity effect and three type registries |
| `jax/jax/_src/core.py:741-744` `_generic_effectful_abstract_eval` | `src/_src/core.rs` | lazy callback wrapper returning the callback result and one `GenericEffect` |
| `jax/jax/_src/core.py:690-700` registration methods | future Primitive callback storage | wrapper installation and original-callback return identity |

The pinned upstream blobs are `core.py`:
`61397a0c2edd561e1b15630c0c01fbea6e51bb0f` and `effects.py`:
`c5d2734eed929b1b1b212c0323fb502c07c76f83`. The current primary Rust blobs
are `src/_src/core.rs`:
`fcd74dbe7361d08ccd193a8c116a351216c2350f` and `src/_src/effects.rs`:
`24343da050f404482a729edf7ede418bd6c83`.

The identity-bearing `Primitive` implementation is accepted in the separate
candidate worktree (`0f6f57b094d53b6b702371995b53ac68d45fae63`, review head
`0ffc9801b3a493c4424aa1cb71267fb47b4ea94c`), but is not yet in the primary
branch. This contract depends on that `Primitive` identity design, not on the
primary branch's current opaque `PrimitiveRef` alone.

## Exact source behavior

`_effect_free_abstract_eval(rule)` returns a new wrapper without invoking
`rule`. Each wrapper invocation calls `rule(*args, **kwargs)` exactly once and
returns `(rule_result, no_effects)`. Positional order, keyword names and
insertion order, the callback's returned object, and callback failures are
preserved. The wrapper does not catch, translate, or attach an effect to a
failure.

`_generic_effectful_abstract_eval(rule, prim)` has the same lazy, one-call,
forwarding, and failure behavior. After a successful callback it returns
`(rule_result, {GenericEffect(prim)})`. The callback result is not unpacked,
copied, or converted. `GenericEffect(prim)` is created for the exact primitive
identity supplied to the factory; the primitive name is not an identity key.

The registration methods use those factories as follows:

```text
def_abstract_eval(rule):
    self.abstract_eval = _effect_free_abstract_eval(rule)
    return rule

def_effectful_abstract_eval(rule):
    self.abstract_eval = rule
    return rule

def_effectful_abstract_eval2(rule):
    self.abstract_eval = _generic_effectful_abstract_eval(rule, self)
    return rule
```

The returned value is the original callable, not the wrapper, primitive,
effect set, or callback result. `def_effectful_abstract_eval` is direct and is
not part of either wrapper helper.

`GenericEffect` is `@dataclasses.dataclass(frozen=True, slots=True)` with one
field, `prim`. It has no mutable fields or custom comparison. Python's
`Primitive` uses object identity equality/hash, so two GenericEffect values are
equal and hash-equivalent exactly when their `prim` fields refer to the same
Primitive identity. Two distinct same-name primitives produce unequal effects.
The class is registered in exactly these source registries:

- `lowerable_effects`;
- `control_flow_allowed_effects`; and
- `custom_derivatives_allowed_effects`.

It is not registered in `remat_allowed_effects`, `ordered_effects`, or any
other registry by this slice.

## Fit with the existing Rust effects model

`src/_src/effects.rs` already provides the correct boundaries:

- `Effect` defaults to marker/object identity and allows a value effect to
  override `value_eq` and `value_hash`;
- `EffectValue` is the cloneable type-erased element and requires a value hash
  whenever value equality is overridden, otherwise equal GenericEffect values
  would receive different identity hashes;
- `Effects` uses source-hash buckets plus `source_eq`, so repeated insertion
  of the same primitive's GenericEffect must deduplicate while distinct
  primitive identities remain separate; and
- `EffectTypeSet` snapshots registered type IDs before calling
  `is_instance_of`, making registry membership re-entrant-safe.

The smallest source-shaped Rust representation is therefore a public
`GenericEffect` in `core` containing one cloned `Primitive` handle. It should
implement `Effect` by:

1. downcasting the other value to `GenericEffect` and comparing
   `Primitive::same_identity` for `value_eq`/`source_eq`;
2. returning a stable hash derived only from the Primitive identity for
   `value_hash` (never the mutable name, flags, or callback state); and
3. retaining the default exact-type `is_instance_of` behavior.

The numeric hash value is not source-observable; equal values must hash alike
and renaming or replacing Primitive metadata must not change the effect hash.
Do not derive structural equality/hash for `GenericEffect`, introduce a second
effect collection, or wrap a `Primitive` in a second identity-bearing
allocation.

The three registry entries must be present on first registry access, not only
after a wrapper or `GenericEffect` has been constructed. The existing
`EffectTypeSet::with_initial` and const `TypeId::of` support this without a
`Once` hook: define one static initial `TypeId` slice containing
`ErrorEffect` and `GenericEffect`, and use it for exactly
`lowerable_effects`, `control_flow_allowed_effects`, and
`custom_derivatives_allowed_effects`. Keep `remat_allowed_effects` on its
`ErrorEffect`-only initial slice. Registration is type-level and independent
of any particular Primitive. Do not add a global Primitive registry,
inventory/linker discovery, or static closure initialization.

`effects::no_effects` is the existing canonical empty value
(`LazyLock<Effects>`). The standalone effect-free wrapper may return a
`&'static Effects` borrow of that canonical value, preserving its identity;
it must not silently return an owned clone, `None`, a string marker, or a
fabricated effect. The generic wrapper returns an owned `Effects` containing
one `GenericEffect`. These bounded helpers need not force both results through
one owned-container type. The final stored Primitive callback/result ABI is
still unresolved and is outside this slice.

## Minimal callable seam without a fake evaluator

The wrappers can be implemented and tested independently of full Primitive
dispatch with a generic Rust callable. Python's source helper accepts generic
`*args, **kwargs`; it does not mandate concrete aval types. The following is
only a useful Rust adapter/test seam for the current core shape, not a
source-defined callback ABI:

```text
rule: FnMut(&[AbstractValueRef], &JaxprParams) -> Result<Output, Error>

effect_free_abstract_eval(rule)
  -> FnMut(&[AbstractValueRef], &JaxprParams)
       -> Result<(Output, &'static Effects), Error>

generic_effectful_abstract_eval(rule, primitive)
  -> FnMut(&[AbstractValueRef], &JaxprParams)
       -> Result<(Output, Effects), Error>
```

This is a standalone provider/test seam, not permission to select the final
Primitive callback ABI. Where the adapter is used, it preserves positional
payload order, the existing insertion-ordered `JaxprParams` handle, generic
callback output identity, and the callback's error type. If kwargs are part
of a later adapter, they must be forwarded with their names and insertion
order unchanged. The wrapper must invoke the callback before adding the
GenericEffect, and must return its `Err` unchanged. A `Fn` callback works
through the `FnMut` bound; stateful callback ownership, thread-safety, and
storage lifetime remain Primitive decisions.

If a later callback ABI needs richer values, it must replace this seam with an
explicit provider input/output type while retaining the same observable
rules. Do not erase values to `CoreIrValue`, stringify kwargs, sort them, or
call an eager implementation callback from abstract evaluation.

## Dependency frontier and callers

Project-local GitNexus was queried against the pinned upstream `jax` index
using the repository-local CLI/helper and explicit repository selection. The
index reports FTS unavailable but source content retained:

- `_effect_free_abstract_eval` has an exact incoming call from
  `Primitive.def_abstract_eval` and no outgoing calls beyond the callback
  invocation represented in its retained source;
- `_generic_effectful_abstract_eval` has an exact incoming call from
  `Primitive.def_effectful_abstract_eval2`;
- `GenericEffect` extends `effects.Effect`, owns only property `prim`, and has
  a lower-bound incoming import set because `Effect` has 38 implementations
  and dynamic dispatch is not fully graph-resolvable; and
- the direct pinned source search finds no other baseline call to
  `def_effectful_abstract_eval2` or `GenericEffect`. The method remains an
  extension boundary for future callers.

The registered effect types are consumed by the existing source families:
control-flow checks in `lax/control_flow`, custom-derivative checks in
`custom_derivatives.py`, and lowering/serialization paths. Rust's existing
`EffectTypeSet` and `Effects` are therefore the only required effect
dependencies for this bounded slice. Arrays, dtypes, tracers, native code,
Jaxpr evaluation, and bind/trace dispatch are not required to implement the
standalone wrappers, but are required before Primitive abstract-eval callbacks
can be wired to all upstream callers.

The primary Rust GitNexus index is source-current for the primary docs-only
baseline represented by its indexed commit (`4b7e574be38be90dd69b0a9d66b813fe4967f158`,
313 files, 6,640 nodes, and 11,608 edges). It is stale only with respect to
the separate candidate Primitive worktree; that candidate is not current
graph evidence. No graph or index refresh/mutation was performed.

## Ready pieces and unresolved choices

Ready independently:

- the explicit `GenericEffect` value type and its identity-based
  `Effect`/hash behavior once the accepted Primitive handle is integrated;
- const initial registration of GenericEffect in exactly the three existing
  type sets;
- generic standalone wrapper functions using the provider-shaped callable
  seam above; and
- focused tests for laziness, one callback call, ordered params, callback
  output/error preservation, effect cardinality, identity/hash, duplicate
  insertion, and exact registry membership.

Still unresolved and must not be silently chosen by this slice:

1. The callback ABI and ownership used by `Primitive` fields (`Fn`, `FnMut`,
   erased provider trait, lifetimes, `Send`/`Sync`, and typed output/error).
2. Whether `GenericEffect` is publicly re-exported from a future extension
   namespace; it must remain the same core type and must not be duplicated.

These are representation/ABI decisions, not reasons to fabricate eager arrays,
Python callbacks, a generic Primitive registry, or a successful abstract eval
fallback.

## Decorator lookup

The canonical lookup in `docs/migration/decorator-macro-map.md` has no general
dataclass attribute macro. Its source-specific rows for
`dataclasses.dataclass(frozen=True, slots=True)` are still active mapping work
(rows 113-115): a Rust implementation may use an explicit immutable
fixed-field struct with manual identity-aware equality/hash as an interim
mapping, but that does not close the dataclass contract. A real macro
equivalent must be reviewed before this source node is marked complete.

## Focused test contract

Translate tests without executing Python:

1. Factory construction does not call the callback; each invocation calls it
   once and preserves positional order and `JaxprParams` insertion order.
2. A callback returning an identity-bearing output is returned unchanged by
   both wrappers; callback errors preserve their original Rust error value and
   no effect set is returned.
3. Before constructing either wrapper or effect, first access to each of the
   three allowed registries already contains GenericEffect; the rematerial-
   ization registry does not. The effect-free wrapper returns the canonical
   `no_effects` borrow; the generic wrapper returns exactly one GenericEffect
   for the supplied Primitive.
4. Cloned Primitive handles yield equal/hash-equivalent GenericEffect values;
   fresh same-name primitives do not. Repeated insertion of the same effect
   deduplicates, while distinct primitive identities remain separate.
5. `lowerable_effects`, `control_flow_allowed_effects`, and
   `custom_derivatives_allowed_effects` contain GenericEffect; rematerialization
   and unrelated type sets do not gain it.
6. The static initial slices make registration idempotent on repeated first
   access and remain safe under concurrent access; callback failure does not
   attach a GenericEffect or invoke the callback a second time.
7. Once Primitive registration storage exists, `def_abstract_eval` and
   `def_effectful_abstract_eval2` return the original callback identity and
   install the corresponding lazy wrapper without changing Primitive identity,
   name, flags, or effect metadata.

No full bind/trace, array, native backend, or numerical runtime check is
claimed by this bounded contract.
