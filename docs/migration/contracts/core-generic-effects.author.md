# Core generic abstract-evaluation effects implementation

This bounded implementation follows the source-verified contract in
`docs/migration/contracts/core-generic-effects.md` and JAX 0.12.1 at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`.

## Owned implementation

- `src/_src/core.rs` adds the immutable, private-field `GenericEffect`, whose
  equality and hash use the shared `Primitive` allocation. Its debug/display
  output reads the current primitive name, while renaming never changes its
  effect hash.
- The two source-shaped helpers are lazy generic Rust callable wrappers. The
  effect-free form returns a borrow of canonical `effects::no_effects`; the
  generic form constructs an owned singleton `Effects` only after its callback
  succeeds. Both call their callback once, preserve output/error values, and
  propagate `Err` unchanged.
- `src/_src/effects.rs` puts `ErrorEffect` and `GenericEffect` in one const
  initial `TypeId` slice for exactly the lowerable, control-flow-allowed, and
  custom-derivative registries. Rematerialization remains ErrorEffect-only;
  no initialization hook or Primitive registry is added.
- `src/macros/_src/core.rs` provides one-expression `$crate` forwards for both
  helper functions. The macro and function forms share the same runtime core.
- `tests/core_generic_effects_test.rs` covers lazy construction, callback
  count/order, payload and parameter forwarding, canonical empty-effects
  identity, callback output/error preservation, Primitive identity and mutable
  name/hash behavior, singleton deduplication, and macro forwarding.
- `tests/core_generic_effects_registry_test.rs` is a dedicated one-test
  integration binary. It forces first access and asserts the three allowed
  registries start with exactly `ErrorEffect` and `GenericEffect`, while
  rematerialization starts with `ErrorEffect` only and ordered, shardable, and
  partial-evaluation registries start empty. Only after those assertions does
  it construct probe effects and verify positive and negative membership.

The generic callable payload is intentionally an adapter seam. It does not
choose the unresolved callback storage ABI for a future Primitive evaluator,
nor does it add tracing, arrays, Python callbacks, or eager execution.

## Decorator mapping and remaining frontier

The canonical decorator lookup remains active for the source
`dataclasses.dataclass(frozen=True, slots=True)` node. The explicit Rust
struct is an interim mapping; no reusable dataclass macro is claimed here.
Primitive callback storage, registration methods, bind/trace dispatch, and
full abstract-value integration remain outside this slice.

No graph/index data or Cargo dependencies were changed.
