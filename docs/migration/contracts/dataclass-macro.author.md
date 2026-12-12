# Dataclass attribute macro: bounded implementation

Status: implemented first bounded slice on top of the corrected research
contract. The source authority is JAX 0.12.1 at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`; the real generated consumer is
`jax/_src/deprecations.py:88-90`:

```python
@dataclass(slots=True)
class DeprecationState:
  accelerated: bool = False
```

## Implemented behavior

`jax-macros::dataclass` parses named-field structs and emits real Rust code:

- `init = generated` emits a typed `new` and `with_all`; boolean immutable
  defaults are assigned in declaration order and `default_factory` paths are
  called by the generated constructor exactly once;
- `eq = derive` emits field equality and `Eq` for the actual field types;
- `repr = source_bool` emits Python-shaped `source_repr` and `Debug`, using
  `True`/`False` rather than Rust's lowercase boolean spelling;
- all-default structs receive `Default` through the generated constructor;
- duplicate options are diagnosed instead of silently selecting the last
  spelling;
- required fields after a defaulted field are rejected, matching the source
  constructor's declaration-order rule;
- `frozen` rejects public or crate-visible fields rather than pretending that
  omitted setters make a public Rust field immutable;
- `hash = derive` is rejected in this slice unless a future source-proven
  hash adapter is added. This prevents Rust `Vec` hashability from silently
  claiming Python list hashability.

Arbitrary default expressions, shared mutable/identity-sensitive defaults,
generic reflection, source-wide repr adapters, generated ordering, and
runtime Python `FrozenInstanceError` remain active. The field default parser
accepts only the proven immutable boolean constant form and a typed factory
path; it does not reevaluate arbitrary class-time expressions per instance.

The attribute is applied in preservation mode to the existing private,
source-specific `NameStack` and `GenericEffect` implementations. It emits no
duplicate constructors, equality, hash, or repr implementations for those
types. `ErrorEffect` is not annotated because its existing Rust/source repr,
hash, and ordering adaptation requires a separate fidelity decision.

`DeprecationState::new`, `DeprecationState::with_all`, and the direct,
crate-root, and source-facade `deprecation_state!` forms all share the same
generated constructor behavior. The source facade is in
`src/macros/_src/deprecations.rs`; no erased registry, Python runtime, GIL,
or forced `Send + Sync` storage was introduced.

## Tests

`tests/dataclass_macro_test.rs` covers generated default/constructor/equality/
repr behavior, direct and both bang forms, and preserved NameStack/
GenericEffect implementations. External compile fixtures cover a valid
generated struct, generic preservation, frozen-public-field rejection,
unsupported default rejection, and hash-generation rejection. Existing
deprecation, source-info, core, and effects tests remain regression coverage.

SourceMap is intentionally untouched: its public fields, sequence aliasing,
exact dataclass repr, and Python hashability remain active implementation
requirements. The broader dataclass inventory, `fields`/`asdict`/`replace`
reflection, slots replacement identity, and native/dynamic behavior remain
active as documented by the primary contract.
