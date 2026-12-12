# Source-info name-stack author evidence

Status: bounded metadata slice, 2026-12-12.

## Source mapping

The pinned definitions at `jax/jax/_src/source_info_util.py:95-145` map as
follows:

| Source symbol | Rust mapping | Behavior covered |
| --- | --- | --- |
| `Scope(name)` | `Scope::new`, `Scope::name` | Immutable name; source-style repr; equality/hash by tuple field |
| `Transform(name)` | `Transform::new`, `Transform::name` | Immutable name; source-style repr; equality/hash by tuple field |
| `NameStack(stack=())` | `NameStack::new`, `Default` | Private immutable storage and read-only `stack()` view |
| `NameStack.extend` / `.transform` | `NameStack::extend` / `.transform` | Fresh value, preserved order, no input mutation |
| `NameStack.__getitem__(slice)` | `NameStack::slice` / `slice_protocol` / `slice_bigints` | Python start/stop/step defaults, negative bounds, arbitrary-width bounds, reverse steps, zero-step `ValueError`; fallible `__index__` providers are queried step/start/stop |
| `NameStack.__len__` | `NameStack::len` | Entry count |
| `NameStack.__add__` / `__radd__` | `add`, `radd`, `Add` implementations | Fresh concatenation preserving left/right order |
| `NameStack.__str__` | `Display` | Reverse traversal, transform wrapping of the latest name, slash joining |
| `new_name_stack(name='')` | `new_name_stack`, `new_name_stack_with_name` | Empty default and no empty scope for an empty name |

`Scope` and `Transform` are source `NamedTuple` subclasses. Python tuple
equality/hash compare their field values without requiring matching subclass
types, so the Rust cross-type implementations and `NameStackEntry` equality
also compare names only. Rendering retains the variant because `wrap` is
variant-specific.

Rust has no optional positional function arguments or Python tuple integer
`__getitem__` overload. The function form therefore exposes an explicit empty
`new_name_stack()` plus `new_name_stack_with_name(name)`, and slicing is
explicitly slice-only with optional `PyIndex` bounds. The source-style bang
form supports both `new_name_stack!()` and `new_name_stack!(name)` under
`jax::macros::_src::source_info_util`; both forward to the canonical module.

Slice endpoints remain arbitrary precision until source clamping. A zero
step returns `SourceErrorClass::ValueError` with the source text
`slice step cannot be zero`. Integer indexing is intentionally not invented:
the pinned annotation is slice-only even though Python's runtime may accept an
integer through dynamic dispatch. The Rust adaptation exposes only the typed
slice path.

The infallible `PyIndex` path and fallible `IndexProtocol` path share the same
arbitrary-precision normalization. `slice_protocol` converts providers in
source order (step, start, stop), returns the original `SourceError` without
normalization on failure. A converted zero step returns immediately before
start or stop providers are queried; otherwise the shared normalizer applies
clamping.

## Untranslated remainder

Traceback capture, path inclusion/exclusion filters, `SourceInfo`, the
thread-local current context, context managers, and native traceback adapters
remain active for later source-info slices. No native provider or external
NumPy dependency is introduced.

## Verification

`tests/source_info_util_test.rs` covers nested transform direction, multiple
empty and Unicode names, cross-kind equality/hash versus rendering,
immutability through fresh operations, forward/reverse and huge-bound slices,
zero-step diagnostics, and function/bang constructor parity.
