# Bounded read-only `property` adaptation for `linear_util.Store`

Status: research and implementation handoff. This document defines the
smallest Rust attribute form for the two pinned `@property` declarations on
`Store.val` and `EqualStore.val`. It does not implement a procedural macro,
change the canonical decorator map, or deactivate the Python descriptor nodes.

## Scope and source evidence

The source is JAX 0.12.1 at commit
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`,
`jax/jax/_src/linear_util.py:92-142`:

```python
class Store:
  __slots__ = ("_val",)

  @property
  def val(self):
    if not self:
      raise StoreException("Store empty")
    return self._val

class EqualStore:
  __slots__ = ('_store',)

  @property
  def val(self):
    return self._store.val
```

The source properties have no setter or deleter. `Store` writes only its
private `_val` slot in `__init__`, `store`, and `reset`; `EqualStore` writes
only its private `_store` slot in `__init__` and delegates `reset`. There is no
`.setter`, `.deleter`, `del self.val`, or assignment to `self.val` in the owned
`linear_util.py` source.

The local GitNexus query used the explicit upstream repository `jax` and the
project-local `.gitnexus` store. It confirms `Store` (92-117), `EqualStore`
(119-142), and the two `val` methods (109-112 and 126-127). Direct source
inspection is required for property call edges because descriptor access is
not represented as an ordinary method call in every graph path.

## Existing Rust representation

The typed Rust adaptation already exists in `src/_src/linear_util.rs`:

```rust
impl<T> Store<T> {
    pub fn val(&self) -> Result<Arc<T>, StoreException> { ... }
}

impl<T> EqualStore<T> {
    pub fn val(&self) -> Result<Arc<T>, StoreException> {
        self.store.val()
    }
}
```

`Store::state` and `EqualStore::store` are private. `Store::val` takes a shared
reference, reads once under the mutex, returns a cloned `Arc<T>` for an
occupied value, and returns the exact `StoreException("Store empty")` for the
empty marker. `EqualStore::val` delegates exactly once, preserving the same
error and `Arc` identity behavior. Existing tests cover empty/occupied reads,
valid `None`/false/zero values, marker identity, repeated pointer identity,
and EqualStore delegation in `tests/linear_util_test.rs`.

This is the required Rust syntax adaptation:

```rust
let value = store.val()?;
let equal_value = equal_store.val()?;
```

Rust cannot provide Python's implicit `.val` descriptor access. A method call
is intentional and must remain typed and fallible; the macro must not turn the
`Result` into a panic, unwrap, option, or opaque dynamic value.

## Minimal public attribute form

Add one attribute macro named `property` to the existing `jax-macros` proc
macro crate and re-export it from `src/_src/linear_util.rs`:

```rust
#[jax::_src::linear_util::property]
pub fn val(&self) -> Result<Arc<T>, StoreException> { ... }
```

The attribute has no arguments. No `property!` bang macro or runtime
`property()` function is required: this source decorator is represented by an
attribute on the Rust method, while the actual API remains `val()`.

The procedural entry point should parse an `syn::ImplItemFn`, reject anything
that is not an impl method, validate the bounded getter shape, and emit the
original method tokens unchanged. The existing `syn` and `quote` versions in
`jax-macros/Cargo.toml` are sufficient; no dependency or framework is needed.

Validation rules:

- Reject attribute arguments. The accepted spelling is exactly
  `#[...::property]`.
- Require a shared `&self` receiver. Reject by-value, `&mut self`, and typed
  receivers, because this bounded property is read-only.
- Require no explicit method arguments after the receiver.
- Require an explicit `Result<Ok, Err>`-shaped return type with exactly two
  type arguments. The macro validates syntax; Rust remains the authority for
  resolving aliases and type correctness.
- Reject unsupported method forms such as `async`, `unsafe`, `extern`, or
  variadic getters. Ordinary generic impl contexts are accepted.
- Preserve visibility, documentation and other attributes, all method
  generics, receiver lifetimes, return lifetimes, `where` clauses, body, and
  exact `Result`/error types. Do not add bounds or rewrite lifetimes.

The two production methods should be the only initial uses. Their exact
signatures remain `Result<Arc<T>, StoreException>`; the macro must not infer a
field, synthesize a return type, or replace `EqualStore`'s delegation body.

## Expansion and evaluation contract

The expansion is deliberately identity-shaped:

```text
#[property] impl_method  ->  impl_method
```

The macro's value is compile-time validation and an explicit source mapping,
not a generated property runtime. It must:

- emit the getter body exactly once;
- evaluate no attribute expressions (there are no arguments);
- call neither `Store::val` nor `EqualStore::val` itself;
- preserve the method's one lock/read and one `Result` propagation path;
- generate no setter, deleter, field, wrapper, conversion, or panic path; and
- leave Rust visibility/private-field enforcement unchanged.

This means the attribute alone is not Python descriptor implementation. It
does not provide class-level property objects, implicit `.val` syntax,
`property.getter`/`setter`/`deleter`, subclass descriptor precedence,
introspection, or dynamic object dispatch. Those behaviors remain an explicit
active boundary. A validation-only identity macro must therefore not be
described as full `@property` parity or used as evidence that the generic
property decorator is complete.

For this bounded source-specific mapping, the existing Rust getter is the
semantic implementation; the future attribute only proves and records that
the method satisfies the read-only getter contract. The canonical map may be
updated only after the actual macro and checks below exist, and its status
must say `bounded validation/syntax adaptation; Python descriptor semantics
remain active`, not `verified property`.

## Immutability and error boundaries

The macro must not make `state` or `store` public. Rust prevents assignment to
the method as a field because neither struct has a public `val` field, while
`store` and `reset` remain explicit mutating methods. Returning `Arc<T>` gives
callers shared identity; interior mutability of `T`, if chosen by a caller,
is a typed Rust concern and is not a generated setter.

`Store::val()` returns `Err(StoreException)` on an empty store and
`Ok(Arc<T>)` otherwise. `EqualStore::val()` delegates to the wrapped Store
without catching, converting, or suppressing that error. Callers must choose
`?`, `match`, or an equivalent explicit Rust propagation form. The attribute
must not alter display text, error identity, `Error::source`, handler context,
or `Arc::ptr_eq` behavior.

Generic and lifetime behavior is preservation-only. For example, a fixture
with `impl<'a, T> ... { #[property] fn val(&'a self) -> Result<&'a T, E> }`
may be used to prove token preservation, but the production Store getters use
`Arc<T>` and do not need a borrowed return. No `'static` bound, clone, or
owned conversion may be injected by the macro.

## Required implementation checks

The implementation slice should add a focused macro test target or equivalent
compile fixtures without adding a test framework dependency:

1. Annotate the actual `Store<T>::val` and `EqualStore<T>::val` methods and
   compile the crate. Existing runtime tests must still prove exact empty
   errors, typed `Arc<T>` results, delegation, and pointer identity.
2. Compile a private-field generic fixture with a lifetime-bearing `&self`
   getter returning `Result<..., ...>`; verify its method remains callable as
   `.val()` and its body executes once.
3. Compile-fail fixtures must reject attribute arguments, free functions,
   missing receivers, `&mut self`, extra arguments, non-`Result` returns, and
   unsupported async/unsafe/extern forms. Use the project's existing
   Cargo/rustc fixture style; do not add `trybuild` merely for this validator.
4. Prove that no setter/deleter is generated: a fixture attempting assignment
   to a `val` field must fail at compile time, while the expansion contains no
   setter/deleter methods (Rust has no deletion syntax) and the explicit
   `store`/`reset` methods remain available.
5. Check macro hygiene from a renamed external dependency path and preserve
   unrelated method attributes/docs. Since the expansion has no generated
   names or crate references, it should be hygienic by construction.

No function-like macro evaluation-count test is needed because no bang form
is in scope. The attribute's no-argument validation and identity expansion
must still be tested; a test that merely compiles an unannotated getter does
not verify the decorator mapping.

## Caller and remaining-scope impact

Owned-source callers requiring the Rust spelling are:

- `WrappedFun.populate_stores` (`linear_util.py:204-208`), where
  `other_store.val` becomes an explicit fallible `other_store.val()` call;
- `transformation_with_aux2` (`linear_util.py:270-278`), where the lazy
  `out_thunk = lambda: out_store.val` becomes a closure that calls
  `out_store.val()` when invoked, not while the closure is built; and
- `EqualStore.val` itself, which must keep the one-level delegation to
  `Store::val`.

The broader callers in `custom_batching`, `custom_derivatives`, `api_util`,
and interpreter modules remain active until their Rust translations exist.
The macro does not complete `WrappedFun`, transformation generators, or
dynamic `Store | EqualStore | None` dispatch. Python subclass overrides,
descriptor introspection, assignment/deletion diagnostics, and arbitrary
object-valued stores also remain outside this typed bounded contract.

## Decision summary

Implement one no-argument `#[jax::_src::linear_util::property]` validator in
`jax-macros`, re-export it from `linear_util`, and apply it to the two existing
typed getters. Emit the method unchanged so all storage, identity, and
`Result<Arc<T>, StoreException>` semantics stay in the shared Rust methods.
Treat the macro as a truthful bounded source-decorator marker with compile-time
shape validation, not as a general Python property runtime. Keep both map
entries and their enclosing caller crossings active until implementation and
the checks above are reviewed.
