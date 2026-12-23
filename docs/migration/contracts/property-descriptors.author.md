# Typed property descriptor implementation

Status: bounded implementation slice for JAX 0.12.1 (`f89b64d`). This slice
adds typed read-only getter metadata and `_original_func` unwrapping. Python
descriptor lookup, native class replacement, and cached-value storage remain
active.

## Source mapping

- `jax/_src/util.py:728-735` (`_original_func`) maps to
  `src/_src/util.rs::_original_func` and the forwarding
  `jax::macros::_src::util::_original_func!` macro.
- `jax/_src/linear_util.py:108-112` and `125-127` (`Store.val` and
  `EqualStore.val`) use the shared `#[property]` expansion while retaining
  their existing bodies and fallible return values.
- `jax-macros/src/lib.rs::property` is the one attribute implementation;
  `src/_src/util.rs` and `src/_src/linear_util.rs` re-export it at
  source-shaped paths.

## Representation and identity

`PropertyDescriptor<Owner, Getter>` stores an `Option<Getter>` containing the
concrete getter function pointer (or a deliberate missing read-only getter),
`PropertyKind`, and `PropertyGetterIdentity`. Cached descriptors require a
real getter; only the read-only constructor admits `None`. The getter is never
called while constructing or inspecting a descriptor. The declaration key is
derived from the method source span, so generic impl monomorphizations share a
semantic key while same-named declarations at different spans remain distinct.
No erased callback, closure allocation, global registry, or physical-address
identity is claimed.

The proc macro emits the original method unchanged and an associated hidden
constructor named `__jax_property_<method>`. Its return type spells the
function pointer from the original receiver, lifetime parameters, and return
tokens. This preserves aliases, generic impl parameters, explicit receiver
lifetimes, and borrowed returns. `_original_func` returns a reference to that
actual typed callable. `PropertyCallable::Property { fget: None }` is valid
construction and raises a blank `AssertionError` only when unwrapped; it does
not fail during descriptor creation.

Rust compiler configuration processing removes `cfg`-disabled methods before
the procedural attribute receives an item, including when the conditional
attribute is written before or after `#[property]`. The compile fixture covers
both orders, including nested `cfg_attr` conditions. The macro therefore does
not copy conditional attributes or unrelated method metadata onto its
generated constructor.

## Cached classification

`PropertyKind::Cached` and `PropertyCallable::CachedProperty` preserve the
source `cached_property.func` unwrapping classification. The implementation
does not add a `cached_property` attribute, cache field, invalidation policy,
or implicit lookup. A manually constructed typed cached descriptor therefore
records metadata only; runtime caching and native class collection remain
active source frontiers.

## Deliberate Rust boundary

The bounded attribute accepts a shared `&self`/`&'a self` receiver with no
additional arguments and no attribute arguments. Method type/const generics,
unsafe/safe-qualified, ABI-qualified, async, and `impl Trait` return methods
are rejected because a single concrete function-pointer type cannot be
spelled for those forms without selecting a wider callback ABI. Generic impl
parameters, lifetime parameters, type aliases, ordinary returns, and borrowed
returns are accepted and covered by the focused fixture. Method-level lifetime
parameters and `where` clauses are copied to the generated descriptor
constructor and covered by the compile fixture. This restriction is
compile-time metadata shape validation, not a `Result`-return restriction.

The descriptor is a Rust syntax adaptation: callers continue to invoke
`store.val()` and other methods explicitly. It does not claim Python dynamic
attribute precedence, setter/deleter behavior, `use_cpp_class` transport,
native callback dispatch, or cached-value semantics.

## Verification

`tests/property_descriptor_test.rs` covers nine cases: no getter execution
before explicit invocation, borrowed getter identity and return, generic
monomorphization identity, same-name source-span distinction, delayed blank
assertion, Store/EqualStore annotations, cached classification, and the bang
forward. Store semantics are checked through the unchanged empty-store error.
`tests/property_descriptor_compile_fixtures.rs` asks Cargo for the current
`jax` compiler artifact using its JSON artifact stream, then invokes the
installed `rustc` without a test framework dependency. It compiles valid,
conditional-attribute, and custom-target fixtures and checks each rejected
parser-boundary form for its own macro diagnostic. No stale artifact search or
external fixture framework is required.
