# Read-only property descriptors and getter metadata

Status: research-only, implementation-ready bounded contract. This document
supersedes the validation-only direction in `property-decorator.md` for the
generic getter metadata design, but does not implement or update that older
document, the canonical decorator map, native bindings, or a Python-like
descriptor runtime.

The baseline is JAX 0.12.1 at commit
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`. The source checkout was inspected
read-only. No Python was executed.

## Source facts that constrain the design

### `_original_func` is an observable unwrapping operation

`jax/jax/_src/util.py:728-735` implements:

```python
def _original_func(f: Callable) -> Callable:
  if isinstance(f, property):
    fget = cast(property, f).fget
    assert fget is not None
    return fget
  elif isinstance(f, functools.cached_property):
    return f.func
  return f
```

This is not equivalent to a marker attached to an arbitrary method. A future
Rust adaptation must retain the getter declaration's identity and distinguish
ordinary methods, read-only `property` getters, and `cached_property` getters.
For a `property` with no getter, the source failure is a bare
`AssertionError`; it must not silently become an absent descriptor or a
successful no-op.

`use_cpp_class` at `util.py:748-765` iterates the decorated class dictionary,
skips `__module__`, `__dict__`, and `__doc__`, unwraps each property or cached
property with `_original_func`, and copies the original class attribute to the
native class when the getter/function does not have `_use_cpp`. `use_cpp_method`
at `util.py:767-775` validates that its argument is a `bool` and, when enabled,
marks the original function returned by `_original_func`. The getter, rather
than a generated wrapper, is therefore the identity used by the native-copy
decision.

Relevant source callers include:

- `basearray.py:186` (`Array = use_cpp_class(xc.Array)(Array)`);
- `array.py:212` (`ArrayImpl`), including
  `__cuda_array_interface__` at `array.py:518-525`, where `@property` and
  `@use_cpp_method()` are stacked;
- `sharding_impls.py:104,205` (`SingleDeviceSharding` and
  `GSPMDSharding`), `sharding.py:99`, `named_sharding.py:71`, and
  `pretty_printer.py:70`; and
- `experimental/transfer.py:24,52,57,62,66,80`.

The source also uses `functools.cached_property` in classes that are later
subject to native replacement, for example `GSPMDSharding` and
`NamedSharding`. The descriptor metadata must therefore cover both getter
kinds through one shared getter core. It must not claim to implement caching
merely because it records `cached_property`.

### Source properties mapped to existing Rust methods

| Pinned source | Existing Rust adaptation | Required descriptor status |
| --- | --- | --- |
| `linear_util.py:108-112` `Store.val` | `src/_src/linear_util.rs:328-333` `Store::val` | Read-only getter metadata; method-call syntax is the Rust adaptation. Preserve empty error, `Arc` identity, and private storage. |
| `linear_util.py:125-127` `EqualStore.val` | `src/_src/linear_util.rs:419-421` `EqualStore::val` | Same metadata core; preserve one-level delegation and error/identity behavior. |
| `util.py:712-714` `PyArgs.args_kwargs` | `src/_src/util.rs:923-925` and protocol path `778-780` | Read-only metadata; returned tuple/dictionary handles remain aliases. |
| `core.py:841-843` `Trace.main` | `src/_src/core.rs:1017-1023` `TraceRef::main` | Read-only metadata only; typed tag/error behavior remains the existing implementation. |

These methods currently use explicit Rust calls such as `store.val()`,
`values.args_kwargs()`, and `trace.main()`. The descriptor contract does not
invent implicit Rust field access or rewrite those callers.

## Smallest meaningful Rust representation

Use one shared typed descriptor core retaining the actual callable, with no
global registry or erased getter callback. Declaration identity alone cannot
implement `_original_func`, which returns the callable itself.

```text
PropertyKind {
    ReadOnly,
    Cached,
}

PropertyGetterIdentity {
    declaration: &'static str,   // source-span family key
    name: &'static str,           // original method name
}

PropertyDescriptor<Owner, F> {
    name: &'static str,
    kind: PropertyKind,
    identity: PropertyGetterIdentity,
    getter: Option<F>,
    _owner: PhantomData<fn(&Owner)>,
}
```

The exact field visibility may remain internal. The descriptor is owner-typed
and retains its typed callable; `Copy` is conditional on its fields. It does
not store `Box<dyn Fn>` or another erased callable. The original getter method
item remains in the impl exactly once and remains the callable Rust API.
The getter name plus the stable
declaration key identify that original method for source-specific adapters;
they are not the identity of a generated wrapper.

The proc-macro call-site key should reuse the existing
`proc_macro_crate`/`syn`/`quote` setup and the source-span identity pattern in
`jax-macros/src/lib.rs` and `src/_src/custom_api_util.rs`. The key must be
stable across generic monomorphizations of one declaration and distinct for
same-named declarations at different source locations. Display name, owner
type name, and return type are metadata, not identity.

An associated descriptor is the smallest usable exposure:

```text
impl<T> Store<T> {
    // generated, hidden from ordinary API documentation
    // The callable type must preserve the actual getter signature/lifetimes.
    const __JAX_PROPERTY_VAL: PropertyDescriptor<Self, GetterSignature<T>> =
        PropertyDescriptor::read_only("val", "<source-span>:val", Self::val);
}
```

The generated associated constant is static metadata and never invokes
`Store::val`. Its value is a declaration key, not a promise that every
generic monomorphization shares one address or that Rust can reproduce
Python's `property` object `is` identity. Descriptor equality/hash, if exposed,
must use the declaration identity; changing display metadata cannot create a
new getter identity. No global inventory is needed to discover or keep these
descriptors alive.

The runtime helper should also provide a typed source boundary for an optional
getter:

```text
PropertyDescriptor::from_optional_getter(
    kind, name, identity, Option<F>
) -> PropertyDescriptor<Owner, F>

_original_func(&descriptor) -> Result<&F, SourceError>
```

Constructing a descriptor with `None` is valid. Only `_original_func` on that
descriptor returns `SourceErrorClass::AssertionError` with the source's blank
message, matching `_original_func(property(fget=None))`. Otherwise it returns
the actual original callable reference without invoking it. The attribute
macro supplies `Some`. Cached-getter metadata does not implement caching;
the cached-property runtime and native callback ABI remain active.

### Shared attribute expansion

The existing `jax-macros` proc-macro crate should own one shared parser and
expansion core, re-exported through the source-shaped Rust modules that need
the attribute (`util`, `linear_util`, and later `core` or other translated
modules). The exact re-export path may be chosen during implementation, but
there must be one implementation, not one macro per module.

The bounded forms are:

```rust
#[jax::_src::util::property]
fn val(&self) -> Result<Arc<T>, StoreException> { ... }

#[jax::_src::util::cached_property]
fn device_set(&self) -> Set<Device> { ... }
```

Both attributes preserve the original `ImplItemFn` and append one associated
`PropertyDescriptor<Self>` whose `PropertyKind` is respectively `ReadOnly` or
`Cached`. The shared getter core validates the receiver/argument shape and
constructs identity metadata; it does not evaluate the body, call the getter,
wrap it in a closure, or change its return type.

`cached_property` here means “source getter has cached-property metadata.” It
does not add a cache field, mutation, invalidation policy, or implicit value
lookup. Those semantics remain an active source-specific implementation
frontier. A normal `property` has no setter or deleter metadata or generated
method.

The attribute is a Rust syntax adaptation, not full Python descriptor
emulation. Rust callers continue to use `object.val()`/`object.main()` and
typed `Result` or borrowed return values. A future class/native adapter may
consume the associated descriptor and the original method path without
requiring dynamic attribute access.

## Validation and preservation rules

The macro validates only what the bounded read-only descriptor needs:

- target an impl getter method, not a free function;
- require a shared receiver `&self` or `&'a self`; reject by-value,
  `&mut self`, and typed receivers for this read-only metadata form;
- require no explicit arguments after the receiver; and
- reject attribute arguments if the accepted spelling is the bare
  `property`/`cached_property` attribute.

It must not require a literal `Result<Ok, Err>` return. Valid type aliases,
opaque result types, ordinary owned returns, and borrowed returns are all
accepted. The macro preserves method generics, impl generics, lifetimes,
`where` clauses, visibility, documentation, unrelated attributes, qualifiers,
and the exact return tokens. It adds no `'static`, `Send`, `Sync`, clone, or
owned-conversion bound. Unsupported callback/native forms can be rejected by
their own later adapter rather than by a needless property return-type gate.

The associated descriptor must be read-only metadata:

- no generated setter, deleter, public backing field, panic/unwrap, or getter
  call;
- private field access remains governed by the original impl and Rust's
  visibility rules;
- descriptor construction and descriptor inspection never execute the
  getter; and
- the method body and direct method-call identity remain unchanged.

For stacked getter markers, the shared identity core must model the source
`_original_func` order. `use_cpp_method` and `property`/`cached_property` must
refer to the same getter declaration key whether the marker is written inside
or outside the property decorator in the source-shaped Rust syntax. The
property descriptor is the thing inspected by a future `use_cpp_class`
adapter; it is not a second wrapper function. `use_cpp_class` must continue to
skip `__module__`, `__dict__`, and `__doc__` and must not be presented as a
generic Rust C++ bridge until the native owner/ABI is specified.

## Source-specific Rust adaptations

- `Store.val` and `EqualStore.val` remain fallible methods. The descriptor
  must not convert `StoreException`, catch it, or replace the one-level
  `EqualStore` delegation.
- `PyArgs.args_kwargs()` returns the original argument/dictionary handles;
  metadata must not clone the containers or invoke the getter while creating a
  descriptor.
- `TraceRef::main()` retains arbitrary tag values, exact provider errors, and
  AttributeError-only suppression. A property marker does not create a
  `TraceTag`-only return type or a dispatch ABI.
- The native `use_cpp_class`/`use_cpp_method` behavior remains an adapter
  boundary. Property descriptors provide the original getter identity needed
  for a later typed class collector, but they do not allocate a C++ object,
  replace a Rust owner, or fabricate native success.

## Honest identity and unresolved choices

Source-defined and ready now:

1. `property.fget` and `cached_property.func` are the original getter
   references used by `_original_func`.
2. A missing `fget` is a blank `AssertionError` boundary.
3. Getter construction/access does not run the getter; only an explicit Rust
   method call does.
4. The getter is read-only for `property`; there is no setter/deleter path.
5. Declaration identity must survive generic monomorphization and distinguish
   same-named declarations at different call sites.

Still genuinely undecidable and therefore not selected here:

- the final native `use_cpp_class` transport and how a heterogeneous C++ class
  receives typed descriptors;
- whether a future adapter needs a direct typed function pointer for each
  concrete getter or can invoke the owner's preserved method path; no erased
  callback ABI is authorized by this contract;
- exact Python metaclass/descriptor precedence, dynamic `getattr`, assignment
  and deletion diagnostics, and Python descriptor object pointer identity; and
- runtime `cached_property` storage/invalidation and class replacement across
  native backends.

These are active frontiers, not reasons to make the generic descriptor a
cosmetic identity macro or to invent a global closure registry.

## Verification plan for implementation

The implementation should add focused Rust compile/runtime fixtures without
executing Python or adding dependencies:

1. Annotate generic `Store::val`, `EqualStore::val`, `PyArgs::args_kwargs`,
   and `TraceRef::main` (or source-shaped fixtures) and assert that the
   associated descriptors report the right kind/name/identity while the
   getter bodies are not run by construction or metadata access.
2. Compile a generic impl with a valid type alias return, a borrowed getter,
   explicit receiver lifetime, `where` clause, private field access, docs, and
   unrelated attributes. Assert that the original method remains callable and
   its return/borrow identity is unchanged.
3. Construct a typed cached-getter metadata fixture and unwrap its actual
   callable; do not add a caching macro or claim caching until storage and
   invalidation are separately implemented.
4. Construct `from_optional_getter(None)` successfully, then call
   `_original_func` and assert `AssertionError` with an empty message.
   Compile-fail fixtures should cover
   attribute arguments, free functions, missing/by-value/`&mut` receivers,
   typed receivers, and extra arguments. There must be no compile-fail rule
   for a valid alias or borrowed return.
5. Verify declaration identity: generic monomorphizations of one declaration
   compare equal, same-named declarations at different source spans do not,
   and descriptor access performs no getter call. Do not compare addresses of
   associated-const values as Python object identity.
6. Add stacked-order fixtures for `property`/`cached_property` with the
   source-shaped `use_cpp_method` marker. Both orders must resolve the same
   original getter identity; no wrapper getter may be registered.
7. Retain the existing Store, PyArgs, and Trace behavior tests: exact store
   errors and `Arc` identity, aliased `args_kwargs`, and arbitrary Trace tags
   with AttributeError-only suppression. Native C++ and full descriptor
   introspection remain untested/active until their own contracts exist.

After a real implementation, run the affected focused tests, strict Clippy,
formatting, and compile-fail fixtures. Only then may the canonical map's
`Store.property`/`EqualStore.property` rows move from “unimplemented” to a
bounded “typed descriptor metadata; Python descriptor/native semantics active”
status. This research contract itself makes no map or source-status change.
