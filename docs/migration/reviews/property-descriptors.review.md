# Typed property-descriptor implementation review

Review target: frozen candidate
`c4aad143848209eb63e621cdeb3a3c18d1b36d75`, in the isolated
`property-descriptors` worktree. The source authority is JAX 0.12.1 at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`. This review changed only this
document. No primary source, candidate source, graph, or index state was
changed.

## Findings

### P1 — method-level `where` clauses are not preserved by the generated descriptor

At `jax-macros/src/lib.rs:134-179`, the attribute rejects method type and
const parameters, collects method lifetimes, and builds a function-pointer
type from only the receiver and return tokens. It never carries the method's
`where` clause into the generated callable/constructor at
`:193-204`. A valid getter such as a borrowed method with a method-level
`where` bound (for example `fn value<'a>(&'a self) -> &'a T where T: 'a`) is
therefore either rejected by the generated pointer coercion or fails while
the generated constructor refers to `Self::value`; a bound such as
`where T: 'static` is likewise absent from the generated constructor's
generic context.

This contradicts the author contract's claim that method signatures and
`where` clauses are preserved. Either redesign the typed callable so its
method-level bounds are represented, or emit a deliberate compile-time
diagnostic for all unsupported method-level `where` clauses and narrow the
contract. Do not silently claim support. Add a compile-valid fixture for a
supported lifetime/where form and a compile-fail fixture for the rejected
forms.

### P1 — no `cached_property` attribute implementation

The candidate implements `PropertyKind::Cached`, `PropertyDescriptor::cached`,
and `PropertyCallable::CachedProperty` (`src/_src/util.rs:42-198`), but the
only proc macro is `jax_macros::property` (`jax-macros/src/lib.rs:77-207`).
There is no `#[cached_property]` expansion that emits a descriptor retaining
the original callable. The cached test constructs the enum and descriptor
manually (`tests/property_descriptor_test.rs:139-153`), so it does not prove
that a source-shaped cached getter can be declared or collected.

This is an explicit active source frontier rather than a hidden runtime
failure: the author contract says caching and the native class collector
remain unimplemented. The candidate therefore cannot close the generic
property subtree or the source `cached_property` callers. Add the shared
cached attribute and stacked-order coverage before claiming that frontier, or
keep it active and update the canonical map to state that only typed
read-only property metadata is implemented.

### P2 — parser rejection and stacked-marker compile evidence is missing

`tests/property_descriptor_test.rs` has eight runtime tests covering a valid
borrowed getter, generic identity, source-span distinction, delayed missing
getter failure, Store/EqualStore annotations, manually constructed cached
metadata, and the `_original_func!` forward. There are no compile-fail or
compile-valid fixtures for free functions, by-value/`&mut`/typed receivers,
extra arguments, attribute arguments, unsafe/ABI/async methods, method-level
`where` clauses, aliases, private fields, or unrelated attributes. There is
also no `use_cpp_method` stacking fixture; that source behavior remains
unimplemented and the actual PyArgs/Trace methods are correctly untouched.

The runtime checks are useful, but this missing evidence prevents endorsing
the macro parser's full claimed signature boundary. Add small Cargo compile
fixtures (without a Python bridge or new runtime) and verify both marker
orders before changing source status.

### P2 — canonical decorator map is stale after the implementation

The candidate adds `#[property]` to both `Store::val` and `EqualStore::val`
(`src/_src/linear_util.rs:330-335, 422-424`) and exposes the proc macro at
the source-shaped modules, while
`docs/migration/decorator-macro-map.md:117-118` still says the property
attribute macro is unimplemented. This can cause a later graph gate to treat
implemented metadata as missing or to claim more than was implemented. After
the bounded scope is accepted, update those rows to say “typed read-only
descriptor metadata implemented; Python descriptor/native semantics active”
and add an explicit cached-property row/frontier. Until then, Store and
EqualStore remain active for the native/property behavior outside this slice.

## Verified behavior

The shared `PropertyDescriptor<Owner, Getter>` retains `Option<Getter>` rather
than only a marker. Construction and inspection do not call the getter;
`_original_func` returns the actual callable for direct, property, and cached
enum variants and produces a blank `AssertionError` only for a missing getter.
Descriptor `Eq`/`Hash` use `PropertyGetterIdentity` (declaration source span
and name), not kind, display metadata, or a generated function address.
Generic monomorphizations of one declaration compare equal by identity, while
same-named methods at distinct spans do not. Both Store and EqualStore are
actually annotated, and their existing fallible method bodies remain intact.

The attribute preserves the original `ImplItemFn` once and emits one hidden
descriptor constructor. It rejects attribute arguments, non-shared receivers,
extra arguments, async/unsafe/ABI methods, method type/const generics, and
direct `impl Trait` returns. Those ordinary Rust boundaries are separate from
the unresolved cached/native/Python descriptor semantics.

## Source, index, and checks

The pinned upstream source was inspected read-only at
`jax/jax/_src/util.py:728-775`: `_original_func` unwraps `property.fget` and
`cached_property.func`, asserts on a missing property getter, and otherwise
returns the original callable; `use_cpp_class`/`use_cpp_method` remain a
native-copy boundary. The project-local primary Rust index is not a candidate
index and was not used to claim candidate freshness; no index refresh was
performed.

Focused checks in the candidate worktree passed:

- `cargo test --test property_descriptor_test --test linear_util_test --test util_pyargs_test --test core_trace_test`: 8 + 20 + 14 + 7 passed;
- strict focused Clippy (`-D warnings`): passed;
- `cargo fmt --all -- --check`: passed; and
- `git diff --check`: passed.

The worktree was clean at the reviewed commit. This is acceptance evidence
for the bounded typed metadata slice only; it does not prove Python dynamic
attribute lookup, cached-value storage/invalidation, native class replacement,
or whole-property subtree completion.
