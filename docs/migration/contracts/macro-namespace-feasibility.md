# Macro namespace feasibility contract

Status: **verified on the installed Rust toolchain; API decision remains with
the coordinator/user.** This contract is a feasibility result only. It does
not claim that `jit` (or any other JAX transformation) is implemented, and it
does not update the canonical decorator map.

## Decision answer first

The exact three forms below cannot all be exported from one `jax` path with
the same identifier:

```rust
jax::jit(f);       // value namespace: feasible
jax::jit!(f);      // bang-macro sub-namespace: feasible
#[jax::jit]        // attribute sub-namespace: feasible
```

The function can coexist with either macro form. The bang macro and attribute
macro cannot both be bound as `jax::jit` in the same module/facade. This is a
Rust binding limitation, not a proc-macro implementation limitation:

1. A single proc-macro crate cannot define both exports with one `jit` Rust
   function: `#[proc_macro]` requires `fn(TokenStream)`, while
   `#[proc_macro_attribute]` requires `fn(TokenStream, TokenStream)`. Defining
   both functions named `jit` fails with `E0428` (and the attribute annotation
   additionally reports `E0593`). See
   `.degraph/experiments/macro-namespace/same-proc-crate/macro_api/src/lib.rs:5-12`.
2. Splitting them into two proc-macro crates and re-exporting both as `jit`
   still fails in the facade with `E0252: the name jit is defined multiple
   times in the macro namespace`. See
   `.degraph/experiments/macro-namespace/two-proc-reexport/jax/src/lib.rs:1-4`.
3. Replacing the bang proc macro with `macro_rules!` does not change this:
   re-exporting the attribute as `jit` conflicts with the exported
   `macro_rules! jit` (`E0255`). See
   `.degraph/experiments/macro-namespace/macro-rules-plus-attr/jax/src/lib.rs:1-9`.

Rust does have distinct bang and attribute macro sub-namespaces for lookup,
but `use`/re-export bindings cannot create duplicate names across those
sub-namespaces. The official Reference states both facts in
[Namespaces: sub-namespaces](https://doc.rust-lang.org/reference/names/namespaces.html#sub-namespaces):
resolution ignores the other style, while duplicate `use` bindings are still
rejected regardless of sub-namespace.

## Verified alternatives

The user/coordinator must choose one public spelling policy before the API map
is changed. Both alternatives retain a shared runtime core; the fixtures only
identity-forward tokens and make no JIT claim.

### Alternative A: preserve the attribute spelling; qualify the bang macro

```rust
jax::jit(f);
#[jax::jit] fn f() {}
jax::macros::jit!(f);
```

The `nested-modules` fixture compiles this arrangement. Its facade exports the
attribute at `jax::jit`, places the bang macro at `jax::macros::jit`, and keeps
the function at `jax::jit` (value namespace):

- `nested-modules/jax/src/lib.rs:1-15`
- `nested-modules/consumer/src/main.rs:1-11`
- command: `cargo check --workspace` from
  `.degraph/experiments/macro-namespace/nested-modules`
- exit: `0`

The same fixture also verifies `#[jax::decorators::jit]` as a nested attribute
path.

### Alternative B: keep both macro names at the facade root, with explicit aliases

```rust
jax::jit(f);
#[jax::jit_attr] fn f() {}
jax::jit_bang!(f);
```

The `aliases` fixture compiles this arrangement:

- `aliases/jax/src/lib.rs:1-6`
- `aliases/consumer/src/main.rs:1-6`
- command: `cargo check --workspace` from
  `.degraph/experiments/macro-namespace/aliases`
- exit: `0`

Alternative B makes the macro kind explicit and avoids relying on a nested
module path. Either alternative is close to Python but neither preserves all
three requested spellings simultaneously. The decision is product/API policy;
this worker does not choose it or alter the canonical map.

## Namespace and crate-layout facts proven by fixtures

- The function and one macro can share the same `jit` identifier at the facade
  root. `single-bang` proves `pub use jax_bang_api::jit` plus `pub fn jit`, and
  `single-attr` proves `pub use jax_attr_api::jit` plus `pub fn jit`; both
  `cargo check --workspace` commands exit `0`.
- A proc-macro crate must be a separate crate from the runtime/function facade
  for this design. The official Reference says proc-macro crates are declared
  with `proc-macro = true`, and proc macros are used from another crate; see
  [Procedural macros](https://doc.rust-lang.org/reference/procedural-macros.html#procedural-macros).
- A bang proc macro is only a bang invocation and an attribute proc macro is
  only an attribute. `wrong-invocation` deliberately fails with
  `expected attribute, found macro` and `expected macro, found attribute macro`.
  Command: `cargo check --workspace` from
  `.degraph/experiments/macro-namespace/wrong-invocation`; exit `1`.
- The function-like and attribute proc-macro exports use distinct required
  signatures and are publicly named from the annotated function. See the
  Reference sections for [`proc_macro`](https://doc.rust-lang.org/reference/procedural-macros.html#the-proc_macro-attribute)
  and [`proc_macro_attribute`](https://doc.rust-lang.org/reference/procedural-macros.html#the-proc_macro_attribute-attribute).
- `use` re-exports preserve the macro path, including nested module paths. The
  Reference documents that `use` imports nameable macros and create bindings
  in all applicable namespaces; see
  [Use declarations](https://doc.rust-lang.org/reference/items/use-declarations.html#use-paths).

## Stacked attribute expansion order

`stack-order` uses two identity attribute macros that print the input token
stream from the proc-macro process. For:

```rust
#[stack_attrs::first]
#[stack_attrs::second]
fn stacked() {}
```

`cargo clean; cargo check -vv` (from
`.degraph/experiments/macro-namespace/stack-order`) exits `0` and emits, in
order:

```text
STACK first sees: #[stack_attrs::second] fn stacked() {}
STACK second sees: fn stacked() {}
```

Thus the visually outer attribute is invoked first and sees the remaining
inner attribute; the inner one is invoked after the outer macro returns. Any
JAX transformation implementation must test the generated wrapper semantics
explicitly against the required Python decorator composition order. This
fixture verifies compiler expansion order only; it does not implement or claim
JIT/AD behavior.

## Reproduction matrix

All commands use the same installed toolchain: `rustc 1.100.1
(20ddd0171 2026-11-25)` and `cargo 1.100.1 (3acc79c0c 2026-11-05)` on
2026-12-10. Cargo generated `target/` outputs remain under the ignored
`.degraph/experiments/macro-namespace/` tree.

| Fixture | Command | Exit | Observed result |
| --- | --- | ---: | --- |
| `same-proc-crate` | `cargo check --workspace` | 1 | `E0428` duplicate `jit`; `E0593` wrong attribute signature |
| `two-proc-reexport` | `cargo check --workspace` | 1 | `E0252` duplicate `jit` re-export |
| `macro-rules-plus-attr` | `cargo check --workspace` | 1 | `E0255` exported `macro_rules! jit` conflicts with attr re-export |
| `single-bang` | `cargo check --workspace` | 0 | root `jax::jit!` + root `jax::jit` function |
| `single-attr` | `cargo check --workspace` | 0 | root `#[jax::jit]` + root `jax::jit` function |
| `nested-modules` | `cargo check --workspace` | 0 | root attr + nested bang + root function |
| `aliases` | `cargo check --workspace` | 0 | `jit_attr`, `jit_bang`, root function |
| `wrong-invocation` | `cargo check --workspace` | 1 | bang/attribute forms do not cross-resolve |
| `stack-order` | `cargo clean; cargo check -vv` | 0 | outer attribute invocation precedes inner invocation |

The namespace-only fixtures above did not alter product source or Cargo
manifests; the subsequent bounded implementation slice is listed below. The
canonical decorator map was changed only for the verified internal helper.

## Implemented internal registration helper

The first real decorator-backed source slice now uses the ruling above for
`jax/jax/_src/custom_api_util.py`:

- `src/_src/custom_api_util.rs` provides explicit `ClassToken` values for
  native/source class registration, a typed `ClassIdentity` key separate from
  display metadata, the `WrappedFunction`/GAT `AttributeLookup` forwarding
  protocol, and transparent provider errors. Native tokens use `TypeId`;
  source tokens use the declaration family key. Registry insertion is
  identity-keyed and first-wins, so display-only metadata changes do not add a
  class while distinct native types with the same display name do.
- `jax-macros` provides the actual attribute macro. It returns the annotated
  type unchanged and emits one static inventory registration keyed by the
  declaration source span. Repeated applications deduplicate, while
  same-named declarations at distinct source locations remain distinct.
- `src/macros/_src/custom_api_util.rs` provides the bang form at
  `jax::macros::_src::custom_api_util::register_custom_decorator_type!` and
  forwards to the same function core.
- `tests/custom_api_util_test.rs` verifies returned token/value identity,
  generic-family deduplication, `def*` forwarding identity for both stored and
  computed bound values, empty-message non-forwarding errors, and the
  attribute/function/bang forms.
- `.degraph/experiments/custom-api-util-renamed` runs a separate Cargo package
  with the `rust-jax` dependency renamed to `renamed_jax`; both macro forms
  resolve through the renamed crate path.
- `.degraph/experiments/custom-api-util-same-crates` links two helper crates
  that each declare `SameName`; the registry retains two distinct identities.
- `.degraph/experiments/custom-api-util-duplicate` now passes with the type
  attribute applied twice and one descriptor in the registry, matching
  Python's idempotent `set.add` behavior.

This slice does not implement `custom_jvp`, `custom_vjp`, custom tracing,
autodiff, JIT, or a native backend. Their canonical map entries remain
`unmapped`.
