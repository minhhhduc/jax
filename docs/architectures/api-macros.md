[Index](README.md) | [Requirements](../requirements.md)

# Keeping Rust APIs close to Python

- Preserve API names, module structure, parameter meanings, operators, and transformation composition order as closely as possible to upstream.
- Use Rust syntax where required for types, closures, and error handling. Use macros to offer usage close to Python; no additional custom DSL has been selected.
- Explain Rust equivalents and compatibility for keyword/default arguments, dynamic structures, callbacks, and control flow. Similar syntax alone does not guarantee equivalent tracing and autodiff.
- Translate examples and tests to the selected Rust APIs so they verify actual usage.

## Functions and macros share the core

| Upstream usage | Required Rust form | Role |
| --- | --- | --- |
| A call such as `jax.jit(f)` | Function, such as `jax::jit(f)` | Direct API accepting a function/closure according to the Rust signature to be designed. |
| Calling a function API | Function-like macro, such as `jax::macros::jit!(f)` | Generates calls to the same function/core, supporting syntax close to upstream where needed. The `macros` facade is a Rust namespace required by macro-resolution rules. |
| A decorator such as `@jax.jit` | Attribute macro, such as `#[jax::jit]` on a function declaration | Generates the corresponding wrapper/transformation connection; the function API remains available. |

These examples express the agreed syntax direction, not implemented APIs or verified Rust signatures.

- Macros parse syntax and generate Rust code connected to the shared core. Do not duplicate AD, batching, JIT, or FFI implementations inside individual macros.
- Attribute macros use procedural macros in the separate `jax-macros` crate. Function-like macros are re-exported through the Rust-only `jax::macros` facade. The translated function and attribute keep the source-facing path; a bang macro does not claim the same identifier at that path.
- Rust's macro namespace has distinct bang and attribute lookup sub-namespaces, but same-name `use`/re-export bindings are rejected across those sub-namespaces. Therefore `jax::jit(f)` and `#[jax::jit]` remain the canonical source-facing forms, while the equivalent bang form is `jax::macros::jit!(f)`. This was verified with real Cargo fixtures and diagnostics in [macro-namespace-feasibility](../migration/contracts/macro-namespace-feasibility.md), including a renamed external dependency hygiene fixture.
- Equivalent inputs, options, and defaults must produce equivalent behavior across invocation forms. Expression arguments to function-like macros must be evaluated the same number of times and in the same order as their function equivalents.
- Stacked attribute macros must preserve Python decorator transformation order. Verify combinations corresponding to `jit(grad(f))` across function, macro, and decorator forms.
- Macro expansion occurs during Rust compilation. Tracing, caching, and backend compilation still follow the designed JAX semantics. An attribute macro does not automatically move all JIT execution to Rust compile time.
- Test both shared behavior and macro syntax. Compile-time syntax errors may be presented differently from runtime data-validation errors.
