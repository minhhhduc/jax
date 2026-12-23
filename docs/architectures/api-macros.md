[Index](README.md) | [Requirements](../requirements.md)

# Keeping Rust APIs close to Python

- Preserve API names, module structure, parameter meanings, operators, and transformation composition order as closely as possible to upstream.
- Use Rust syntax where required for types, closures, and error handling. Use macros to offer usage close to Python; no additional custom DSL has been selected.
- Explain Rust equivalents and compatibility for keyword/default arguments, dynamic structures, callbacks, and control flow. Similar syntax alone does not guarantee equivalent tracing and autodiff.
- Translate examples and tests to the selected Rust APIs so they verify actual usage.

## Public API facade (`src/_src/api.rs`, `src/lib.rs`)

Top-level transformations and helpers are re-exported from the crate root (`jax::*`):

- **Transformations**: `jit`, `grad`, `value_and_grad`, `vmap`, `jvp`, `vjp`, `make_jaxpr`, `eval_shape`, `remat`, `checkpoint`, `custom_jvp`, `custom_vjp`, plus `*_with_options` variants and option builders (`JitOptions`, `GradOptions`, `VmapOptions`, `RematOptions`).
- **Uniform callable trait (`JaxCallable`)**: implemented for every `Fn(&[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError>` and every transformation wrapper (`JitFn`, `GradFn`, `ValueAndGradFn`, `VmapFn`, `RematFn`, `VjpPullback`, `CustomJvp`, `CustomVjp`), with `call_values`, `call1`, and `call2` helpers. This lets transformations nest directly (`jit(grad(f))`, `vmap(grad(f))`, `grad(grad(f))`, `jit(vmap(grad(f)))`).
- **Runtime, cache, and array ergonomics**: `clear_caches`, `disable_jit`, `default_cpu_backend` (lazily loads and caches the thread-local CPU `PjrtBackend` from `PJRT_CPU_PLUGIN_PATH` / `JAX_PJRT_PLUGIN_PATH`), `device_put_default`, `device_put`, `device_get`, `block_until_ready`, `Array::{to_host, as_f32_vec, block_until_ready}`, and `jnp::array` / `jnp::asarray` (via `IntoArray` for Rust scalars, slices, arrays, `Vec`s, `HostArray`, and `Array`).

## Arithmetic operators (`src/_src/core_ops.rs`)

Because `CoreIrValue` is a type alias (`Arc<dyn Any + Send + Sync>`), Rust's orphan rules disallow implementing `std::ops` traits directly on it. To preserve Python-close expressions under R-08 without duplicating tracing or numerical logic:

- `jax::JaxValue` wraps `CoreIrValue` at zero cost (with `Deref<Target = CoreIrValue>`, `jax::jax_val(&v)`, and `JaxValue::from_slice(args)`).
- `jax::JaxExpr<T>` wraps `Result<T, CoreIrError>` as a local type returned by `+`, `-`, `*`, `/`, and unary `-`, allowing nested expressions with scalar operands and error propagation (`((&a + &b) * &a).into_core()?`, `(2.0_f32 * (&a + 1.0_f32)).into_core()?`, `(-(a + b)).into_core()?`) without panicking.
- `HostArray` and `DynamicJaxprTracer` implement `std::ops::{Add, Sub, Mul, Div, Neg}` directly, returning `JaxExpr<HostArray>` / `JaxExpr<DynamicJaxprTracer>`.
- Every operator delegates to `jax::numpy::{add, subtract, multiply, divide, negative}`.

## Functions and macros share the core

| Upstream usage | Implemented Rust form | Role |
| --- | --- | --- |
| `jax.jit(f)` | `jax::jit(f)` / `jax::jit_with_options(f, opts)` | Direct function API accepting any `F: JaxCallable` (and similarly for `grad`, `value_and_grad`, `vmap`, `remat`, `checkpoint`, `custom_jvp`, `custom_vjp`). |
| Calling a function API as a macro | `jax::macros::jit!(f)` / `jax::macros::jit!(f, opts)` | Function-like bang macro expanding directly to the shared `$crate::*` function. Implemented for `jit!`, `grad!`, `value_and_grad!`, `vmap!`, `remat!`, `checkpoint!`, `custom_jvp!`, and `custom_vjp!` (plus module-level facades under `jax::macros::_src::*`). |
| `@jax.jit` decorator | `#[jax::jit]` / `#[jax::jit(module_name = "...", ...)]` | Procedural attribute macro from `jax-macros`, re-exported at the crate root for `jit`, `grad`, `value_and_grad`, `vmap`, `remat`, `checkpoint`, `custom_jvp`, and `custom_vjp`. |
| `@jax.tree_util.register_pytree_*` decorators | `#[register_rusttree_node_class]`, `#[register_rusttree_with_keys_class]`, `#[register_dataclass]` | Procedural attribute macros in `jax-macros` with matching bang facades under `jax::macros::_src::tree_util::{register_rusttree_node_class!, register_rusttree_with_keys_class!, register_dataclass!, equality_errors_rusttreedef!}` (renamed from `PyTree` under R-24). |

- Macros parse syntax and generate Rust code connected to the shared core in `src/_src/api.rs`. Do not duplicate AD, batching, JIT, or FFI implementations inside individual macros.
- Attribute macros use procedural macros in the separate `jax-macros` crate. Function-like macros are re-exported through the Rust-only `jax::macros` facade (using hidden crate-root `#[macro_export]` names). The translated function and attribute keep the source-facing path; a bang macro does not claim the same identifier at that path.
- Rust's macro namespace has distinct bang and attribute lookup sub-namespaces, but same-name `use`/re-export bindings are rejected across those sub-namespaces. Therefore `jax::jit(f)` and `#[jax::jit]` remain the canonical source-facing forms, while the equivalent bang form is `jax::macros::jit!(f)`. This was verified with real Cargo fixtures and diagnostics in [macro-namespace-feasibility](../migration/contracts/macro-namespace-feasibility.md), including a renamed external dependency hygiene fixture.
- Equivalent inputs, options, and defaults produce equivalent behavior across invocation forms. Expression arguments to function-like macros are evaluated once in left-to-right order, matching their function equivalents.
- Stacked attribute macros preserve Python decorator transformation order: the outer attribute collects stacked JAX transform attributes in top-to-bottom order and folds them innermost-to-outermost, so `#[jax::jit]` above `#[jax::grad]` expands to `::jax::jit(::jax::grad(__jax_inner))`. Non-generic `#[jax::jit]` wrappers cache the compiled `JaxCallable` in a thread-local `OnceCell` (honoring `jax::clear_caches()`).
- Macro expansion occurs during Rust compilation. Tracing, caching, and backend compilation still follow JAX runtime semantics; an attribute macro does not move JIT execution to Rust compile time.
- Both shared runtime behavior and macro syntax/diagnostics are tested (`tests/api_facade_test.rs`, `tests/core_ops_test.rs`, `tests/macros_surface_test.rs`, and `jax-macros` unit tests), keeping compile-time syntax errors distinct from runtime data-validation errors.

## Language differences from upstream Python (R-08)

- **Fallible results**: transformations, array constructors, and operators return `Result<_, CoreIrError>` rather than raising Python exceptions.
- **Keyword/default arguments**: function forms use explicit option structs (`JitOptions`, `GradOptions`, `VmapOptions`, `RematOptions`) via `*_with_options`; attribute macros accept `key = value` syntax (for example `#[jax::grad(argnums = (0, 1), has_aux = true)]`, `#[jax::vmap(in_axes = 0, out_axes = 0)]`, `#[jax::custom_vjp(fwd = f_fwd, bwd = f_bwd)]`).
- **Dynamic value slices**: `JaxCallable` operates on `&[CoreIrValue] -> Result<Vec<CoreIrValue>, CoreIrError>` rather than arbitrary Python `*args`; `JaxValue`/`JaxExpr` bridge ergonomic infix arithmetic over `CoreIrValue`.
- **Macro namespace split**: bang forms live under `jax::macros::*!` to avoid Rust's attribute/bang re-export collision with `#[jax::*]`.
- **`RustTree` naming (R-24)**: Rust-owned tree APIs and macros use `RustTree` naming (`RustTreeDef`, `RustTreeRegistry`, `RustTreeValue`, `RustTreeKeyPaths`, `rusttree_none`, `register_rusttree_node`, `register_rusttree_node_class`, `register_rusttree_with_keys`, `register_rusttree_with_keys_class`, `equality_errors_rusttreedef`) in place of upstream `PyTree` identifiers, while preserving upstream `/jax/` attribution, unchanged native C/C++ boundaries, and external wire literals (`"pytreedef.json"`, `"__jax_pytreedef_repr"`, FlatBuffers `"PyTreeDef"`).
