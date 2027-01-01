[Index](README.md) | [Requirements](../requirements.md)

# Execution flows cross-checked against graphs

At the JAX 0.12.1 baseline recorded in the [requirements](../requirements.md), with graph evidence recorded in [evidence](evidence.md):

- JIT creation: `jit`/`pjit` -> `make_jit` -> `_parse_jit_arguments` and `_cpp_pjit`.
- One lowering branch: `_pjit_lower` -> `lower_sharding_computation` -> `_cached_lowering_to_hlo` -> `lower_jaxpr_to_module`.
- Differentiation: the `grad_f` wrapper -> `value_and_grad_f` -> `vjp`.
- Vectorization: the `vmap_f` wrapper -> `batching.batch`; depgraph records dependencies on `_batch_inner` and `_batch_outer`.

These branches illustrate responsibility boundaries, not a complete runtime trace. In particular, `_cpp_pjit` goes through `_jax.pjit`: some orchestration already resides in native code and must be accounted for when designing Rust execution paths.

## Rules for detailed design

- Each translated behavior has one shared Rust implementation used by the relevant APIs.
- Match Python JAX 0.12.1 behavior and logic exactly; do not add wrappers, fused paths, or host-only shortcuts not present in the pinned source (R-30).
- Eager public operations dispatch to the translated primitives and lower through StableHLO/PJRT or native FFI; `ndarray_host` remains limited to the approved reference/test substrate (R-29).
- Define buffer ownership, handle lifetimes, asynchronous execution, synchronization, and error propagation at the Rust/native boundary.
- The tracing design for Rust functions/closures must explain how primitives are recorded. Attribute macros must connect to that mechanism and share the core used by function APIs.
- Preserve shape, dtype, effect, and transformation composition rules across layers.
- Document and confirm limitations imposed by Rust's language model in the compatibility mapping.
- Rust builds, tests, CI, benchmarks and runtime consume checked-in data without Python. R-07 allows only explicit offline fixture regeneration via `tools/generate_jax_goldens.py`. A missing fixture or required PJRT plugin must fail the parity test.

## Batching and diagnostic boundaries (implemented)

`src/_src/interpreters/batching.rs` translates `jax/_src/interpreters/batching.py`, and
`src/_src/errors.rs` translates `jax/_src/errors.py`. Their provider contracts are:

- `BatchProvider` owns host-side array behavior. `broadcast`, `moveaxis`, `sum_axis`, and
  `expand_dims` must bind the equivalent `lax`-style primitive into the supplied parent
  trace whenever a parent is given, and may compute on host tensors only when it is `None`;
  this is what keeps `batch_jaxpr`/`batch_jaxpr2` staging faithful.
- The batching rule for `add_jaxvals_p` binds the primitive itself. Providers do not
  implement cotangent accumulation, and eager accumulation still requires a registered
  `register_raw_jaxval_adder` entry for the concrete value type.
- `BatchProvider::invalid_output_repr` supplies `repr(x)`/`type(x)` for the
  "not a valid JAX type" diagnostic, because no universal value representation exists yet.
- `BatchTrace::stage_value` takes a `BatchProvider`: staging into `DynamicJaxprTrace`
  needs an abstract value, which only the provider can produce.
- Error constructors live in `src/_src/errors.rs` and append the source error-page link.
  New JAX-specific failure classes are added to `SourceErrorClass` (`SpecMatchError` is
  one) so callers match on a class instead of sniffing message text.
