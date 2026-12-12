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
- Define buffer ownership, handle lifetimes, asynchronous execution, synchronization, and error propagation at the Rust/native boundary.
- The tracing design for Rust functions/closures must explain how primitives are recorded. Attribute macros must connect to that mechanism and share the core used by function APIs.
- Preserve shape, dtype, effect, and transformation composition rules across layers.
- Document and confirm limitations imposed by Rust's language model in the compatibility mapping.
- The Rust build, tests, CI, and benchmarks must not require Python. Expected test data must not depend on executing a Python oracle.
