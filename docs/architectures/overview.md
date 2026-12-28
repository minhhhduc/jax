[Index](README.md) | [Requirements](../requirements.md)

# Translation boundaries

```text
Rust API: function / function-like macro / attribute macro
  -> JAX logic translated from Python into Rust
     (arrays/types, tracing, Jaxpr, AD, batching, sharding, lowering)
  -> Rust bindings / FFI without Python dependencies
  -> existing native implementations
     (jaxlib components, MLIR/XLA, PJRT runtime, kernels/plugins)
```

Rust is responsible for behavior currently implemented in Python. Native code remains responsible for behavior currently implemented in native code. This diagram does not assume that all native components expose a unified ABI or can already be called directly from Rust.

The Rust scope also includes tests, build/CI tools, benchmarks, examples, experimental APIs, and embedded/generated Python. These components need not pass through the entire library flow above, but they must all work without Python. Preserve configuration files and non-Python implementations, replacing calls to Python tools with corresponding Rust tools.

## Proposed responsibility groups

These are logical boundaries, not a new directory tree or a decision to split the implementation into multiple crates. The Rust source tree follows upstream paths according to the [mapping rules](source-layout.md).

| Group | Responsibility | Upstream reference source |
| --- | --- | --- |
| API | Provide functions, function-like macros, and decorator attribute macros with shared logic and input validation | `jax/__init__.py`, `jax/_src/api.py`, public namespaces |
| Arrays and types | Shapes, dtypes, trees, data handles, and metadata | `basearray.py`, `array.py`, `dtypes.py`, `tree_util.py` |
| Core | Primitives, tracers, abstract values, Jaxpr, and effects | `core.py`, `interpreters/partial_eval.py` |
| Transformations | AD, JVP/VJP, batching, and primitive rules | `interpreters/ad.py`, `interpreters/batching.py` |
| Operations | Python logic implementing numerical operations and APIs | `numpy/`, `scipy/`, `lax/`, `random/`, `nn/` |
| Orchestration | JIT, caching, placement, sharding, and execution orchestration | `pjit.py`, `interpreters/pxla.py`, `compiler.py`, `shard_map.py` |
| Lowering and integration | Translate program representations for compilers/backends; manage handles and errors across language boundaries; CPU primitive lowering uses StableHLO/PJRT and native FFI handlers (including LAPACK custom calls), not Rust host kernels | `interpreters/mlir.py`, `lib/`, Python wrappers in `jaxlib` |
| Preserved native components | Compilers, runtimes, kernels, and non-Python implementations | `jaxlib/`, XLA/PJRT dependencies, native plugins |
| Tools and validation | Translate build logic, CI scripts, tests/helpers, benchmarks, examples, and Python in documentation into Rust; do not alter Python-derived tests/fixtures to fit Rust | `build/`, `ci/`, `tests/`, `benchmarks/`, `examples/`, `docs/`, and other Python locations in the baseline |

Modules imported through `jaxlib` differ in language and responsibility. Classify them by their actual implementations rather than treating the whole directory as one native block.
