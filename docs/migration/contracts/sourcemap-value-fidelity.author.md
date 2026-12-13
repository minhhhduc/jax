# SourceMap value equality and hashing fidelity

Baseline: JAX 0.12.1 at `f89b64d60e936e8612f15d8d5dd0c0003d5007fb`.

`SourceMapValue` equality is Python-shaped across its supported typed and
dynamic views. Numeric bool/int/finite-float values use the exact binary64
comparison already used by JSON equality; equal values share one canonical
hash path, including signed zero and the retained NaN equality adaptation.
This is a deterministic Rust hash adaptation, not a claim of CPython's
process-randomized numeric hash algorithm.

String views compare UTF-16 units directly. A typed `String` and dynamic JSON
string therefore cannot conflate a lone surrogate with U+FFFD. String and
nullable-string sequences compare when their list/tuple kind and elements
match; nullable `Some` values compare equal to ordinary strings. Dynamic JSON
arrays use the same sequence-kind rule. Nested mapping views compare numeric
segment fields exactly, preserving outer and line list/tuple identity.

Hashing retains the existing boundary: list-backed sequences and dynamic JSON
objects return `TypeError` with CPython-shaped messages `unhashable type:
'list'` and `unhashable type: 'dict'`, in the existing validation order.
Tuple-backed equal views use shared scalar/string/nested-segment hash helpers,
so equality implies equal hashes without adding a generic Python hash VM.

Focused checks live in the SourceMap integration tests and the private hash
contract tests in `src/_src/sourcemap.rs`. Provider, source-mapper, exact
CPython randomized hash, and broader constructor frontiers remain active.
