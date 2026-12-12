# `linear_util.DebugInfo` metadata contract

This slice ports the immutable debug metadata value from the pinned
`jax/_src/linear_util.py` source (lines 280–405). `InitialResultPaths` is an
identity-bearing singleton. `DebugInfo` shares unchanged immutable fields on
replacement and preserves the source field order: `traced_for`,
`func_src_info`, `arg_names`, and `result_paths`.

Result-path callbacks are represented as fallible Rust callables and execute
only in `resolve_result_paths`; the initial marker asserts before any callback
can run. Callback errors remain the existing `SourceError` class and cause.
The source filename expression is matched with the equivalent of
`r'([^ ]+)( at (.+):(\d+))?$'`. Line numbers use arbitrary-precision
`BigInt`, including Unicode decimal digits.

`set_result_paths` deliberately requires a `KeyPathProvider`. This repository
does not yet contain the upstream native pytree/tree-util provider, so the
metadata layer does not invent a Rust traversal or silently flatten values.
The provider must perform source-equivalent `generate_key_paths`; this layer
only applies `_clean_keystr_arg_names` and the `result` prefix. Completing the
provider remains an active frontier.

`missing_debug_info` routes through the existing deprecations warning
provider with category `DeprecationWarning`, preserving its warning filters,
stack-level handling, and error promotion. No independent warning system is
introduced.

The upstream `WrappedFun`, transformation generators, and native pytree
traversal remain active and are intentionally outside this slice.
