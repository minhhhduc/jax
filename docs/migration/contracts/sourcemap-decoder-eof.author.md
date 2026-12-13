# SourceMap optional-field EOF contract

Status: bounded source-fidelity fix at the candidate commit. This slice
changes only `decode_segment` and its focused tests. It does not change the
`SourceMapError` enum, `MappingsGenerator`, `SourceMap` field model, JSON
behavior, or the broader source-mapper frontier.

The pinned source is JAX 0.12.1
(`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`),
`jax/jax/_src/sourcemap.py:125-142`. Python catches `StopIteration` only
around the complete optional source and name `decode_vlq` calls. Therefore a
truncated optional VLQ at `b"Ag"` produces the one-field segment `(0,)`, and a
truncated optional name at `b"AAAAg"` produces the four-field segment
`(0, 0, 0, 0)`. EOF while decoding the required source-line or source-column
fields remains `TruncatedVlq`. Invalid optional bytes and invalid continuation
bytes remain `InvalidVlqByte` rather than being treated as optional EOF.

Rust now calls `decode_vlq` directly for each optional field and catches only
`SourceMapError::TruncatedVlq`; all other errors propagate. The iterator is
still consumed once, and bytes after the optional fifth field remain
unconsumed. The direct function and existing function-like macro share this
implementation; focused tests cover both forms.

This is not a claim of complete Python exception taxonomy, JSON compatibility,
SourceMap dataclass completion, or source-mapper/native integration.
