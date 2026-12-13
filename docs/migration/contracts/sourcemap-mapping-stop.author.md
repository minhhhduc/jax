# SourceMap mapping-line StopIteration contract

Status: bounded source-fidelity fix at the candidate commit. This slice
changes only `deserialize_mappings` and focused tests. It does not change the
SourceMap error enum, generator exception adapter, JSON behavior, numeric
hashing, or the accepted VLQ decoder implementation.

The pinned JAX 0.12.1 source is
`jax/jax/_src/sourcemap.py:150-156` at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`. Each non-empty semicolon-delimited
line is evaluated as `list(map(decode_segment, mapping.split(b",")))`.
`decode_segment` raises `StopIteration` for required-field EOF; CPython's
`map_next` returns that iterator termination without converting it to another
exception, and list iteration treats it as the end of that line. The outer
line comprehension then continues with later semicolon-delimited lines.

Rust therefore stops only the current line on `SourceMapError::TruncatedVlq`.
Other decoder errors propagate. The source-derived cases are:

- `A,` decodes one zero segment;
- `A,,AAAA` ignores the tokens after the first truncated token;
- `AA,A` produces an empty line;
- `A,AA,!` stops before the invalid token because `AA` has required-field EOF;
- `A,AA;AAAA` resumes decoding on the next line;
- `A,!` propagates `InvalidVlqByte`;
- `Ag` remains a valid one-field segment because optional continuation EOF is
  handled by the accepted `decode_segment` fix.

The implementation is a small line-local loop with explicit error matching,
so no general iterator/error framework or Python runtime is introduced.
Malformed mapping exception taxonomy beyond this bounded StopIteration
adaptation remains active.
