# SourceMap line-local iterator exhaustion review

Candidate: `d430a25929e2c1c765c415e310a5c44bc9da4add`.
Source: pinned JAX 0.12.1 `sourcemap.py:150-156` at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`.

No actionable finding in this bounded fix. Python's `list(map(...))` consumes
StopIteration from required-field EOF as the end of the current mapping line.
Rust now matches only TruncatedVlq at that boundary, stops the line and then
continues the semicolon loop. Other decoder errors propagate. Whole-input ASCII
validation remains before line decoding; optional continuation EOF still follows
the previously accepted decoder behavior.

Root inspected the source/patch and independently ran 18 focused tests, strict
focused Clippy and formatting successfully. Cases cover trailing empty tokens,
required EOF before later invalid ASCII tokens, continuation on another line,
invalid-byte propagation and the optional `Ag` case. The old `A,` error test
was corrected to the actual source iterator semantics.

Acceptance does not close SourceMap, exact exception taxonomy, permissive/exact
JSON, providers, numeric hash parity or native source-mapper integration. The
primary Rust index predates this isolated candidate. No Python runtime/oracle
or graph mutation was used; combined checks are required after integration.
