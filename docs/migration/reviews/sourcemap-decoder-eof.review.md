# SourceMap optional VLQ EOF review

Candidate: `6c58e6dd2845a16254c77f17288b5f4511747fc8`.
Source: pinned JAX 0.12.1 `sourcemap.py:125-142` at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`.

No actionable finding in this bounded decoder correction. The source catches
StopIteration from the entire optional source/name VLQ call, including an
incomplete continuation. Rust now matches only TruncatedVlq at those two
boundaries. Required column/line/source-column failures still propagate;
invalid bytes are not mistaken for EOF. The fifth field does not consume
trailing data, and the existing bang forward shares the corrected function.

Root independently inspected the source and patch, then ran 16 focused tests,
strict focused Clippy and formatting successfully. `Ag` and `AAAAg` regressions
fail the previous implementation; required truncation, bad continuation and
trailing-byte consumption cases bound the catch behavior.

Read-only upstream GitNexus context resolved the exact decode_segment symbol
and its decode_vlq/test edges through the project-local MCP helper. Receipt:
`.gitnexus/leader-upstream-source-native-contexts-response-20261213.log`.
The primary Rust index does not include this isolated candidate yet.

This does not close SourceMap, exact exception taxonomy, permissive/exact JSON,
dynamic providers, numeric hash parity or generator state behavior. No Python
runtime/oracle, graph mutation or native backend was used. Combined checks
remain required after integration.
