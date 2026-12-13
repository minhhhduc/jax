# Review: hardware probe fidelity fix round 1

Candidate reviewed: `cb177e83b0c4148287d9a2551f20ee781ae74339` in
`work/hardware-probe-fidelity`. The pinned source is JAX 0.12.1 at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`, specifically
`jax/jax/_src/hardware_utils.py`.

## Findings

No actionable findings remain in this fix slice.

The previous vendor-path phase defect is corrected. The system filesystem
materializer filters paths that are absent while constructing the equivalent
glob result; `scan_tpu_vendor_paths` no longer performs a second existence
filter. A path supplied by the scanner therefore reaches `read_trimmed`, and
its `NotFound` (or other read) failure propagates through `io::Result` rather
than being skipped or converted into a panic. The test seam now verifies this
distinction directly.

The source's Unicode-string `\\s` behavior is represented by
`is_python_whitespace`, including ASCII C0 separators U+001C through U+001F,
while the property-file path still rejects non-ASCII contents before parsing,
matching the source's ASCII decoder. TPU text trimming uses the same predicate.

The `simd_count` conversion boundary is also aligned for the reviewed cases:
the first valid regex occurrence is converted once, an accepted 4300-digit
decimal value counts, and a conversion error for more than 4300 digits enters
the per-file debug path and does not increment the GPU count. Word boundaries,
ASCII decimal digits, and the source's first-match behavior are preserved.
`stop_at` remains an arbitrary-precision comparison after each positive count,
including zero, negative, and very large thresholds.

TPU, transparent-hugepage, and AMD probe failures retain their source phase:
TPU/THP filesystem reads use `io::Result`, the AMD outer directory failure
returns the documented `-1` sentinel with a warning, and per-property failures
are debug logged and skipped. The AMD `/dev/dxg` and missing-KFD short-circuit
paths remain before traversal. The explicit hardware log callback is cloned
under its mutex and invoked after the guard is dropped; the fallback logging
path likewise releases its registry lock before handler delivery. The
function-like macros call the same public functions exactly once, including
the updated `Result` carrier for TPU and THP.

## Residual adapter boundaries

The Rust carrier is `std::io::Result` rather than a Python exception object;
this preserves success/error phase and OS error information without requiring a
Python VM, but it does not claim Python exception-class or traceback identity.
The host filesystem and native logging/provider behavior remain outside this
bounded source review. The candidate's path-based test seams do not prove all
kernel/filesystem race outcomes, although the scanner/materializer split now
has the required source ordering.

## Verification

- `cargo test --test hardware_utils_test -- --nocapture`: 12 passed.
- `cargo clippy --test hardware_utils_test -- -D warnings`: passed.
- `cargo fmt --all -- --check`: passed.
- `git diff --check`: passed.
- Candidate `HEAD`: `cb177e83b0c4148287d9a2551f20ee781ae74339`.

No source, test, Cargo, Python, native, graph, or index files were changed;
only this review document was added. No commit or push was performed.
