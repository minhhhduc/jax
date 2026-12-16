# Review: hardware probe fidelity

Candidate reviewed: `e62b1f6d85e0e981ccb7599a3d481a2267e3dccb` in
`work/hardware-probe-fidelity`. The pinned source is JAX 0.12.1 at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`, specifically
`jax/jax/_src/hardware_utils.py`. This is a bounded host-probe review; native
device initialization, accelerator enums beyond this module, and runtime
provider integration remain active.

## Findings

### P1 — TPU vendor existence filtering is in the wrong phase and hides a read race

`src/_src/hardware_utils.rs:95` checks `vendor_path.exists()` inside
`scan_tpu_vendor_paths`, immediately before `read_trimmed`. In the source,
`glob.glob('/sys/bus/pci/devices/*/vendor')` materializes the matching paths
first, and the loop then calls `Path.read_text()` without a try/except. If a
vendor file exists during glob materialization but is removed before the read,
the source raises `FileNotFoundError`; the candidate's second `exists()` check
silently skips it and continues. The same helper also makes the test seam's
missing path look like a glob miss, conflating materialization with the later
read phase.

Keep missing-path filtering in the system filesystem materializer (the layer
that enumerates the glob-equivalent directory entries), pass already-yielded
paths into the scanner, and remove the scanner-level suppression. A path that
was yielded must reach `read_trimmed` and preserve its read failure. Test
fixtures should distinguish a path absent during materialization from a path
removed after materialization rather than expecting the scanner to filter both.

### P2 — `simd_count` does not match Unicode `re` `\\s` for ASCII controls

`src/_src/hardware_utils.rs:173-178` advances over
`character.is_ascii_whitespace()`, which recognizes only the conventional
ASCII whitespace set. The pinned source uses the Unicode string pattern
`r"\\bsimd_count\\s+(\\d+)\\b"` on text opened with `encoding='ascii'`.
ASCII decoding rejects non-ASCII bytes, but it does not reject ASCII control
characters U+001C--U+001F. Python's `re` documentation defines Unicode-string
`\\s` in terms of `str.isspace()`; the CPython `_sre` implementation routes
the Unicode predicate through `Py_UNICODE_ISSPACE`. Consequently a valid ASCII
fixture such as `"simd_count\u001c7"` matches the source pattern but is not
recognized by the candidate. Preserve the source regex whitespace set (while
retaining ASCII-only file decoding), and add control-separator regressions.

Evidence: [Python 3.12 `re` syntax, `\\s`](https://docs.python.org/3.12/library/re.html#regular-expression-syntax)
and the CPython `_sre` Unicode predicate mapping in
[`sre_lib.h`](https://github.com/python/cpython/blob/v3.12.0/Modules/_sre/sre_lib.h).

## Verified behavior

- The TPU ID table, `.0` filter, traversal order, arbitrary-precision count,
  last-recognized-version behavior, NVIDIA nodes, transparent huge-page
  predicate, and function-like macro forwards are structurally preserved.
- AMD `/dev/dxg` shortcut, KFD outer warning versus per-file debug handling,
  `-1` outer-failure sentinel, BigInt `stop_at` comparisons (zero, negative,
  and huge), first-count ordering, and reentrant logging callbacks outside the
  handler lock are correct for the reviewed seams.
- ASCII decoding failures and non-ASCII property contents are routed through
  the inner debug path. Word boundaries and ASCII `\\d+` are otherwise aligned
  because the source file is opened with the ASCII codec.
- `statvfs`, NVIDIA, TPU enum, and logging wrappers retain their existing
  bounded adapters; no native backend or provider capability is claimed.

One further source-edge residual is worth keeping explicit: Rust `str::trim()`
uses Unicode `White_Space`, while Python `str.strip()` follows
`str.isspace()` (which includes the C0 separators U+001C--U+001F). This affects
path files containing those controls around an ID, not ordinary hardware
files, and is outside the changed probe phase; it should be addressed if
byte-for-byte pathological text fidelity is required.

## Verification

- `cargo test --test hardware_utils_test -- --nocapture`: 12 passed.
- `cargo clippy --test hardware_utils_test -- -D warnings`: passed.
- `cargo fmt --all -- --check`: passed.
- `git diff --check`: passed.

No source, test, Cargo, Python, native, graph, or index files were changed;
only this review document was added. No commit or push was performed.
