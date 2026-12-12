# CI MSYS path converter fix round 3

Resolved both P2 findings from the corrected round-two review:

- Removed the standalone `python_repr` duplicate and now reuse
  `jax::_src::deprecations::python_repr`, preserving Python Unicode-15
  escaping and quote selection for help errors and failing command paths.
- Replaced the small hard-coded signal table with a cfg(unix) mapper based on
  host `libc` constants. It includes the standard signal set, platform-gated
  Linux/Android extras (`SIGSTKFLT`, `SIGPWR`, `SIGRTMIN`, `SIGRTMAX`) and
  platform-specific `SIGINFO`/`SIGEMT`, while preserving canonical Python
  names and the `unknown signal N` fallback.
- Updated argv basename extraction to use native `std::path::Path` semantics:
  backslashes are separators on Windows but ordinary filename characters on
  Unix, matching `os.path.basename` for the running platform.

Focused tests now cover NBSP, zero-width space, line separator, ASCII control,
and quote payloads in both explicit-help and failing-path diagnostics. Unix
signal mapping has a cfg(unix) test using `libc::SIGXCPU`; this Windows host
does not claim to execute that branch. Native UTF-8 subprocess decoding and
real `cygpath` availability remain documented limitations. Focused rustfmt,
tests, and Clippy pass; a workspace-wide fmt check remains blocked by a
concurrent ResultStore worker's formatting-only diff.
