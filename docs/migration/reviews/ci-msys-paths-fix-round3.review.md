# CI MSYS path converter fix round 3 review

Status: independent re-review against JAX 0.12.1 at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`. Scope is the frozen round-three
shared-repr, native-basename, Unix signal-mapper, and focused-test changes in
the MSYS path converter.
Round-four fixes resolve both findings below; the UTF-8 provider boundary
remains active.

## Findings

### P2 - Windows exit statuses are sign-truncated before the diagnostic is rendered

- Rust: `ci/utilities/convert_msys_paths_to_win_paths.rs:31-35, 115-138`.
- Trigger: on Windows, a nonzero `cygpath` process exits with a status whose
  high bit is set, for example `0xC0000005` (decimal `3221225477`). The
  production adapter stores `output.status.code()` in
  `CommandResult::return_code: Option<i32>`.
- Impact: Rust's `ExitStatus::code()` API returns `Option<i32>`, while its
  Windows-specific raw process status is `u32`. Thus the example status is
  observed as `-1073741819` and the message becomes `returned non-zero exit
  status -1073741819.` Python's Windows `Popen` obtains the unsigned
  `GetExitCodeProcess` result and reports `3221225477`. The conversion still
  returns `None`, but its user-facing failure diagnostic is wrong for valid
  Windows statuses, including common crash/exception codes.
- Suggested fix: preserve the Windows raw status as `u32` through the
  command-result/error representation (or use a platform-aware exit-status
  enum), while retaining Unix's signed/signal distinction. Add a Windows-only
  raw-status regression using `0xC0000005u32` and assert the decimal Python
  diagnostic. A Windows-native process smoke was not available in this review,
  so this is a source/API-confirmed finding rather than an executed native
  fixture.

Evidence: Rust documents `ExitStatus::code() -> Option<i32>` and the Windows
`ExitStatusExt::from_raw(raw: u32)` representation in the
[ExitStatus API](https://doc.rust-lang.org/std/process/struct.ExitStatus.html);
the Windows implementation preserves the raw `u32` in
[std::os::windows::process](https://doc.rust-lang.org/src/std/os/windows/process.rs.html#157-170).
CPython 3.12's Windows subprocess path assigns `_winapi.GetExitCodeProcess`
directly to `returncode`
([subprocess.py lines 1426-1454](https://raw.githubusercontent.com/python/cpython/v3.12.0/Lib/subprocess.py#L1426-L1454));
`_winapi.GetExitCodeProcess` returns `DWORD`, and its generated converter uses
the unsigned `"k"` format
([_winapi.c converter](https://raw.githubusercontent.com/python/cpython/v3.12.0/Modules/_winapi.c#L60-L61),
[GetExitCodeProcess implementation](https://raw.githubusercontent.com/python/cpython/v3.12.0/Modules/_winapi.c#L1165-L1187)).

### P2 - The cfg(unix) signal table still omits CPython's SIGPWR on several Unix targets

- Rust: `ci/utilities/convert_msys_paths_to_win_paths.rs:158-191`.
- Trigger: a Unix target where libc defines `SIGPWR` but is neither Linux nor
  Android, such as AIX or Solaris/illumos, and `cygpath` terminates with that
  signal. The table adds `SIGPWR` only inside the Linux/Android extension block;
  the AIX block adds only `SIGRTMIN` and `SIGRTMAX`.
- Impact: Python exposes `SIGPWR` whenever the platform header defines it and
  renders `<Signals.SIGPWR: N>`, but this mapper falls through to `unknown
  signal N`. The round-three Linux/Windows-host checks do not exercise this
  target-specific branch.
- Suggested fix: mirror CPython's conditional signal constants for every
  supported `cfg(unix)` target, including `SIGPWR` wherever the selected libc
  exposes it, while retaining the canonical alias names (`SIGABRT` over
  `SIGIOT`, `SIGCHLD` over `SIGCLD`, and `SIGIO` over `SIGPOLL`). Add a
  target-gated raw-number mapper test or compile matrix for the OS-specific
  constants; do not count injected preformatted signal strings as mapper
  coverage.

CPython's pinned signal module adds `SIGPWR` under `#ifdef SIGPWR`
([signalmodule.c lines 1373-1378](https://raw.githubusercontent.com/python/cpython/v3.12.0/Modules/signalmodule.c#L1373-L1378));
the Rust libc definitions include it on [AIX](https://github.com/rust-lang/libc/blob/0.2.191/src/unix/aix/mod.rs#L1760-L1770)
and [Solaris](https://github.com/rust-lang/libc/blob/0.2.191/src/unix/solarish/mod.rs#L1005-L1017).

## Verified round-three behavior and bounded non-findings

- The duplicate MSYS `python_repr` helper is gone; diagnostics call the shared
  `jax::_src::deprecations::python_repr`. Focused tests exercise NBSP, zero
  width space, U+2028, ASCII control, and quote payloads in explicit-help and
  failing-path diagnostics.
- `argv0_basename` now uses host-native `Path` semantics. The Windows-host
  basename test passes, and the Unix backslash behavior is retained under
  `cfg(unix)`; no cross-host execution claim is made.
- Unix signal conversion now calls the libc-based mapper from the production
  adapter. The focused Unix-only test uses the raw `libc::SIGXCPU` value and a
  genuinely unknown number; the separate final-message test intentionally
  covers message formatting with injected signal text. Native `cygpath`
  termination was not available in this focused review; the coordinator's
  separate normal-status smoke does not exercise a high-bit Windows status.
- Round-two parser behavior remains intact, including unique abbreviations,
  attached values (including empty `--convert=`), repeated-option last-wins,
  option-position help, `--` termination, negative-number values, the valid
  bare `-` positional guard, explicit-help errors, required/unknown argument
  precedence, real-binary basename output, and source exit codes. The earlier
  bare-`-` finding remains retracted after checking CPython's one-character
  `_parse_optional` guard.
- Direct subprocess argv remains separate (`cygpath`, `-w`, path); file-not-found,
  normal status, successful trimming, environment order/filtering, failed
  literal `None`, empty-output newline, and typed `None` membership behavior
  remain covered. The converter is a private CLI utility, so no macro exposure
  is required.
- Native subprocess decoding remains UTF-8 rather than Python's Windows locale
  decoding. This is the documented unsupported provider boundary, not grounds
  to deactivate the source file. A separate coordinator smoke confirms a
  normal real `cygpath` conversion, but no Unicode-locale or high-bit-status
  native claim is made here.
- No Python execution, external service, Cargo/index, or graph state was used
  or changed. The connected graph/store and local Rust index remain
  stale/mismatched per the handoff, so this review makes no graph-completeness
  claim.

## Checks and evidence limits

- `cargo test --test convert_msys_paths_to_win_paths_test`: 16 passed on the
  Windows host.
- `cargo clippy --test convert_msys_paths_to_win_paths_test -- -D warnings`:
  passed.
- `cargo fmt --all -- --check`: passed in the current focused snapshot.
- The coordinator also ran a real ASCII `cygpath` conversion with the child
  process `PATH` override only (no global environment mutation):
  `/d/work/projects/rust-jax` converted to `D:\\work\\projects\\rust-jax`.
- Unix-target compilation beyond the current host and Windows raw high-bit
  status execution were not available; this review did not execute the real
  `cygpath` smoke. The coordinator supplied a separate normal-status smoke.
  The Windows status finding is established from the source/API type boundary
  and the pinned CPython implementation, not from a claimed high-bit run.

Verdict: **fixed** for unsigned Windows process statuses and cfg(unix)
SIGPWR mapping. Shared repr, native basename, parser behavior, and signal
formatting remain fixed. The UTF-8 locale limitation remains an explicit
provider frontier.
