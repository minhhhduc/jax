# CI MSYS path converter translation

## Scope

This bounded slice translates the pinned JAX 0.12.1 source
`jax/ci/utilities/convert_msys_paths_to_win_paths.py` to
`ci/utilities/convert_msys_paths_to_win_paths.rs`. The upstream graph's file
node and its `msys_to_windows_path`, `should_convert`, and `main` descendants
remain active; this document records implementation evidence only and does
not claim completion of the surrounding CI utilities.

The bounded graph read used the pinned upstream partition
`.degraph/graphs/g-jax-v0-12-1-partition-ci-20261210/graph.json` (source root
`jax/ci`). It contains the file node, the three function nodes, parser/args
variables, and the expected file/function and `main` caller edges; all are
still active. The separate Rust GitNexus store was not mutated.

## Rust mapping and adaptations

- `msys_to_windows_path` invokes `cygpath` with separate `-w` and path
  arguments through `std::process::Command`; no shell command is assembled.
- `CygpathCommand` is the production adapter. `CommandRunner` and
  `convert_environment` permit ordered environment and subprocess fixtures
  without mutating the process-global environment or pretending that a real
  `cygpath` installation was available during tests.
- Missing `cygpath` and nonzero exits print the source messages and preserve a
  selected failed conversion as the literal `None` shell value. The nonzero
  diagnostic reproduces the source `CalledProcessError` command and status
  form for normal exit statuses.
- Output trimming follows Python Unicode whitespace, including Python's
  additional U+001C..U+001F separator characters. Environment iteration order
  is retained from the supplied iterator (`std::env::vars()` for the CLI).
- `should_convert` accepts `Option<&[String]>` and returns the source-equivalent
  typed `TypeError` (`argument of type 'NoneType' is not iterable`) for `None`,
  rather than silently selecting no variables. The CLI always passes a present
  list because `--convert` is required and has one-or-more values.
- `main` is a Cargo binary entry-point adaptation. `run_with` and the helper
  functions share the executable's implementation and are directly tested;
  no JAX decorator or public function/macro API is present in this source.

## Verification

The focused integration target covers successful conversion and exact Unicode
trimming, missing-command and nonzero diagnostics, ordered environment output,
failed `None` retention, empty-output newline behavior, optional-list
adaptation, and `--convert`/`--help` parser status behavior. The tests use an
injected runner; real `cygpath` end-to-end behavior remains environment
dependent and is not claimed here. Native subprocess text decoding is UTF-8 in
the Rust adapter; other native locale encodings remain an explicit provider
boundary and are not claimed covered by this slice.
