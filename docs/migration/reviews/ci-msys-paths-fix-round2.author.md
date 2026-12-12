# CI MSYS path converter fix round 2

Resolved all findings from `ci-msys-paths.review.md`:

- Added argparse-compatible unique long-option abbreviations for `--convert`
  and `--help`, including attached values, while retaining the source's
  default abbreviation behavior (no `allow_abbrev=False` product change).
- Preserved argparse option parsing order: help is acted on at its position,
  a missing `--convert` value wins over a following help token, `--` ends
  option parsing, negative numeric strings and bare `-` can be values, and
  unknown arguments are reported after required-option validation.
- Accepted `--convert=` as an empty-string value, preserved repeated-option
  last-wins behavior, rendered explicit help arguments with Python-style repr,
  and used argv[0]'s basename in usage output.
- Rendered signal failures as Python's `Signals` enum repr for known signals
  and `unknown signal N` for unknown signals.

The focused test target now has 13 tests, including injected signal cases and
real process fixtures through `CARGO_BIN_EXE_convert_msys_paths_to_win_paths`
for help, invalid help arguments, missing values, empty attached conversion,
and basename behavior. UTF-8 subprocess decoding remains the documented
native-locale provider limitation; no real `cygpath` installation is claimed.
