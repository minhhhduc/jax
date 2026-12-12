# CI MSYS path converter fix round 1

The optional `should_convert` adaptation now preserves the source failure:
membership against `None` returns a typed `ShouldConvertError` whose display is
exactly `argument of type 'NoneType' is not iterable`. Internal environment
processing maps this to its runner error boundary; the CLI's required
`--convert` argument remains non-optional.

The ResultStore utility is now wired as the `report_resultstore_link` binary
and focused Cargo test target. Verification covers both CI utility targets,
formatting, and Clippy; native locale decoding and real `cygpath` availability
remain explicit provider limitations.
