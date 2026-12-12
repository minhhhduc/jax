# `ci/utilities/generate_invocation_id.py` author report

## Source mapping

- Baseline: `jax/ci/utilities/generate_invocation_id.py` at JAX 0.12.1
  (`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`).
- Rust implementation: `ci/utilities/generate_invocation_id.rs`.
- Focused checks: `tests/ci/utilities/generate_invocation_id_test.rs`.

The source's `main` makes one `uuid.uuid4()` call and prints its canonical
lowercase spelling plus one newline to stdout. The Rust CLI does the same and
returns a nonzero process status after reporting an OS-randomness failure to
stderr. The shared `generate_invocation_id_with_source` core permits
deterministic tests without weakening the production boundary.

The production source uses `BCryptGenRandom(NULL, ..., 0x00000002)` on
Windows, which requests the system-preferred RNG, and reads exactly from
`/dev/urandom` on Unix. Other platforms return an explicit unsupported-source
error. No clock, fallback PRNG, Python runtime, or new dependency is used.

The 16 random bytes are masked only for RFC 4122 version 4 and variant bits,
then formatted as `8-4-4-4-12` lowercase hexadecimal groups. The utility
generates exactly one ID per call.

## Verification

The focused tests cover deterministic formatting, version/variant masking,
random-source failure propagation, an actual OS-source smoke call, and the
function-like macro's `$crate` hygiene against a caller-local shadow. The
Windows smoke test and real CLI stdout/exit behavior were run on the current
Windows host; Unix-native behavior is not claimed as verified from Windows.

The root manifest contains only the required binary and focused-test entries
for this utility; no dependency was added.
