# Core `Primitive` state fix round-1 review

Status: accepted with no actionable findings, 2026-12-12.

## Scope and source authority

Reviewed candidate `0f6f57b094d53b6b702371995b53ac68d45fae63` in the isolated
`work/core-primitive-state` worktree. The pinned authority is JAX 0.12.1 at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`,
`jax/jax/_src/core.py:611-734`. Reviewed Rust locations are
`src/_src/core.rs:848-1229`, `src/macros/_src/core.rs:57-80`, and
`tests/core_primitive_test.rs`.

The candidate worktree content matches its commit tree exactly. Git blob
hashes are:

| Path | Blob |
| --- | --- |
| `src/_src/core.rs` | `578083de5b0804611af4c4081fcbaf9d93cdafe1` |
| `src/macros/_src/core.rs` | `1fcab6c95b0041dd32aecaba8d862013810c02aa` |
| `tests/core_primitive_test.rs` | `62ce6a8009a74f4bf7303fe5376b6d2845893f99` |
| `docs/migration/contracts/core-primitive-state.author.md` | `a64f3efb5210c01af678b19e64a1281a6fc208a0` |

The upstream source blob is
`61397a0c2edd561e1b15630c0c01fbea6e51bb0f`.

## Review result

No actionable findings remain. The committed specialized
`IntoPrimitiveRef for Primitive` conversion is present at
`src/_src/core.rs:1104-1120`: `PrimitiveRef::new(primitive.clone())`,
`From<Primitive>`, `From<&Primitive>`, `as_primitive_ref`, and
`from_primitive_ref` all retain the same `Arc<PrimitiveInner>` allocation.
The focused regression assertion at
`tests/core_primitive_test.rs:139-149` proves constructor/as-ref identity;
the previously observed dirty-worktree `Arc<Primitive>` split-identity edit
is absent from this candidate.

The implementation preserves the bounded source contract:

- fresh primitives have distinct identity even with equal names; clones and
  all concrete reference conversions alias one allocation;
- identity `Eq`/`Hash` is independent of mutable name and metadata;
- all five flags default to `false`, while `is_effectful` distinguishes
  `None`, opaque `false`, and opaque zero;
- name/effect replacement drops the old value after releasing the write lock,
  and the re-entrant destruction test passes;
- `get_bind_params` returns the exact incoming `JaxprParams` `Arc`;
- `is_high` ignores avals, scans insertion-ordered parameter values, accepts
  only direct high `Jaxpr` values, and does not recurse into nested values;
- each function-like macro is one `$crate` forwarding expression, so its
  arguments are evaluated once and macro paths remain hygienic.

The broader source methods (`bind`, tracing, callback ABI, eager execution,
and `to_lojax`) remain explicitly active; this review does not claim them
implemented.

## Verification

With `CC=C:/tools/msys64/mingw64/bin/x86_64-w64-mingw32-gcc.exe` and the
requested MSYS paths prepended to `PATH`:

- `cargo test --test core_primitive_test`: 6 passed
- `cargo test --test core_jaxpr_test`: 15 passed
- `cargo test --test core_jaxpr_util_test`: 12 passed
- `cargo test --test core_ir_test`: 11 passed
- strict `cargo clippy --test ... -- -D warnings` for all four targets:
  passed
- `cargo fmt --all -- --check`: passed

## Graph/index evidence and residual scope

The connected GitNexus MCP registry does not expose either `jax` or
`rust-jax`; explicit context queries returned repository-not-found. The
project-local Rust index receipt is a passed isolated refresh in
`.gitnexus/rust-jax/analyze-rust-guard.last.json`, with 313 files and 6,640
nodes, no `jax/`-prefixed indexed paths, and unchanged upstream metadata and
Ladybug hashes. Its metadata is stale for this candidate: it records commit
`4b7e574be38be90dd69b0a9d66b813fe4967f158`, while the reviewed candidate is
`0f6f57b094d53b6b702371995b53ac68d45fae63`; no graph/index refresh or
mutation was performed. Source inspection and executable tests therefore
support this bounded acceptance; no current graph caller/callee claim is made.

The pre-existing untracked `core-primitive-state.review.md` was left
untouched. No production, Cargo, upstream, graph, or Git-history changes were
made.
