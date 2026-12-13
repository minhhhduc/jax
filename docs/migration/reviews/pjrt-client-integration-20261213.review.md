# PJRT and SourceMap combined integration review

Status: integration record for the frozen combined candidate. This document
does not claim a real CPU backend or full JAX/native completion.

## Candidate and provenance

The integration worktree is based on primary commit
`05c088216be5bbe48ee8e5606b19c6142d6f4760` and ends at the candidate commit
recorded with this review. Its PJRT production/fixture source is byte-for-byte
equal to `work/pjrt-native` at
`39c0f888992a5e1a3f308e77d48b4dbb36dcb838`:

```text
git diff work/pjrt-native HEAD -- jaxlib
=> empty
```

The PJRT surface therefore consists of the independently reviewed client,
device, error, loader, plugin, and fixture implementation. The imported
`pjrt-client-create.md` and six `pjrt-client*.review.md` files are retained as
historical source evidence from 2026-12-12; their earlier pending-policy
observations are not rewritten as earlier decisions.

The four SourceMap commits are the accepted frozen sequence:

- `6efcd13a8ed63897657fb5f3909cca0bb5d1c92f` - initial live sequences;
- `2e5550031eb6216c409ae680f8f826ac3ca8a627` - independent review;
- `406122a9b6bfc272a4b1d49cdb446232de12bf56` - current-group identity fix;
- `c137a936925bacad530a326c129859edfeda4167` - accepted final review.

SourceMap remains active beyond this bounded slice. Its focused 14-test
verification, strict clippy, and formatting gate were independently rerun by
the coordinator before this exact commit assembly; no SourceMap production
conflict occurred here.

## Native authority and policy

The native authority is the pinned PJRT C header at XLA revision
`97b8433b3ed82b78b742f751d2c7f510e5d78d25`, preserved unchanged under
`jaxlib/native/xla/pjrt/c/pjrt_c_api.h`. The C client fixture is compiled
against that header and exercises ABI offsets, ownership, callbacks, metadata,
error conversion, and cleanup. No C/C++ backend algorithm was changed.

On 2026-12-13 the user selected Windows CPU directly and selected process
termination with a diagnostic for an absent, invalid, null, or null-result
PJRT callback-error factory. The integrated client implementation and child
process fixtures exercise that policy. This decision date is distinct from
the historical review documents imported above.

## Exact checks

With:

```text
CC=C:\tools\msys64\mingw64\bin\x86_64-w64-mingw32-gcc.exe
PATH=C:\tools\msys64\mingw64\bin;C:\tools\msys64;<existing PATH>
```

the integrated jaxlib run recorded in
`jaxlib/target/pjrt-integration-logs/cargo-test-nocapture.log` passed:

- 1 jaxlib library unit test;
- 10 PJRT ABI tests;
- 14 PJRT client/device/callback tests, including child-process fatal-policy
  checks;
- 9 PJRT error transport tests;
- 4 loader tests;
- 6 plugin-attribute tests;
- 5 plugin-initialization tests; and
- 4 passing compile-fail/ABI doc tests.

That is 49 executable tests plus 4 doc tests, all from the captured run.
`cargo clippy --manifest-path jaxlib/Cargo.toml --all-targets -- -D warnings`,
`cargo fmt --all -- --check`, and `git diff --check` passed. An earlier run
without the required `CC` failed at the fixture's explicit compiler
precondition; it was rerun with the exact environment above and the successful
nonquiet output was retained.

## Boundaries and non-claims

This candidate does not provide a real PJRT CPU DLL, compile/execute smoke
path, hardware runtime proof, Python bridge, NumPy runtime, or CPython-backed
construction. It does not add dependencies, alter the pinned native header,
rewrite native algorithms, mutate graphs/indexes, or claim general client/device
`Send`/`Sync` guarantees. Historical pending policy text remains historical;
the only newly resolved policy recorded here is the user decision dated
2026-12-13.
