# PJRT loader review fix round 3

Closed-owner view creation is now guarded. `PjrtApiLoader::api()` returns
`Result<PjrtApi<'_>, PjrtLoaderError>` and returns `HandleClosed` after a
successful close. Owned metadata snapshots remain available. A failed close
keeps the native handle and continues to permit a borrowed view until the
caller retries and successfully closes it. The compile-fail borrow test still
proves a live view prevents mutable close.

Configured Windows verification remains green: 1 loader state unit test, 10
ABI tests, 4 native fixture tests, and 1 compile-fail doc test; Clippy and
workspace formatting pass.

