# Shared warning callback lock finding

Source checkpoint: `eb13c6efc52861e00460042cda87959568dbfd1f`.

## P1: warning callback runs while its registry mutex is held

`emit_warning_with_category` in `src/_src/deprecations.rs` invokes the handler
inside an `if let Some(handler) = warning_handler().lock().expect(...).clone()`
body. The temporary MutexGuard lives through that successful branch, including
the arbitrary callback. A handler that clears/replaces the installed handler
therefore blocks on the same non-reentrant mutex. Nested warning delivery can
also encounter the registry lock.

Root compiled a Rust 2024 scope probe against the actual host toolchain:
`.gitnexus/if-let-warning-lock-probe.rs`. It reports
`guard_released_before_body=false`. The shared warning function has the same
temporary-guard pattern. Existing passing tests did not exercise this reentry.

Clone the Arc handler under a short explicit guard, release that guard, and
only then invoke the callback. Reuse the existing registry/filter/capture
mechanism; no new warning framework is needed. A private unit regression can
check `warning_handler().try_lock()` inside the callback without a flaky
timeout or a hanging child. Clear capture/filter/handler state after the test.

The isolated enumerator candidate includes a proposed shared fix; it requires
independent review and integration. The current full workspace and structural
GitNexus gates do not resolve this semantic issue. No deprecation nodes are in
the 327-node deactive set, so no completed graph scope is reopened here. The
independent mesh preference/generation helpers do not call this warning path.
