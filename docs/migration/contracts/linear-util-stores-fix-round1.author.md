# Linear-util Store error-context fix

The occupied `EqualStore` path now preserves both layers of source exception
state. A comparison/truthiness provider failure is returned as the original
`Store occupied` error with `Error::source() == None`, display suppression,
and `suppresses_context() == true`; its original provider error remains
inspectable through `StoreException::handler_context()` and retains a
`SourceError` class, message, and cause when supplied.

A false comparison returns the new exact
`Store occupied with not-equal value` error with the same suppression flags,
while its handler context separately retains the original occupied error.
This keeps the source distinction between `__cause__` suppression and
`__context__` retention; provider context is never replaced by `source()`.

The equality/truthiness callback remains outside storage locks. Existing
reentrant reset/store mutation, post-unlock destruction, value identity,
empty-marker identity, diagnostics, and `_missing_debug_info` aliases remain
unchanged. Focused tests cover provider class/message/cause, source/display
suppression, and the false-comparison occupied context.
