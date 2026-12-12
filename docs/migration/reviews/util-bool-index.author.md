# Python bool indices in util sequence helpers

`PyIndex` now implements Python's `bool`-as-`int` behavior: `False` converts
to zero and `True` converts to one for sequence indexing, slicing lengths,
unflatten counts, tuple positions, and exact ratio arithmetic. The trait also
retains a source representation so tuple assertion diagnostics render invalid
boolean positions as `(True, length)` or `(False, length)`, rather than
conflating them with integer spellings.

The existing function and bang-macro paths remain shared; no new dependency,
native boundary, or decorator mapping is involved. Focused coverage exercises
all affected helpers, zero-division with `False`, and a representative bool
macro invocation.
