# Core IR identity review fixes: round 2

This round closes the two remaining P1 findings from the independent review
of the core identity/provider slice.

`FlatTreeProvider::unflatten` now returns the typed unpackable leaf sequence.
`AbstractValueRef::raise_val2` performs provider unflattening first and then
invokes the aval's virtual `raise_val` hook. Provider failure therefore makes
zero aval calls, while successful unflattening preserves aval-specific
validation/transformation and error propagation. `lower_val2` continues to
lower before provider flattening and returns provider-owned metadata.

The source `raise_val` arity boundary now uses the exact CPython-shaped
messages: zero values report `not enough values to unpack (expected 1, got
0)`, while two or more report `too many values to unpack (expected 1)`.

Regression tests record unflatten/raise order, assert aval override results,
assert provider failures do not invoke the aval, and check both diagnostics.
No native PyTree algorithm or external NumPy dependency was introduced.
