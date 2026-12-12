# Linear-util DebugInfo fix round 1

This follow-up preserves the pinned `DebugInfo` named-tuple behavior while
closing three review findings.

`DebugInfo` fields are private. Consumers use read-only accessors and the
explicit `replace`/`with_unknown_names` operations, so callers cannot mutate
metadata in place or bypass immutable field sharing. The accessors expose the
immutable `Arc` handles for identity-sensitive consumers without exposing a
mutable field.

Source-location parsing now matches
`r'([^ ]+)( at (.+):(\d+))?$'` at newline boundaries: a single terminal `\n`
is accepted by `$`, embedded newlines are rejected by `.`, and multiple
terminal newlines remain invalid. Unicode decimal digits and arbitrary-
precision line values are unchanged.

`_clean_keystr_arg_names` requires a nonempty payload, matching the source
regex `r'<flat index ([^>]+)>'`; `<flat index >` is left unchanged while
nonempty Unicode-`Nd` payloads continue to be cleaned.
