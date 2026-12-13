# Mesh assignment helper root findings

Candidate: `f659240a3c5c62c5911b76773bbd646fef0b1164`.
Pinned source: JAX 0.12.1, `mesh_utils.py:639-680`.

## P2: logical rank is read before the physical broadcast gate

`_generate_logical_mesh` reads `logical_mesh_shape.shape_len()` before building
the physical index broadcast. Python completes `physical_indices` first and
only then evaluates `len(logical_mesh_shape)` for `logical_indices`.

Trigger: a physical rank incompatible with the assignment row dimension,
combined with a logical shape provider whose length getter fails or has an
observable callback. Python raises the physical broadcast ValueError without
calling the logical provider; the candidate calls the provider first and can
return its error instead. Defer the logical length read/conversion until after
physical broadcast succeeds. Add a counted/failing provider regression that
fails the eager implementation and preserves the later successful-call order.

## Diagnostic fidelity remains verification work

The candidate's physical/logical broadcast messages and shape-index errors
are bespoke Rust diagnostics, not demonstrated source diagnostics. The earlier
review accepted typed error taxonomy while leaving exact text active. Audit
the pinned NumPy compatibility boundary and preserve the original error class,
message and ordering before claiming these helper subtrees complete. Do not
turn a typed first batch into a full source-equivalence claim.

The earlier independent six-test/clippy/format results are historical passing
evidence; they do not cover the failing provider order above. The candidate is
not integrated or deactivated. Enumerator, torus, public and native frontiers
remain active.
