# DeviceGrid length and reshape compatibility findings

Review target: integrated source `d66756041a358e7bd46848e0f6c1df08b5c3ef4f`.
The 534-test snapshot and fresh structural index gates pass, but the cases
below are absent from those tests. They invalidate the completed status of
the two initial ring functions until the adapter is corrected and reverified.
The prime-factor helper and constant tables are unaffected.

## P1: DeviceInput uses flattened element count for ndarray length

The DeviceGrid implementation of `DeviceInput::device_len` returns the grid's
total element count. Source ndarray length is the first axis, with a TypeError
for a scalar array. For a grid containing 0..8 with shape (4,2), the source
v4i/v8i handler takes its four-row branch, gathers rows (0,1,3,2), and can
reshape to (8,). Rust instead reports length eight and returns None. A (8,2)
v2/v3 grid likewise selects the wrong branch.

Keep total-size semantics where ndarray's size is required for reshape, but
map device-sequence length to axis zero. A zero-dimensional input must report
TypeError with `len() of unsized object` before later conversion or shape
work. [NumPy 2.0 array_length implementation](https://raw.githubusercontent.com/numpy/numpy/v2.0.0/numpy/_core/src/multiarray/mapping.c)
establishes the axis-zero and scalar-error behavior at lines 54-63.

## P1: valid inferred reshape dimensions are rejected

`shape_usizes` rejects every negative dimension, although source reshape
supports an inferred dimension. A nonempty device sequence reshaped to (-1,)
is valid source behavior. The same shared adapter is used by initial ring and
new v5 handlers. Fix normalization and source-compatible errors while retaining
ndarray's actual reshape/view/copy operations; this is not a new array engine.
[NumPy reshape documentation](https://numpy.org/doc/2.0/reference/generated/numpy.reshape.html)
defines the documented -1 inference; inspect the pinned native shape helper
for additional negative values, multiple unknowns, zero-sized ambiguities and
conversion/overflow ordering before encoding regression expectations.

## Error diagnostics

Current reshape errors format Rust vectors rather than source shape tuples.
Audit exact class/message/order at the input conversion and reshape boundary.
Positive advanced-index failures must retain NumPy's IndexError rather than
be collapsed into ValueError when a fallible provider's conversion yields a
different array shape. Keep view aliasing, device identity, signed-stride
validation and no-callback-under-borrow proofs intact.

The working graph must reopen only the two affected function-owned subtrees;
new v5 roots remain active. Provisional foundation completion requests derived
from the old 225-node state must not run. The repair has an isolated worktree
and requires independent source review, focused regressions, a new full
workspace snapshot and a current isolated Rust index before completion marks.
