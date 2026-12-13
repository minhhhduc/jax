# SourceMap live-sequence review

Status: one actionable regression found. This review covers candidate commit
`6efcd13a8ed63897657fb5f3909cca0bb5d1c92f`, compared with base
`8d7c8b0ec9e630e6a11e466aea2816e3c9058e30`.

## Actionable finding

### P1 — `MappingsGenerator` loses current-group identity after live outer-list mutation

Location: `src/_src/sourcemap.rs:691-692`, `:716-723`, and `:730-760`.

`new_group()` stores only `current_group: Option<usize>`, and `new_segment()`
re-looks up that index through the mutable outer `SourceSequence` returned by
`mappings()`. The returned type is not an opaque snapshot: the public
`SourceSequence::List(SharedList<Arc<T>>)` variant at `:29-35` exposes the
`Arc<RwLock<Vec<...>>>`, so a caller can remove, reorder, or replace entries
through the live handle.

Trigger:

```text
generator.new_group()
let live = generator.mappings()
remove or reorder live's outer entry 0
generator.new_segment([0])
```

With removal, `handle_at(0)` returns `None` and Rust reports `MissingGroup`,
although the Python generator still owns the original `_cur_group` list and
appends to that detached list. With reordering, Rust appends to the wrong
line. With replacement by a tuple-backed line, `group.push(...).expect(...)`
can panic rather than append to the original current list. These outcomes are
observable through the candidate's newly promised live `mappings()` alias and
are separate from the intentionally active malformed-segment ordering gap.

Minimum fix: retain the group handle itself, not its outer index. On
`new_group()`, create the list-backed group, clone its sequence/inner list
handle into `current_group`, and append another handle to the outer mappings.
Have `new_segment()` append through that retained group handle. Add focused
tests for outer removal, reorder, and tuple replacement; each must continue to
use the original group without a panic or wrong-line append.

## Accepted residuals (not findings)

The candidate explicitly leaves these active as required by the contract:

- source-permissive JSON values, exact `json.dumps` spelling/ordering/
  escaping/non-finite behavior, and arbitrary sequence providers;
- raw segment tuple/list arity representation; and
- pinned `new_segment` malformed-length state/error ordering.

The fallible `source_hash()` correctly rejects list-backed fields through
`core::SourceError` and permits the tested all-tuple shape. Its `DefaultHasher`
numeric result is an explicitly Rust-specific adaptation, not claimed as exact
CPython hash parity; the contract treats only hashability/error behavior as
bounded here.

The sequence implementation releases list guards before cloning, formatting,
or equality work. For the concrete SourceMap field types, this preserves the
required alias/live-content behavior; no additional callback-under-lock issue
was found.

## Verification and evidence

- `cargo test --test sourcemap_test`: 11 passed.
- `cargo clippy --test sourcemap_test -- -D warnings`: passed.
- `cargo fmt --all -- --check`: passed.
- `git diff --check 8d7c8b0..6efcd13a8ed63897657fb5f3909cca0bb5d1c92f`: passed.
- Pinned upstream source `jax/jax/_src/sourcemap.py` at
  `f89b64d60e936e8612f15d8d5dd0c0003d5007fb` was inspected directly: Python
  stores `_cur_group` as the list object, while `_mappings` remains separately
  mutable.
- The project-local upstream source-mapper partition graph was queried
  read-only (`jax-v0-12-1-partition-experimental-source-mapper-20261210`,
  revision `e31934bfe7132cde6bcd6deca8ec2945e93d7a8e45923af4159bae54a51f183b`,
  225 nodes/280 edges). The connected GitNexus MCP did not expose repository
  `jax`; no graph was refreshed or mutated. The Rust index is the stale
  baseline at `8d7c8b0` (425 files/8,160 nodes), so it was not used as current
  candidate evidence.

No source, Cargo, graph, index, commit, or push changes were made by this
review.
