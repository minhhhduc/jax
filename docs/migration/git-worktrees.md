# Git and worktree tracking

This repository is the Rust JAX port workspace. It has its own Git repository
at the project root, separate from any ancestor repository that may contain
the workspace directory. The upstream JAX checkout at `/jax/` remains an
ignored reference tree and is never committed here.

## Repository and remote

- Remote: `https://github.com/minhhhduc/jax.git`
- Default integration branch: `main`
- Port branch: `work/jax-0.12.1-port`
- Baseline: JAX `0.12.1`, analyzed upstream commit
  `f89b64d60e936e8612f15d8d5dd0c0003d5007fb`

The GitHub repository is private and is the authorized destination for project
checkpoints. A push requires the coordinator's gate after the local tests and
repository-scope checks pass. Do not force-push, publish a release, or create
an empty pull request.

## Checkpoint sequence

1. Keep `main` as the local initial checkpoint branch.
2. Run the coordinator's current Rust-only format, test, and Clippy checks.
3. Stage the project inventory explicitly, excluding ignored reference data,
   graph stores, build outputs, and any file still owned by an active worker.
4. Create an ordinary WIP commit with the configured project author identity.
5. Create `work/jax-0.12.1-port` from that checkpoint.
6. Push only after coordinator confirmation; use ordinary fast-forward pushes.

The initial checkpoint must not include a partial
`docs/migration/contracts/core-ir.md` while its contract researcher is still
working. The file can be staged in a later checkpoint after its owner and the
coordinator confirm that it is complete.

## Source-scoped parallel worktrees

Current reviewable branch checkpoint: `work/core-primitive-state` at
`0f6f57b094d53b6b702371995b53ac68d45fae63`, saved remotely and tracked in
[draft PR #1](https://github.com/minhhhduc/jax/pull/1) against
`work/jax-0.12.1-port`. Independent review and integration remain pending;
publishing this draft does not mark its source subtree complete.

Use linked worktrees under the ignored project-local `.worktrees/` directory.
Each worker receives a dedicated branch and a disjoint source/documentation
ownership set. A worker must not edit another worker's owned files, and a
worker must not reuse another worker's worktree or branch.

Example setup for a worker assigned to `src/_src/util.rs`:

```powershell
git worktree add .worktrees/util-<task-id> -b work/util-<task-id> work/jax-0.12.1-port
Set-Location .worktrees/util-<task-id>
```

Before creating a worktree, verify that its branch and path are unused:

```powershell
git branch --list work/<task-id>
git worktree list
```

Workers commit only their owned files and report the commit, branch, tests,
and any cross-file dependency that must be integrated. Integration happens on
the port branch through ordinary cherry-picks or merges after review; never
rewrite another worker's history.

## Scope and ignore boundaries

The root `.gitignore` intentionally excludes:

- `/jax/`, the upstream reference checkout;
- `/.gitnexus/` and `/.degraph/`, local analysis stores;
- `/target/` and `/jaxlib/target/`, Rust build outputs; and
- `/.worktrees/`, linked worker checkouts.

The `.gitnexusignore` file independently keeps the upstream checkout, graph
stores, and build outputs out of Rust indexing while allowing tests and
benchmarks to be analyzed. Do not add upstream clones, generated graph/cache
data, credentials, environment files, or build products to a commit. Review
`git status --ignored --untracked-files=all` before each checkpoint.

This tracking setup does not change the Rust implementation, Cargo manifests,
requirements, architecture decisions, or graph/index stores.
