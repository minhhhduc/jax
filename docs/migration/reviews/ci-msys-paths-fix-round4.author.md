# CI MSYS path converter fix round 4

Resolved both P2 findings from the round-three review:

- `CommandResult::return_code` is now an unsigned `u64`. The production
  `command_result_from_status` helper recovers Windows DWORD statuses by
  converting `ExitStatus::code()` through `u32` before widening, preserving
  high-bit values such as `0xC0000005` (`3221225477`) and `0xFFFFFFFF`
  (`4294967295`). Unix positive exits and signal status remain separate.
- `SIGPWR` is mapped through `libc::SIGPWR` on AIX, Solaris, and illumos in
  addition to the existing Linux/Android mapping. Target gating avoids
  applying platform-specific constants to every Unix target.

Windows tests exercise the real production status-conversion helper with raw
`ExitStatus::from_raw` values for 0, 3, `0xC0000005`, and `0xFFFFFFFF`, then
verify the decimal failure diagnostic. Unix signal mapping tests remain
cfg(unix); this Windows host cannot execute that branch because no Unix Rust
target is installed. The coordinator's separate ASCII `cygpath` smoke used a
child-only `PATH` override and converted `/d/work/projects/rust-jax` to
`D:\\work\\projects\\rust-jax`; it did not mutate the global environment.

Focused tests (16), Clippy, and formatting pass. UTF-8 subprocess decoding
remains the documented provider limitation, and no high-bit or Unicode native
`cygpath` claim is made beyond the stated fixtures.
