# Implementation notes: PJRT plugin attributes

This slice binds the source-defined `PJRT_Plugin_Attributes` operation from
the pinned PJRT C header. The implementation deliberately remains below the
native registry and does not select or synthesize plugin state. Callers must
perform the native initialization sequence explicitly before asking for
attributes.

The returned process-lifetime C data is copied into Rust-owned byte/scalar
values. Explicit-length byte vectors preserve NUL and non-UTF-8 data, while
the raw C enum value is kept separate from Rust's known tag set. Unknown tags
are diagnosed before their inactive union member could be touched. All
foreign-pointer checks are documented as bounds/alignment preconditions; they
cannot prove that an arbitrary native pointer is physically mapped.

The C fixture and focused Windows test are intentionally separate from the
existing initialization fixture. They compile the exact pinned header, expose
layout probes, exercise all known value kinds and malformed output paths, and
verify owner unload plus post-unload use of the copied result. No external
NumPy runtime or new dependency is involved.
