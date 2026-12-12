# PJRT plugin attributes contract

Status: source-verified, implementation-ready contract for the operation after
plugin initialization. This slice is a low-level Rust-to-C ABI adapter; it is
not a backend registry, version-policy implementation, or NumPy replacement.

## Source authority and ordering

The unchanged pinned authority is `jaxlib/native/xla/pjrt/c/pjrt_c_api.h` from
OpenXLA revision `97b8433b3ed82b78b742f751d2c7f510e5d78d25`. In the append-only
`PJRT_Api` table, `PJRT_Plugin_Attributes` immediately follows
`PJRT_Plugin_Initialize`. A caller must establish the native plugin's required
initialized state before invoking this operation. The Rust adapter does not
invent a per-loader state flag, call initialization implicitly, retry, or
replace the native registry.

The table slot is read only when `api->struct_size` covers the complete
attributes slot. On the verified 64-bit MinGW layout, the slot is at byte 72
and its end is byte 80. Both values are derived with `offsetof`/`sizeof` in
the Rust and C fixture rather than inferred from a padded Rust `PJRT_Api`.

## Argument and record layout

The pinned argument record is:

```text
PJRT_Plugin_Attributes_Args
  struct_size       size_t
  extension_start   PJRT_Extension_Base*
  attributes        const PJRT_NamedValue*  (out)
  num_attributes    size_t                  (out)
```

Its exact `PJRT_STRUCT_SIZE(..., num_attributes)` is 32 bytes on the verified
64-bit target. The adapter initializes that exact size, a null extension
pointer, and zero output fields before the single foreign call.

Each returned `PJRT_NamedValue` is read as an independent C record with the
pinned 56-byte stride and known prefix ending at `value_size` (also 56 bytes
on the verified target). The adapter reads a record's `struct_size` first and
rejects a short record before reading any later field. It never constructs a
Rust reference to the complete untrusted foreign array or to a foreign union.

The named-value tag is stored as a raw `i32`, matching the C enum's ABI. Known
tags are string (0), int64 (1), int64 list (2), float (3), and bool (4). Scalar
values require `value_size == 1`; string/list lengths are element counts.
Unknown tags are retained in the diagnostic as their raw signed value and are
never interpreted by reading an inactive union member.

## Owned result and byte fidelity

`PJRT_Plugin_Attributes` documents that its array and all values have process
lifetime. The Rust operation copies every name and value into an owned result
before returning. Names and strings are `Vec<u8>` with explicit lengths: NUL
bytes and invalid UTF-8 are preserved. Int64 lists are copied into owned
`Vec<i64>`; float and bool values are copied using their exact C scalar types.
The raw bool byte is validated as `0` or `1` before conversion to Rust `bool`;
other bytes are rejected without reading padding or another union member.

The operation is valid only while the loader owner and native table remain
loaded. The returned Rust values do not borrow the DSO, so they remain usable
after an explicit owner close. The caller's unsafe contract must still ensure
that the native process-lifetime allocation is readable for the call and that
the callback has the exact non-unwinding C ABI. Null output is valid only when
`num_attributes == 0`.

## Defensive foreign-memory checks

Before any foreign dereference, the adapter checks the API/table slot prefix,
argument and record sizes, nullability, alignment, checked count/stride
multiplication, pointer-address arithmetic, `isize` bounds, and fallible Rust
allocation. It checks name/list pointers for null when their lengths are
non-zero, required element alignment, and byte-length overflow. These checks
are necessary bounds checks, not a proof that an arbitrary pointer refers to a
mapped allocation; that physical-readability and callback-callability proof
remains an explicit caller obligation in the unsafe operation contract.

A native error is converted through the same API's existing error callbacks and
destroyed exactly once. A null error means success. No automatic retry or
secondary foreign operation occurs after an error or malformed output.

## Verification boundary

The real C fixture uses the pinned header and OS loader. It covers successful
records of all five known kinds, owned returned errors, malformed record sizes,
lengths, tags and bool bytes, short/null table slots, zero-output calls, owner
close, and use of the copied result after unload. It proves the ABI and
ownership adapter only; it does not prove a real PJRT backend, client, device,
registry, or non-64-bit layout.
