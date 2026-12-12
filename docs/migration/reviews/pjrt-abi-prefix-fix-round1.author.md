# PJRT ABI prefix fix round 1

The raw-pointer validator now reads only four initialized scalar fields:
outer `struct_size`, nested version `struct_size`, `major_version`, and
`minor_version`. It no longer copies the complete `PJRT_Api_Version`, which
could have read an uninitialized opaque extension pointer or padding. The
caller safety contract requires those scalar fields to be initialized,
physically readable, correctly aligned, and live; extension pointers and
padding are not read or required to be initialized.

`MaybeUninit<PJRT_Api>` coverage in `pjrt_abi_test.rs` initializes only those
four fields and validates successfully. The nested and outer size checks still
precede all version reads.

