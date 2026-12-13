# PJRT client devices implementation note

This implementation covers the source-verified PJRT prefix through
`PJRT_Device_LocalHardwareId` (the 64-bit end offset is 296). It binds client
platform/process/version metadata, ordered all/addressable device arrays,
global and local lookup, and the device-description/addressability getters.
Skipped table slots and topology are not read.

`PjrtClient` is a cheap handle to an `Rc<PjrtClientInner>`. `PjrtDevice`
retains that same owner, and the inner owner performs exactly one native
destroy call after the final client/device owner is dropped. Therefore
`PjrtClient::destroy(self)` relinquishes only that handle when devices remain;
the native client and its callbacks/loader lease remain alive until those
devices are dropped. Device and description pointers are borrowed native
objects and are never destroyed by Rust.

Metadata strings are copied using their explicit byte sizes. Enumeration
order is retained, native device pointers are cached for identity, and
malformed null output/count combinations become owned Rust errors. The
addressability check precedes the local-hardware-ID call; non-addressable
devices return `None`.

The fixture is an ABI/ownership test double compiled against the pinned XLA
header. Its successful operations do not claim a real backend or Python
wrapper completion. Under the user-selected native policy, malformed or null
callback-error factories terminate with a diagnostic; this fixture exercises
that behavior through the client callback child-process tests.
