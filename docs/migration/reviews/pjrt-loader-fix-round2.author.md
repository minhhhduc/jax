# PJRT loader review fix round 2

The final ownership finding is resolved. `LibraryHandle` is now the sole
release owner; the redundant `PjrtApiLoader::Drop` release was removed.
`PjrtApiLoader::close(&mut self)` preserves the handle when the injected or OS
release fails, allowing an explicit retry, and clears it only after successful
release. The loader borrow prevents closing while a `PjrtApi` view is still in
use, with a compile-fail documentation regression.

A private Windows unit regression opens a real C fixture DLL, injects a failure
closure that does not call the OS release, verifies the handle remains owned,
then performs the real close and verifies the DLL can be deleted. The full
configured gate passes 1 loader state unit test, 10 ABI tests, 4 loader fixture
tests, and the borrow compile-fail doc test.

