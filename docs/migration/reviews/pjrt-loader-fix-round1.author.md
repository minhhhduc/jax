# PJRT loader review fix round 1

Resolved the loader review findings:

- loading is explicitly unsafe with trusted-DLL, exact C ABI, no-unwind,
  initialized-prefix, alignment, readability, and lifetime requirements;
- failed construction now drops an owning `LibraryHandle`;
- close retains ownership on failure and clears only after successful unload;
- POSIX `dlerror` and Windows `GetLastError` diagnostics are copied at the
  required points;
- paths retain owned lossless `PathBuf` values and use platform-native path
  encoding;
- native fixture tests fail closed unless explicitly configured with the
  required MinGW target compiler, and verify unload by deleting exact fixture
  files/directories under a checked target root.

