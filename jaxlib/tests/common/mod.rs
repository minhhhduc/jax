use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static NEXT_FIXTURE_ID: AtomicU64 = AtomicU64::new(0);

/// Reserve a process-unique fixture directory before compiling into it.
///
/// The timestamp is only entropy. `create_dir` is the ownership check, and the
/// atomic sequence handles Windows clocks that report the same value to
/// parallel test threads.
pub fn unique_fixture_root(prefix: &str) -> PathBuf {
    let target = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("workspace root")
        .join("target");
    std::fs::create_dir_all(&target).expect("create fixture target directory");
    let process = std::process::id();
    loop {
        let sequence = NEXT_FIXTURE_ID.fetch_add(1, Ordering::Relaxed);
        let timestamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock")
            .as_nanos();
        let root = target.join(format!("{prefix}-{process}-{timestamp}-{sequence}"));
        match std::fs::create_dir(&root) {
            Ok(()) => return root,
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => panic!(
                "create fixture output directory {}: {error}",
                root.display()
            ),
        }
    }
}
