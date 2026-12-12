use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

#[cfg(unix)]
use std::os::unix::fs::symlink;

use jax::_src::compilation_cache_interface::CacheInterface;
use jax::_src::logging_config::{self, CppMinLogLevelProvider, LogLevel};
use jax::_src::lru_cache::{ATIME_SUFFIX, CACHE_SUFFIX, LruCache, LruCacheError};
use num_bigint::BigInt;

fn fixture_path(name: &str) -> PathBuf {
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock before Unix epoch")
        .as_nanos();
    std::env::temp_dir().join(format!(
        "rust_jax_lru_{name}_{}_{}",
        std::process::id(),
        timestamp
    ))
}

fn max(value: i64) -> BigInt {
    BigInt::from(value)
}

fn cache(path: &Path, max_size: i64) -> LruCache {
    LruCache::new(path, max(max_size), Some(10.0)).expect("create cache")
}

fn keys(path: &Path) -> Vec<String> {
    let mut keys = fs::read_dir(path)
        .expect("read cache directory")
        .filter_map(Result::ok)
        .filter_map(|entry| {
            let name = entry.file_name().to_string_lossy().into_owned();
            name.strip_suffix(CACHE_SUFFIX).map(str::to_owned)
        })
        .collect::<Vec<_>>();
    keys.sort();
    keys
}

#[test]
fn missing_present_empty_and_duplicate_values_follow_cache_contract() {
    let path = fixture_path("basic");
    let cache = cache(&path, -1);
    assert_eq!(cache.get("missing").unwrap(), None);

    cache.put("a", b"first").unwrap();
    cache.put("a", b"second").unwrap();
    cache.put("empty", b"").unwrap();
    assert_eq!(cache.get("a").unwrap(), Some(b"first".to_vec()));
    assert_eq!(cache.get("empty").unwrap(), Some(Vec::new()));
    assert_eq!(keys(&path), vec!["a", "empty"]);

    fs::remove_dir_all(path).unwrap();
}

#[test]
fn empty_keys_are_rejected_without_filesystem_changes() {
    let path = fixture_path("empty-key");
    let cache = cache(&path, -1);
    assert_eq!(cache.get(""), Err(LruCacheError::EmptyKey));
    assert_eq!(cache.put("", b"value"), Err(LruCacheError::EmptyKey));
    assert_eq!(keys(&path), Vec::<String>::new());
    fs::remove_dir_all(path).unwrap();
}

#[test]
fn bounded_cache_evicts_least_recently_used_and_missing_atime_first() {
    let path = fixture_path("eviction");
    let cache = cache(&path, 2);
    cache.put("a", b"a").unwrap();
    cache.put("b", b"b").unwrap();

    // Force deterministic timestamps while retaining the real on-disk format.
    fs::write(path.join(format!("a{ATIME_SUFFIX}")), 1_u64.to_le_bytes()).unwrap();
    fs::write(path.join(format!("b{ATIME_SUFFIX}")), 2_u64.to_le_bytes()).unwrap();
    cache.put("c", b"c").unwrap();
    assert_eq!(keys(&path), vec!["b", "c"]);

    fs::remove_file(path.join(format!("b{ATIME_SUFFIX}"))).unwrap();
    cache.put("d", b"d").unwrap();
    assert_eq!(keys(&path), vec!["c", "d"]);
    fs::remove_dir_all(path).unwrap();
}

#[test]
fn empty_values_do_not_force_eviction_until_nonempty_write() {
    let path = fixture_path("empty-eviction");
    let cache = cache(&path, 1);
    cache.put("a", b"a").unwrap();
    cache.put("b", b"").unwrap();
    assert_eq!(keys(&path), vec!["a", "b"]);

    fs::write(path.join(format!("a{ATIME_SUFFIX}")), 2_u64.to_le_bytes()).unwrap();
    fs::write(path.join(format!("b{ATIME_SUFFIX}")), 1_u64.to_le_bytes()).unwrap();
    cache.put("c", b"c").unwrap();
    assert_eq!(keys(&path), vec!["c"]);
    fs::remove_dir_all(path).unwrap();
}

#[test]
fn reopening_cache_and_enabling_eviction_preserve_existing_entries() {
    let path = fixture_path("reopen");
    let unbounded = cache(&path, -1);
    unbounded.put("a", b"a").unwrap();
    assert!(!path.join(format!("a{ATIME_SUFFIX}")).exists());
    drop(unbounded);

    let bounded = cache(&path, 2);
    assert_eq!(bounded.get("a").unwrap(), Some(b"a".to_vec()));
    bounded.put("b", b"b").unwrap();
    assert_eq!(keys(&path), vec!["a", "b"]);
    fs::remove_dir_all(path).unwrap();
}

#[test]
fn oversized_values_are_not_written_and_zero_size_allows_empty_entries() {
    let path = fixture_path("limit");
    let warnings = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
    let captured = Arc::clone(&warnings);
    let cache = cache(&path, 1).with_warning_sink(Arc::new(move |message| {
        captured.lock().unwrap().push(message.to_owned());
    }));
    cache.put("large", b"too large").unwrap();
    assert_eq!(cache.get("large").unwrap(), None);
    assert_eq!(warnings.lock().unwrap().len(), 1);
    cache.put("single'quote", b"also too large").unwrap();
    assert!(
        warnings
            .lock()
            .unwrap()
            .iter()
            .any(|message| message.contains("key \"single'quote\""))
    );
    cache.put("double\"quote", b"also too large").unwrap();
    cache.put("both''\"", b"also too large").unwrap();
    cache.put("both'\"\"", b"also too large").unwrap();
    let warnings = warnings.lock().unwrap();
    assert!(
        warnings
            .iter()
            .any(|message| message.contains("key 'double\"quote'"))
    );
    assert!(
        warnings
            .iter()
            .any(|message| message.contains("key 'both\\'\\'\"'"))
    );
    assert!(
        warnings
            .iter()
            .any(|message| message.contains("key 'both\\'\"\"'"))
    );
    drop(warnings);
    cache.put("empty", b"").unwrap();
    assert_eq!(cache.get("empty").unwrap(), Some(Vec::new()));
    fs::remove_dir_all(path).unwrap();
}

#[test]
fn configured_logging_routes_real_cache_hits_misses_and_evictions() {
    logging_config::update_debug_log_modules(None);
    logging_config::set_output_sink(None);
    logging_config::set_cpp_min_log_level_provider(None);
    let provider: CppMinLogLevelProvider = Arc::new(|_| Ok(()));
    logging_config::set_cpp_min_log_level_provider(Some(provider));
    let records = Arc::new(std::sync::Mutex::new(Vec::new()));
    let captured = Arc::clone(&records);
    logging_config::set_output_sink(Some(Arc::new(move |record| {
        captured.lock().unwrap().push(record.clone());
    })));

    logging_config::update_logging_level_global(Some("WARNING")).unwrap();
    let path = fixture_path("logging");
    let unbounded = cache(&path, -1);
    assert_eq!(unbounded.get("missing").unwrap(), None);
    assert_eq!(
        records
            .lock()
            .unwrap()
            .iter()
            .filter(|record| record.message == "Cache miss for key: 'missing'")
            .count(),
        0
    );

    logging_config::update_debug_log_modules(Some("jax._src.lru_cache"));
    assert_eq!(unbounded.get("missing").unwrap(), None);
    let snapshot = records.lock().unwrap();
    assert_eq!(
        snapshot
            .iter()
            .filter(|record| record.message == "Cache miss for key: 'missing'")
            .count(),
        2
    );
    assert!(
        snapshot
            .iter()
            .filter(|record| {
                record.level == LogLevel::Debug
                    && record.logger_name == "jax._src.lru_cache"
                    && record.message == "Cache miss for key: 'missing'"
            })
            .count()
            >= 2
    );
    drop(snapshot);

    unbounded.put("hit", b"value").unwrap();
    records.lock().unwrap().clear();
    assert_eq!(unbounded.get("hit").unwrap(), Some(b"value".to_vec()));
    let snapshot = records.lock().unwrap();
    assert_eq!(
        snapshot
            .iter()
            .filter(|record| record.message == "Cache hit for key: 'hit'")
            .count(),
        2
    );
    assert!(
        snapshot
            .iter()
            .filter(|record| {
                record.level == LogLevel::Debug
                    && record.logger_name == "jax._src.lru_cache"
                    && record.message == "Cache hit for key: 'hit'"
            })
            .count()
            >= 2
    );
    drop(snapshot);

    let bounded = cache(&fixture_path("logging-eviction"), 1);
    bounded.put("logging_a", b"1").unwrap();
    records.lock().unwrap().clear();
    bounded.put("b", b"2").unwrap();
    let snapshot = records.lock().unwrap();
    assert_eq!(
        snapshot
            .iter()
            .filter(|record| record
                .message
                .contains("Evicting cache entry 'logging_a': file size 1 bytes"))
            .count(),
        2
    );
    assert!(
        snapshot
            .iter()
            .filter(|record| {
                record.level == LogLevel::Debug
                    && record.logger_name == "jax._src.lru_cache"
                    && record
                        .message
                        .contains("Evicting cache entry 'logging_a': file size 1 bytes")
            })
            .count()
            >= 2
    );
    drop(snapshot);

    logging_config::update_debug_log_modules(None);
    logging_config::update_logging_level_global(None).unwrap();
    logging_config::set_output_sink(None);
    logging_config::set_cpp_min_log_level_provider(None);
    fs::remove_dir_all(path).unwrap();
    fs::remove_dir_all(bounded.path).unwrap();
}

#[test]
fn body_errors_are_followed_by_a_successful_operation_after_unlock() {
    let path = fixture_path("unlock-after-error");
    let cache = cache(&path, 2);
    fs::create_dir(path.join(format!("broken{CACHE_SUFFIX}"))).unwrap();
    assert!(cache.get("broken").is_err());
    fs::remove_dir(path.join(format!("broken{CACHE_SUFFIX}"))).unwrap();
    cache.put("after-error", b"ok").unwrap();
    assert_eq!(cache.get("after-error").unwrap(), Some(b"ok".to_vec()));
    fs::remove_dir_all(path).unwrap();
}

#[cfg(unix)]
#[test]
fn eviction_counts_symlink_target_size_like_os_stat() {
    let path = fixture_path("symlink-size");
    let cache = cache(&path, 4);
    let target = path.join("large-target");
    fs::write(&target, b"12345678").unwrap();
    symlink(&target, path.join(format!("linked{CACHE_SUFFIX}"))).unwrap();

    cache.put("new", b"x").unwrap();
    assert!(!path.join(format!("linked{CACHE_SUFFIX}")).exists());
    assert!(target.exists());
    assert_eq!(cache.get("new").unwrap(), Some(b"x".to_vec()));
    fs::remove_dir_all(path).unwrap();
}

#[test]
fn eviction_disabled_never_creates_access_time_files() {
    let path = fixture_path("no-atime");
    let cache = cache(&path, -1);
    cache.put("a", b"a").unwrap();
    cache.get("a").unwrap();
    assert!(
        fs::read_dir(&path)
            .unwrap()
            .filter_map(Result::ok)
            .all(|entry| !entry.file_name().to_string_lossy().ends_with(ATIME_SUFFIX))
    );
    fs::remove_dir_all(path).unwrap();
}

#[test]
fn cache_interface_and_function_like_macros_share_the_same_backend() {
    let path = fixture_path("macros");
    let cache = cache(&path, -1);
    jax::cache_put!(&cache, "key", b"value").unwrap();
    assert_eq!(
        jax::cache_get!(&cache, "key").unwrap(),
        Some(b"value".to_vec())
    );
    jax::lru_cache_put!(&cache, "macro-key", b"macro-value").unwrap();
    assert_eq!(
        jax::lru_cache_get!(&cache, "macro-key").unwrap(),
        Some(b"macro-value".to_vec())
    );
    assert_eq!(
        CacheInterface::get(&cache, "key").unwrap(),
        Some(b"value".to_vec())
    );
    fs::remove_dir_all(path).unwrap();
}

#[test]
fn lock_timeout_is_reported_and_lock_is_released_after_operations() {
    let path = fixture_path("lock-timeout");
    let cache = LruCache::new(&path, max(2), Some(0.0)).expect("create cache");
    let ready = path.join("child-ready");
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args(["lock_holder_child", "--exact", "--nocapture"])
        .env("RUST_JAX_LOCK_HOLDER_PATH", &path)
        .env("RUST_JAX_LOCK_READY_PATH", &ready)
        .spawn()
        .unwrap();
    let started = std::time::Instant::now();
    while !ready.exists() && started.elapsed() < std::time::Duration::from_secs(2) {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert!(ready.exists(), "child lock holder did not become ready");

    let blocked = cache.put("blocked", b"x");
    assert!(
        matches!(blocked, Err(LruCacheError::LockTimeout { .. })),
        "unexpected lock result: {blocked:?}"
    );
    child
        .wait()
        .unwrap()
        .success()
        .then_some(())
        .expect("child lock holder failed");
    cache.put("released", b"x").unwrap();
    fs::remove_dir_all(path).unwrap();
}

#[test]
fn lock_holder_child() {
    let Ok(path) = std::env::var("RUST_JAX_LOCK_HOLDER_PATH") else {
        return;
    };
    let ready = std::env::var("RUST_JAX_LOCK_READY_PATH").unwrap();
    let lock_file = File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(Path::new(&path).join(".lockfile"))
        .unwrap();
    lock_file.lock().unwrap();
    fs::write(ready, b"ready").unwrap();
    std::thread::sleep(std::time::Duration::from_millis(300));
    lock_file.unlock().unwrap();
}

#[test]
fn concurrent_writers_serialize_through_the_cache_lock() {
    let path = fixture_path("concurrent");
    let first = Arc::new(cache(&path, 32));
    let second = Arc::new(cache(&path, 32));
    let first_thread = std::thread::spawn(move || first.put("first", b"1"));
    let second_thread = std::thread::spawn(move || second.put("second", b"2"));
    first_thread.join().unwrap().unwrap();
    second_thread.join().unwrap().unwrap();
    assert_eq!(keys(&path), vec!["first", "second"]);
    fs::remove_dir_all(path).unwrap();
}

#[test]
fn nonlocal_paths_are_reported_as_an_unimplemented_capability() {
    let result = LruCache::new("s3://bucket/cache", max(-1), None);
    assert!(matches!(
        result,
        Err(LruCacheError::CloudPathUnsupported(_))
    ));
}

#[cfg(windows)]
#[test]
fn canonical_file_uris_normalize_to_the_direct_windows_path() {
    let direct = fixture_path("file-uri");
    let direct_cache = cache(&direct, -1);
    direct_cache.put("key", b"value").unwrap();
    let direct_canonical = fs::canonicalize(&direct).unwrap();
    let slash_path = direct.to_string_lossy().replace('\\', "/");

    for uri in [
        PathBuf::from(format!("file:///{slash_path}")),
        PathBuf::from(format!("file://{slash_path}")),
    ] {
        let uri_cache = LruCache::new(uri, max(-1), None).unwrap();
        assert_eq!(fs::canonicalize(&uri_cache.path).unwrap(), direct_canonical);
        assert_eq!(uri_cache.get("key").unwrap(), Some(b"value".to_vec()));
    }
    fs::remove_dir_all(direct).unwrap();
}
