use std::sync::{Arc, Mutex};

use jax::_src::lru_cache::LruCache;

#[test]
fn host_utilities_contract_batch() {
    let root = std::env::temp_dir().join(format!(
        "rust_jax_host_utilities_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let cache = LruCache::new(&root, 64.into(), Some(1.0)).unwrap();
    cache.put("entry", b"value").unwrap();
    assert_eq!(cache.get("entry").unwrap(), Some(b"value".to_vec()));

    let events = Arc::new(Mutex::new(Vec::new()));
    let captured = Arc::clone(&events);
    jax::monitoring::clear_event_listeners();
    jax::monitoring::register_event_listener(Arc::new(move |event, _| {
        captured.lock().unwrap().push(event.to_owned());
    }));
    jax::monitoring::record_event("host-contract");
    assert_eq!(&*events.lock().unwrap(), &["host-contract"]);
    jax::monitoring::clear_event_listeners();

    std::fs::remove_dir_all(root).unwrap();
}
