use std::collections::HashMap;
use std::sync::Mutex;

use jax::_src::compilation_cache_interface::{CacheInterface, get, put};
use jax::_src::effects::{Effect, EffectTypeSet, EffectValue};
use jax::_src::traceback_util::{TracebackFrame, filter_traceback, include_filename, register_exclusion};

#[derive(Debug)]
struct MarkerEffect;

impl Effect for MarkerEffect {}

#[derive(Default)]
struct MemoryCache(Mutex<HashMap<String, Vec<u8>>>);

impl CacheInterface for MemoryCache {
    type Error = std::convert::Infallible;

    fn get(&self, key: &str) -> Result<Option<Vec<u8>>, Self::Error> {
        Ok(self.0.lock().unwrap().get(key).cloned())
    }

    fn put(&self, key: &str, value: &[u8]) -> Result<(), Self::Error> {
        self.0.lock().unwrap().insert(key.to_owned(), value.to_vec());
        Ok(())
    }
}

#[test]
fn foundation_contract_batch_preserves_effect_cache_and_traceback_boundaries() {
    let registry = EffectTypeSet::new();
    registry.add_type::<MarkerEffect>();
    let effect = EffectValue::new(MarkerEffect);
    assert!(registry.contains(&effect));

    let cache = MemoryCache::default();
    assert_eq!(get(&cache, "missing").unwrap(), None);
    put(&cache, "key", b"artifact").unwrap();
    assert_eq!(get(&cache, "key").unwrap(), Some(b"artifact".to_vec()));

    let internal = "D:/foundation_contract_internal";
    register_exclusion(internal);
    assert!(!include_filename("D:/foundation_contract_internal/core.py"));
    let frames = vec![
        TracebackFrame {
            filename: "D:/foundation_contract_user/model.py".to_owned(),
            name: "run".to_owned(),
            lineno: 7,
        },
        TracebackFrame {
            filename: "D:/foundation_contract_internal/core.py".to_owned(),
            name: "bind".to_owned(),
            lineno: 9,
        },
    ];
    let filtered = filter_traceback(&frames);
    assert_eq!(filtered.len(), 1);
    assert_eq!(filtered[0].name, "run");
}
