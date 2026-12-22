use std::sync::Arc;
use std::thread;

use jaxlib::_jax::config::Config;

#[test]
fn generated_config_facade_preserves_global_local_and_thread_state() {
    let config = Arc::new(
        Config::with_options("rust_jax_config_contract", 1_i32, true, true, true)
            .expect("register config option"),
    );
    assert_eq!(config.name(), "rust_jax_config_contract");
    assert_eq!(config.value().unwrap(), 1);
    assert_eq!(config.get_global().unwrap(), 1);
    assert_eq!(config.get_local().unwrap(), None);

    config.set_global(2).unwrap();
    assert_eq!(config.value().unwrap(), 2);
    config.set_local(Some(3)).unwrap();
    assert_eq!(config.value().unwrap(), 3);
    assert_eq!(config.get_global().unwrap(), 2);
    assert_eq!(config.get_local().unwrap(), Some(3));

    config.set_global(4).unwrap();
    assert_eq!(config.value().unwrap(), 3);
    config.set_local(None).unwrap();
    assert_eq!(config.value().unwrap(), 4);

    let workers = (0..4)
        .map(|value| {
            let config = Arc::clone(&config);
            thread::spawn(move || {
                config.set_local(Some(value)).unwrap();
                assert_eq!(config.get_local().unwrap(), Some(value));
                assert_eq!(config.value().unwrap(), value);
                config.set_local(None).unwrap();
                assert_eq!(config.get_local().unwrap(), None);
            })
        })
        .collect::<Vec<_>>();
    for worker in workers {
        worker.join().expect("config worker completed");
    }
    assert_eq!(config.value().unwrap(), 4);
}
