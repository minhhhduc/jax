use jaxlib::config::ConfigLibrary;

#[derive(Debug, PartialEq, Eq)]
struct BundledValue;

#[test]
fn bundled_native_config_abi_is_built_and_loadable() {
    let library = ConfigLibrary::open_bundled().expect("load Cargo-built config ABI");
    let value = jaxlib::config::ConfigValue::new(BundledValue);
    let key = library
        .api()
        .register("bundled_config_test", &value, false, false, false)
        .expect("register through Cargo-built config ABI");
    let roundtrip = library.api().get(key).expect("read bundled config value");
    assert_eq!(roundtrip.identity(), value.identity());
    assert_eq!(roundtrip.payload::<BundledValue>(), Some(&BundledValue));
}
