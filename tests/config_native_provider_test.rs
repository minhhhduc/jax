//! Python-free end-to-end coverage for the Rust configuration provider.

use std::collections::HashMap;
use std::error::Error;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use indexmap::IndexMap;
use num_bigint::BigInt;

use jax::_src::config::native::{ConfigNativeProvider, NativeConfigError, NativeConfigValue};
use jax::_src::config::{
    BoolStateOptions, Config, ConfigError, ConfigMetadata, ConfigParseError, EnumClassStateOptions,
    EnumStateOptions, ExplicitX64Mode, FloatStateOptions, IntStateOptions, LegacyPrngKeyState,
    NativeConfigProvider, NativeSlot, NumpyDtypePromotion, OptionalEnumStateOptions,
    SourceEnumOptions, SourceErrorClass, SourceNumericInput, SourceNumericValue, SourceStringInput,
    SourceStringValue, StateOptions, StringStateOptions, bool_flag, bool_flag_with_hook,
    bool_state, enum_class_state, enum_flag, enum_state, enum_state_parser,
    enum_state_parser_with_validator, enum_state_values, enum_string_state_parser,
    enum_string_state_parser_with_validator, float_flag, float_state, float_state_parser, int_flag,
    int_state, int_state_parser, int_state_parser_with_validator, make_user_context,
    optional_bool_state, optional_enum_state_value, optional_enum_state_values,
    optional_enum_string_state_parser, optional_string_state, optional_string_state_parser,
    optional_string_state_value, parse_bool_value, register_additional_states_from,
    register_compilation_cache_states_from, register_compiler_memory_runtime_states_from,
    register_error_checking_states_from, register_initial_states_from, register_numpy_states_from,
    register_prng_states_from, register_runtime_states_from, string_flag, string_state,
    string_state_parser,
};
use jax::_src::tree_util::{RustTreeNone, RustTreeTuple};
use jaxlib::config::{ConfigApiError, STATUS_ARITY};

fn native_sources() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("jaxlib")
        .join("native")
        .join("config")
}

fn library_file_name() -> &'static str {
    if cfg!(windows) {
        "config_native_provider.dll"
    } else {
        "libconfig_native_provider.so"
    }
}

struct NativeEnumOptions {
    values: Vec<String>,
    display: String,
}

struct OpaqueTupleElement;

impl SourceEnumOptions<NativeConfigValue> for NativeEnumOptions {
    fn contains(&self, value: &NativeConfigValue) -> Result<bool, ConfigParseError> {
        Ok(matches!(
            value.source_string_input(),
            SourceStringInput::ExactString(value) | SourceStringInput::StringSubclass(value)
                if self.values.iter().any(|candidate| candidate == value)
        ))
    }

    fn source_display(&self) -> Result<String, ConfigParseError> {
        Ok(self.display.clone())
    }
}

fn build_fixture_library() -> PathBuf {
    let sources = native_sources();
    let core = sources.join("config_core.cc");
    let api = sources.join("config_c_api.cc");
    assert!(
        core.is_file() && api.is_file(),
        "native config sources are missing"
    );

    let compiler = std::env::var_os("CXX")
        .or_else(|| std::env::var_os("CC"))
        .expect("CXX or CC must name the fixture compiler");
    let output_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("target")
        .join(format!(
            "config-native-provider-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("system clock")
                .as_nanos()
        ));
    std::fs::create_dir_all(&output_root).expect("create fixture output directory");
    let library = output_root.join(library_file_name());

    let mut command = Command::new(&compiler);
    command
        .arg("-std=c++17")
        .arg("-shared")
        .arg("-static-libgcc")
        .arg("-static-libstdc++");
    if !cfg!(windows) {
        command.arg("-fPIC");
    }
    let output = command
        .arg("-I")
        .arg(&sources)
        .arg(&core)
        .arg(&api)
        .arg("-o")
        .arg(&library)
        .output()
        .expect("spawn the fixture compiler");
    assert!(
        output.status.success(),
        "config provider fixture failed to build:
{}",
        String::from_utf8_lossy(&output.stderr)
    );
    library
}

fn assert_arity_error(error: ConfigError<NativeConfigError>, expected: &str) {
    let source = (&error as &dyn Error)
        .source()
        .expect("ConfigError should retain provider cause");
    assert!(
        source.downcast_ref::<NativeConfigError>().is_some(),
        "first cause should be NativeConfigError: {source}"
    );
    let api_source = source
        .source()
        .expect("NativeConfigError should retain ABI cause");
    assert!(
        api_source.downcast_ref::<ConfigApiError>().is_some(),
        "second cause should be ConfigApiError: {api_source}"
    );
    match error {
        ConfigError::Provider(NativeConfigError::Api(ConfigApiError::Call { code, message })) => {
            assert_eq!(code, STATUS_ARITY);
            assert_eq!(message, expected);
        }
        other => panic!("expected native arity error, got {other:?}"),
    }
}

#[test]
fn native_provider_preserves_registry_tls_identity_and_lifecycle() {
    let library = build_fixture_library();
    let provider = Arc::new(
        ConfigNativeProvider::open(&library).expect("load native config provider fixture"),
    );
    let bundled_provider = Arc::new(
        ConfigNativeProvider::open_bundled().expect("load the Cargo-built native config provider"),
    );
    let bundled_value = NativeConfigValue::string("bundled-default");
    let bundled_id = bundled_provider
        .register(
            "bundled_native_provider_test",
            bundled_value.clone(),
            ConfigMetadata::default(),
        )
        .expect("register through Cargo-built native config provider");
    assert_eq!(
        bundled_provider.get(bundled_id).unwrap().identity(),
        bundled_value.identity()
    );
    let bundled_config = Config::new(Arc::clone(&bundled_provider));
    let bundled_default = NativeConfigValue::from(true);
    let bundled_legacy_flag = bool_flag(
        &bundled_config,
        "bundled_legacy_flag_metadata",
        bundled_default.clone(),
        vec!["legacy flag help".to_owned()],
        HashMap::from([(String::from("extra"), String::from("legacy extra"))]),
    )
    .expect("legacy flag should register");
    assert_eq!(
        bundled_legacy_flag.value().identity(),
        bundled_default.identity()
    );
    let raw_hook_ids = Arc::new(Mutex::new(Vec::<usize>::new()));
    let raw_hook_ids_in_hook = Arc::clone(&raw_hook_ids);
    let raw_flag = bool_flag_with_hook(
        &bundled_config,
        "bundled_raw_flag",
        NativeConfigValue::from(true),
        move |value: Arc<NativeConfigValue>| {
            raw_hook_ids_in_hook
                .lock()
                .unwrap()
                .push(value.identity() as usize);
            Ok(())
        },
        Vec::<String>::new(),
        HashMap::<String, String>::new(),
    )
    .unwrap();
    let raw_string = NativeConfigValue::string("raw string");
    let assert_legacy_identity = |expected: &NativeConfigValue| {
        assert_eq!(bundled_legacy_flag.value().identity(), expected.identity());
        assert_eq!(
            bundled_config
                .read("bundled_legacy_flag_metadata")
                .unwrap()
                .identity(),
            expected.identity()
        );
        assert_eq!(
            bundled_config
                .values()
                .unwrap()
                .into_iter()
                .find(|(name, _)| name == "bundled_legacy_flag_metadata")
                .unwrap()
                .1
                .identity(),
            expected.identity()
        );
    };
    bundled_config
        .update("bundled_legacy_flag_metadata", raw_string.clone())
        .expect("flag update should alias the holder");
    assert_legacy_identity(&raw_string);
    bundled_config
        .update("bundled_raw_flag", raw_string.clone())
        .expect("bool annotation must not validate raw values");
    assert_eq!(raw_flag.value().identity(), raw_string.identity());
    let raw_integer = NativeConfigValue::from(BigInt::from(-17_i8));
    bundled_config
        .update("bundled_legacy_flag_metadata", raw_integer.clone())
        .unwrap();
    assert_legacy_identity(&raw_integer);
    bundled_config
        .update("bundled_raw_flag", raw_integer.clone())
        .unwrap();
    assert_eq!(raw_flag.value().identity(), raw_integer.identity());
    let raw_none = NativeConfigValue::none();
    bundled_config
        .update("bundled_legacy_flag_metadata", raw_none.clone())
        .unwrap();
    assert_legacy_identity(&raw_none);
    bundled_config
        .update("bundled_raw_flag", raw_none.clone())
        .unwrap();
    assert_eq!(raw_flag.value().identity(), raw_none.identity());
    assert_eq!(
        raw_hook_ids.lock().unwrap().as_slice(),
        &[
            NativeConfigValue::from(true).identity() as usize,
            raw_string.identity() as usize,
            raw_integer.identity() as usize,
            raw_none.identity() as usize,
        ]
    );
    assert!(
        bundled_config
            .values()
            .unwrap()
            .iter()
            .any(|(name, value)| name == "bundled_raw_flag"
                && value.identity() == raw_none.identity())
    );
    let hook_calls = Arc::new(AtomicUsize::new(0));
    let hook_calls_in_hook = Arc::clone(&hook_calls);
    bool_flag_with_hook(
        &bundled_config,
        "bundled_duplicate_flag",
        true,
        move |_value: Arc<NativeConfigValue>| {
            hook_calls_in_hook.fetch_add(1, Ordering::SeqCst);
            Ok(())
        },
        Vec::<String>::new(),
        HashMap::<String, String>::new(),
    )
    .unwrap();
    let hook_calls_in_second = Arc::clone(&hook_calls);
    let duplicate = bool_flag_with_hook(
        &bundled_config,
        "bundled_duplicate_flag",
        false,
        move |_value: Arc<NativeConfigValue>| {
            hook_calls_in_second.fetch_add(1, Ordering::SeqCst);
            Ok(())
        },
        Vec::<String>::new(),
        HashMap::<String, String>::new(),
    )
    .err()
    .expect("duplicate flag should fail after its initial hook");
    assert!(matches!(duplicate, ConfigError::DuplicateOption(_)));
    assert_eq!(hook_calls.load(Ordering::SeqCst), 2);
    assert_eq!(
        bundled_config
            .option_type("bundled_legacy_flag_metadata")
            .unwrap(),
        "bool"
    );
    assert_eq!(
        bundled_config
            .option_help("bundled_legacy_flag_metadata")
            .unwrap(),
        ""
    );
    assert_eq!(
        bundled_config
            .option_extra_description("bundled_legacy_flag_metadata")
            .unwrap(),
        ""
    );
    let meta_args = bundled_config
        .option_meta_args("bundled_legacy_flag_metadata")
        .unwrap();
    assert_eq!(
        meta_args.downcast_ref::<Vec<String>>().unwrap(),
        &["legacy flag help".to_owned()]
    );
    let meta_kwargs = bundled_config
        .option_meta_kwargs("bundled_legacy_flag_metadata")
        .unwrap();
    assert_eq!(
        meta_kwargs
            .downcast_ref::<HashMap<String, String>>()
            .unwrap()
            .get("extra")
            .unwrap(),
        "legacy extra"
    );
    let legacy_int = int_flag(
        &bundled_config,
        "bundled_legacy_int_flag",
        BigInt::from(17_u8),
        Vec::<String>::new(),
        HashMap::<String, String>::new(),
    )
    .unwrap();
    let legacy_float = float_flag(
        &bundled_config,
        "bundled_legacy_float_flag",
        1.25_f64,
        Vec::<String>::new(),
        HashMap::<String, String>::new(),
    )
    .unwrap();
    let legacy_string = string_flag(
        &bundled_config,
        "bundled_legacy_string_flag",
        String::from("stable"),
        Vec::<String>::new(),
        HashMap::<String, String>::new(),
    )
    .unwrap();
    let legacy_enum = enum_flag(
        &bundled_config,
        "bundled_legacy_enum_flag",
        String::from("strict"),
        Vec::<String>::new(),
        HashMap::<String, String>::new(),
    )
    .unwrap();
    assert_eq!(
        BigInt::try_from((*legacy_int.value()).clone()).unwrap(),
        BigInt::from(17_u8)
    );
    assert_eq!(
        f64::try_from((*legacy_float.value()).clone()).unwrap(),
        1.25
    );
    assert_eq!(
        String::try_from((*legacy_string.value()).clone()).unwrap(),
        "stable"
    );
    assert_eq!(
        String::try_from((*legacy_enum.value()).clone()).unwrap(),
        "strict"
    );
    let bundled_string = string_state(
        &bundled_config,
        "Bundled_String_Factory",
        "fallback".to_owned(),
        "bundled string",
        |name| {
            assert_eq!(name, "BUNDLED_STRING_FACTORY");
            Some("from-env".to_owned())
        },
        StringStateOptions::default(),
    )
    .expect("bundled string factory should use the ABI");
    assert_eq!(
        bundled_string.value().unwrap().source_string_input(),
        SourceStringInput::ExactString("from-env")
    );
    let native_bool_default = NativeConfigValue::from(true);
    let native_bool_state = int_state(
        &bundled_config,
        "bundled_bool_int_default",
        native_bool_default.clone(),
        "bundled bool int default",
        |_| None,
        IntStateOptions::default(),
    )
    .expect("bool is a valid source int default");
    assert_eq!(
        native_bool_state.value().unwrap().identity(),
        native_bool_default.identity()
    );
    let native_int_enum_default = NativeConfigValue::from(ExplicitX64Mode::Allow);
    let native_int_enum_state = int_state(
        &bundled_config,
        "bundled_int_enum_default",
        native_int_enum_default.clone(),
        "bundled int enum default",
        |_| None,
        IntStateOptions::default(),
    )
    .expect("IntEnum is a valid source int default");
    assert_eq!(
        native_int_enum_state.value().unwrap().identity(),
        native_int_enum_default.identity()
    );
    let native_promotion_default = NativeConfigValue::from(NumpyDtypePromotion::Strict);
    let native_string_subclass_state = string_state(
        &bundled_config,
        "bundled_string_subclass_default",
        native_promotion_default.clone(),
        "bundled string subclass default",
        |_| None,
        StringStateOptions::default(),
    )
    .expect("StrEnum is a valid source string default");
    assert_eq!(
        native_string_subclass_state.value().unwrap().identity(),
        native_promotion_default.identity()
    );
    let native_enum_subclass_state = enum_state(
        &bundled_config,
        "bundled_enum_subclass_default",
        Arc::new(NativeEnumOptions {
            values: vec!["standard".to_owned(), "strict".to_owned()],
            display: "['standard', 'strict']".to_owned(),
        }),
        native_promotion_default.clone(),
        "bundled enum subclass default",
        |_| None,
        EnumStateOptions::default(),
    )
    .expect("StrEnum is a valid source enum default");
    assert_eq!(
        native_enum_subclass_state.value().unwrap().identity(),
        native_promotion_default.identity()
    );
    let bundled_update = NativeConfigValue::string("updated");
    bundled_string
        .set(bundled_update.clone())
        .expect("bundled string update should preserve identity");
    assert_eq!(
        bundled_string.value().unwrap().identity(),
        bundled_update.identity()
    );
    let bundled_optional = optional_string_state(
        &bundled_config,
        "Bundled_Optional_String_Factory",
        None,
        "bundled optional string",
        |name| {
            assert_eq!(name, "BUNDLED_OPTIONAL_STRING_FACTORY");
            None
        },
        StringStateOptions::default(),
    )
    .expect("bundled optional string factory should use the ABI");
    let bundled_none = bundled_optional.value().unwrap();
    assert!(bundled_provider.is_none(&bundled_none));
    assert_eq!(
        bundled_none.identity(),
        NativeConfigValue::none().identity()
    );
    let optional_promotion_default = NativeConfigValue::from(NumpyDtypePromotion::Strict);
    let optional_string_subclass = optional_string_state_value(
        &bundled_config,
        "bundled_optional_string_subclass_default",
        optional_promotion_default.clone(),
        "bundled optional string subclass default",
        |_| None,
        StringStateOptions::default(),
    )
    .expect("optional StrEnum is a valid source string default");
    assert_eq!(
        optional_string_subclass.value().unwrap().identity(),
        optional_promotion_default.identity()
    );
    let optional_enum_subclass = optional_enum_state_value(
        &bundled_config,
        "bundled_optional_enum_subclass_default",
        Arc::new(NativeEnumOptions {
            values: vec!["standard".to_owned(), "strict".to_owned()],
            display: "['standard', 'strict']".to_owned(),
        }),
        optional_promotion_default.clone(),
        "bundled optional enum subclass default",
        |_| None,
        OptionalEnumStateOptions::default(),
    )
    .expect("optional StrEnum is a valid source enum default");
    assert_eq!(
        optional_enum_subclass.value().unwrap().identity(),
        optional_promotion_default.identity()
    );
    let invalid_optional_string = optional_string_state_value(
        &bundled_config,
        "bundled_invalid_optional_string_default",
        NativeConfigValue::from(BigInt::from(7_u8)),
        "bundled invalid optional string default",
        |_| panic!("invalid default must fail before environment lookup"),
        StringStateOptions::default(),
    )
    .err()
    .expect("invalid optional string default should be rejected");
    assert_eq!(
        invalid_optional_string.source_class(),
        Some(SourceErrorClass::ValueError)
    );
    let invalid_optional_enum = optional_enum_state_value(
        &bundled_config,
        "bundled_invalid_optional_enum_default",
        Arc::new(NativeEnumOptions {
            values: vec!["standard".to_owned(), "strict".to_owned()],
            display: "['standard', 'strict']".to_owned(),
        }),
        NativeConfigValue::from(BigInt::from(7_u8)),
        "bundled invalid optional enum default",
        |_| panic!("invalid default must fail before environment lookup"),
        OptionalEnumStateOptions::default(),
    )
    .err()
    .expect("invalid optional enum default should be rejected");
    assert_eq!(
        invalid_optional_enum.source_class(),
        Some(SourceErrorClass::ValueError)
    );
    let bundled_optional_update = NativeConfigValue::string("optional-updated");
    bundled_optional
        .set(bundled_optional_update.clone())
        .expect("bundled optional string update should preserve identity");
    assert_eq!(
        bundled_optional.value().unwrap().identity(),
        bundled_optional_update.identity()
    );
    let bundled_int = int_state(
        &bundled_config,
        "bundled_int_factory",
        BigInt::from(7_u8),
        "bundled int",
        |_| Some("1_000".to_owned()),
        IntStateOptions::default(),
    )
    .expect("bundled int factory should use the ABI");
    assert_eq!(
        BigInt::try_from(bundled_int.value().unwrap()).unwrap(),
        BigInt::from(1_000_u16)
    );
    let bundled_float = float_state(
        &bundled_config,
        "bundled_float_factory",
        2.5,
        "bundled float",
        |_| Some("1.25".to_owned()),
        FloatStateOptions::default(),
    )
    .expect("bundled float factory should use the ABI");
    assert_eq!(f64::try_from(bundled_float.value().unwrap()).unwrap(), 1.25);
    let bundled_enum = enum_state_values(
        &bundled_config,
        "bundled_enum_factory",
        vec!["standard".to_owned(), "strict".to_owned()],
        "standard".to_owned(),
        "bundled enum",
        |_| Some("strict".to_owned()),
        EnumStateOptions::default(),
    )
    .expect("bundled enum factory should use the ABI");
    assert_eq!(
        bundled_enum.value().unwrap().source_string_input(),
        SourceStringInput::ExactString("strict")
    );
    let bundled_optional_enum = optional_enum_state_values(
        &bundled_config,
        "bundled_optional_enum_factory",
        vec!["standard".to_owned(), "strict".to_owned()],
        None,
        "bundled optional enum",
        |_| None,
        OptionalEnumStateOptions::default(),
    )
    .expect("bundled optional enum factory should use the ABI");
    assert!(bundled_provider.is_none(&bundled_optional_enum.value().unwrap()));
    let bundled_enum_class = enum_class_state(
        &bundled_config,
        "bundled_enum_class_factory",
        ExplicitX64Mode::Warn,
        "bundled enum class",
        |_| Some("allow".to_owned()),
        EnumClassStateOptions::default(),
    )
    .expect("bundled enum class factory should use the ABI");
    assert_eq!(
        ExplicitX64Mode::try_from(bundled_enum_class.value().unwrap()).unwrap(),
        ExplicitX64Mode::Allow
    );
    let config = Config::new(Arc::clone(&provider));

    let macro_name_calls = Arc::new(AtomicUsize::new(0));
    let macro_default_calls = Arc::new(AtomicUsize::new(0));
    let macro_name_calls_in_arg = Arc::clone(&macro_name_calls);
    let macro_default_calls_in_arg = Arc::clone(&macro_default_calls);
    let macro_flag = jax::macros::_src::config::bool_flag!(
        &config,
        {
            macro_name_calls_in_arg.fetch_add(1, Ordering::SeqCst);
            "native_macro_bool_flag".to_owned()
        },
        {
            macro_default_calls_in_arg.fetch_add(1, Ordering::SeqCst);
            NativeConfigValue::from(true)
        },
        Vec::<String>::new(),
        HashMap::<String, String>::new(),
    )
    .expect("bool flag macro should register through the native provider");
    assert_eq!(macro_name_calls.load(Ordering::SeqCst), 1);
    assert_eq!(macro_default_calls.load(Ordering::SeqCst), 1);
    let macro_value = NativeConfigValue::string("macro raw value");
    config
        .update("native_macro_bool_flag", macro_value.clone())
        .unwrap();
    assert_eq!(macro_flag.value().identity(), macro_value.identity());
    assert_eq!(
        config.read("native_macro_bool_flag").unwrap().identity(),
        macro_value.identity()
    );

    let macro_hook_calls = Arc::new(AtomicUsize::new(0));
    let macro_hook_calls_in_hook = Arc::clone(&macro_hook_calls);
    let macro_hook_flag = jax::macros::_src::config::bool_flag_with_hook!(
        &config,
        "native_macro_bool_hook_flag",
        NativeConfigValue::from(false),
        move |value: Arc<NativeConfigValue>| {
            assert!(!value.identity().is_null());
            macro_hook_calls_in_hook.fetch_add(1, Ordering::SeqCst);
            Ok(())
        },
        Vec::<String>::new(),
        HashMap::<String, String>::new(),
    )
    .expect("bool flag hook macro should register through the native provider");
    let macro_hook_value = NativeConfigValue::none();
    config
        .update("native_macro_bool_hook_flag", macro_hook_value.clone())
        .unwrap();
    assert_eq!(macro_hook_calls.load(Ordering::SeqCst), 2);
    assert_eq!(
        macro_hook_flag.value().identity(),
        macro_hook_value.identity()
    );

    let initial = register_initial_states_from(&config, |_| None).expect("register initial states");
    assert!(!initial.enable_x64.typed_value::<bool>().unwrap());
    assert_eq!(
        initial
            .explicit_x64_dtypes
            .typed_value::<ExplicitX64Mode>()
            .unwrap(),
        ExplicitX64Mode::Warn
    );
    assert_eq!(
        initial
            .numpy_dtype_promotion
            .typed_value::<NumpyDtypePromotion>()
            .unwrap(),
        NumpyDtypePromotion::Standard
    );

    let bool_factory = bool_state(
        &config,
        "native_bool_factory",
        false,
        "native bool factory",
        |_| None,
        BoolStateOptions::default(),
    )
    .expect("native bool factory should register through the ABI");
    assert!(!bool_factory.typed_value::<bool>().unwrap());
    let optional_bool_factory = optional_bool_state(
        &config,
        "native_optional_bool_factory",
        None,
        "native optional bool factory",
        |_| panic!("None optional default must not consult the environment"),
        BoolStateOptions::default(),
    )
    .expect("native optional bool factory should register through the ABI");
    let optional_none = optional_bool_factory.value().unwrap();
    assert!(provider.is_none(&optional_none));
    assert_eq!(
        optional_none.identity(),
        NativeConfigValue::none().identity()
    );
    optional_bool_factory
        .set(NativeConfigValue::none())
        .expect("optional None update should preserve the native None");
    optional_bool_factory
        .set(NativeConfigValue::string("truthy"))
        .expect("optional string update should use source truthiness");
    assert!(optional_bool_factory.typed_value::<bool>().unwrap());

    let default = NativeConfigValue::string("default");
    let default_id = default.identity();
    let state = config
        .register_state(
            "native_config_state",
            default.clone(),
            StateOptions {
                metadata: ConfigMetadata {
                    include_in_jit_key: true,
                    include_in_trace_context: true,
                    include_in_jaxpr_eqn_ctx: true,
                },
                ..Default::default()
            },
        )
        .expect("register native config state");

    assert_eq!(state.name(), "native_config_state");
    assert_eq!(
        config.read("native_config_state").unwrap().identity(),
        default_id
    );
    assert_eq!(state.get_global().unwrap().identity(), default_id);
    assert_eq!(state.get_global().unwrap().clone().identity(), default_id);
    assert!(matches!(state.get_local().unwrap(), NativeSlot::Unset));

    let jit_names = config.jit_config_names().unwrap();
    let trace_names = config.trace_context_names().unwrap();
    let eqn_names = config.jaxpr_eqn_ctx_names().unwrap();
    assert_eq!(
        jit_names,
        vec![
            "jax_explicit_x64_dtypes",
            "jax_numpy_dtype_promotion",
            "jax_enable_x64",
            "native_config_state",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect::<Vec<_>>()
    );
    assert_eq!(trace_names, jit_names);
    assert_eq!(eqn_names, vec!["native_config_state"]);
    assert_eq!(
        config.jit_configs().unwrap().last().unwrap().identity(),
        default_id
    );
    assert_eq!(
        config.trace_context().unwrap().last().unwrap().identity(),
        default_id
    );
    assert_eq!(
        config.jaxpr_eqn_ctx_vals().unwrap()[0].identity(),
        default_id
    );

    let none = NativeConfigValue::none();
    assert!(provider.is_none(&none));
    state
        .set_local(NativeSlot::Value(none.clone()))
        .expect("set explicit None local value");
    match state.get_local().unwrap() {
        NativeSlot::Value(value) => assert_eq!(value.identity(), none.identity()),
        NativeSlot::Unset => panic!("None value must not become Unset"),
    }
    state
        .set_local(NativeSlot::Value(default.clone()))
        .expect("set local default");
    let replacement = NativeConfigValue::string("replacement");
    let previous = state
        .swap_local(NativeSlot::Value(replacement.clone()))
        .expect("swap local value");
    match previous {
        NativeSlot::Value(value) => assert_eq!(value.identity(), default_id),
        NativeSlot::Unset => panic!("swap should return the previous value"),
    }
    assert_eq!(
        state.get_local().unwrap().value_identity(),
        replacement.identity()
    );
    assert_eq!(
        state
            .swap_local(NativeSlot::Unset)
            .unwrap()
            .value_identity(),
        replacement.identity()
    );
    assert!(matches!(state.get_local().unwrap(), NativeSlot::Unset));

    let updated = NativeConfigValue::string("updated");
    let updated_id = updated.identity();
    config
        .update("native_config_state", updated.clone())
        .expect("update native config state");
    assert_eq!(state.value().unwrap().identity(), updated_id);

    assert_arity_error(
        config
            .set_local_jaxpr_eqn_ctx(&[])
            .expect_err("wrong jaxpr context arity should fail"),
        "Invalid tuple size for set_local_jaxpr_eqn_ctx",
    );
    assert_arity_error(
        match config.swap_local_jaxpr_eqn_ctx(&[]) {
            Err(error) => error,
            Ok(_) => panic!("wrong jaxpr context swap arity should fail"),
        },
        "Invalid tuple size for swap_local_jaxpr_eqn_ctx",
    );

    let thread_id = provider
        .register(
            "native_thread_state",
            NativeConfigValue::from(false),
            ConfigMetadata::default(),
        )
        .expect("register thread state");
    let global = NativeConfigValue::string("thread-global");
    let global_id = global.identity() as usize;
    provider
        .set_global(thread_id, global.clone())
        .expect("set thread-state global value");
    let thread_provider = Arc::clone(&provider);
    std::thread::spawn(move || {
        assert!(matches!(
            thread_provider.get_local(thread_id).unwrap(),
            NativeSlot::Unset
        ));
        assert_eq!(
            thread_provider.get(thread_id).unwrap().identity() as usize,
            global_id
        );
        let local = NativeConfigValue::string("thread-local");
        let local_id = local.identity() as usize;
        thread_provider
            .set_local(thread_id, NativeSlot::Value(local))
            .expect("set thread-local value");
        assert_eq!(
            thread_provider.get(thread_id).unwrap().identity() as usize,
            local_id
        );
    })
    .join()
    .expect("thread scenario must complete");
    assert!(matches!(
        provider.get_local(thread_id).unwrap(),
        NativeSlot::Unset
    ));
    assert_eq!(
        provider.get(thread_id).unwrap().identity() as usize,
        global_id
    );

    let invalid_bool: Result<bool, _> = NativeConfigValue::none().try_into();
    assert!(invalid_bool.is_err());
    let invalid_enum: Result<ExplicitX64Mode, _> = NativeConfigValue::string("invalid").try_into();
    assert!(invalid_enum.is_err());

    let huge = (BigInt::from(1_u8) << 400_usize) + 7_u8;
    let negative = -huge.clone();
    for integer in [BigInt::from(0_u8), huge.clone(), negative.clone()] {
        let value = NativeConfigValue::from(integer.clone());
        assert_eq!(value.source_numeric_input(), SourceNumericInput::Integer);
        assert_eq!(BigInt::try_from(value.clone()).unwrap(), integer);
        assert_eq!(
            int_state_parser::<ConfigNativeProvider>(value.clone())
                .unwrap()
                .identity(),
            value.identity()
        );
        assert_eq!(
            float_state_parser::<ConfigNativeProvider>(value.clone())
                .unwrap()
                .identity(),
            value.identity()
        );
        let macro_value = jax::macros::_src::config::int_state_parser!(
            ConfigNativeProvider;
            value.clone()
        )
        .unwrap();
        assert_eq!(macro_value.identity(), value.identity());
    }
    let validated = NativeConfigValue::from(huge.clone());
    let mut validator_called = false;
    let validated_result =
        int_state_parser_with_validator::<ConfigNativeProvider, _>(validated.clone(), |value| {
            validator_called = true;
            assert_eq!(value.identity(), validated.identity());
            Ok(())
        })
        .unwrap();
    assert!(validator_called);
    assert_eq!(validated_result.identity(), validated.identity());
    assert_eq!(
        validated.source_numeric_diagnostic().unwrap().repr,
        huge.to_string()
    );
    let bigint_id = provider
        .register(
            "native_bigint",
            validated.clone(),
            ConfigMetadata::default(),
        )
        .expect("register BigInt value");
    let roundtrip = provider.get(bigint_id).expect("read BigInt value");
    assert_eq!(roundtrip.identity(), validated.identity());
    assert_eq!(BigInt::try_from(roundtrip).unwrap(), huge);
    let int_error = int_state_parser::<ConfigNativeProvider>(NativeConfigValue::string("text"))
        .expect_err("string is not an int config value");
    assert_eq!(
        int_error.message,
        "new int config value must be None or of type int, got text of type <class 'str'>"
    );
    let float_error = float_state_parser::<ConfigNativeProvider>(NativeConfigValue::string("text"))
        .expect_err("string is not a float config value");
    assert_eq!(
        float_error.message,
        "new float config value must be None or of type float, got text of type <class 'str'>"
    );

    let digits_4300 = BigInt::from(10_u8).pow(4299_u32);
    let digits_4301 = BigInt::from(10_u8).pow(4300_u32);
    for integer in [digits_4300.clone(), -digits_4300.clone()] {
        let value = NativeConfigValue::from(integer);
        assert!(value.source_numeric_diagnostic().is_ok());
    }
    let digit_limit_message = "Exceeds the limit (4300 digits) for integer string conversion; use sys.set_int_max_str_digits() to increase the limit";
    for integer in [digits_4301.clone(), -digits_4301.clone()] {
        let value = NativeConfigValue::from(integer);
        let diagnostic = value
            .source_numeric_diagnostic()
            .expect_err("4301-digit integer diagnostic must be bounded");
        assert_eq!(
            diagnostic.source_class(),
            Some(SourceErrorClass::ValueError)
        );
        assert_eq!(diagnostic.message, digit_limit_message);
        let accepted_int = int_state_parser::<ConfigNativeProvider>(value.clone())
            .expect("numeric int parser must not stringify accepted values");
        assert_eq!(accepted_int.identity(), value.identity());
        let string_error = string_state_parser::<ConfigNativeProvider>(value.clone())
            .expect_err("oversized integer is not a string");
        assert_eq!(
            string_error.source_class(),
            Some(SourceErrorClass::ValueError)
        );
        assert!(std::error::Error::source(&string_error).is_none());
        assert_eq!(string_error.message, digit_limit_message);
        let enum_error = enum_state_parser::<ConfigNativeProvider, ExplicitX64Mode>(value)
            .expect_err("oversized integer is not an enum");
        assert_eq!(
            enum_error.source_class(),
            Some(SourceErrorClass::ValueError)
        );
        assert!(std::error::Error::source(&enum_error).is_none());
        assert_eq!(enum_error.message, digit_limit_message);
    }

    let floats = [1.25_f64, -0.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
    for float in floats {
        let value = NativeConfigValue::from(float);
        assert_eq!(value.source_numeric_input(), SourceNumericInput::Float);
        assert_eq!(
            f64::try_from(value.clone()).unwrap().to_bits(),
            float.to_bits()
        );
        assert_eq!(
            float_state_parser::<ConfigNativeProvider>(value.clone())
                .unwrap()
                .identity(),
            value.identity()
        );
    }
    let float_default = NativeConfigValue::from(-0.0_f64);
    let float_id = provider
        .register(
            "native_float",
            float_default.clone(),
            ConfigMetadata::default(),
        )
        .expect("register float value");
    let float_roundtrip = provider.get(float_id).expect("read float value");
    assert_eq!(float_roundtrip.identity(), float_default.identity());
    assert_eq!(
        f64::try_from(float_roundtrip).unwrap().to_bits(),
        (-0.0_f64).to_bits()
    );
    assert!(!parse_bool_value(&NativeConfigValue::from(0.0_f64)).unwrap());
    assert!(!parse_bool_value(&NativeConfigValue::from(-0.0_f64)).unwrap());
    assert!(parse_bool_value(&NativeConfigValue::from(f64::NAN)).unwrap());
    assert!(parse_bool_value(&NativeConfigValue::from(f64::INFINITY)).unwrap());
    let tie = NativeConfigValue::from(2_f64.powi(50) + 0.25);
    assert_eq!(
        tie.source_numeric_diagnostic().unwrap().repr,
        "1125899906842624.2"
    );
    let float_int_error =
        int_state_parser::<ConfigNativeProvider>(NativeConfigValue::from(1.25_f64))
            .expect_err("float is not an int config value");
    assert_eq!(
        float_int_error.message,
        "new int config value must be None or of type int, got 1.25 of type <class 'float'>"
    );
    let float_string_error =
        string_state_parser::<ConfigNativeProvider>(NativeConfigValue::from(1.25_f64))
            .expect_err("float is not a string config value");
    assert_eq!(
        float_string_error.source_class(),
        Some(SourceErrorClass::TypeError)
    );
    assert_eq!(
        float_string_error.message,
        "new string config value must be of type str, got 1.25 of type <class 'float'>."
    );
    let inf_optional_string_error = optional_string_state_parser::<ConfigNativeProvider>(
        NativeConfigValue::from(f64::INFINITY),
    )
    .expect_err("inf is not an optional string config value");
    assert_eq!(
        inf_optional_string_error.message,
        "new string config value must be None or of type str, got inf of type <class 'float'>."
    );
    let float_enum_error = enum_state_parser::<ConfigNativeProvider, ExplicitX64Mode>(
        NativeConfigValue::from(1.25_f64),
    )
    .expect_err("float is not an ExplicitX64Mode");
    assert_eq!(
        float_enum_error.source_class(),
        Some(SourceErrorClass::TypeError)
    );
    assert_eq!(
        float_enum_error.message,
        "new enum value must be an instance of <enum 'ExplicitX64Mode'>, got 1.25 of type <class 'float'>."
    );

    let text = NativeConfigValue::string("native");
    assert_eq!(
        text.source_string_input(),
        SourceStringInput::ExactString("native")
    );
    assert_eq!(
        string_state_parser::<ConfigNativeProvider>(text.clone())
            .unwrap()
            .identity(),
        text.identity()
    );
    assert_eq!(
        optional_string_state_parser::<ConfigNativeProvider>(text.clone())
            .unwrap()
            .identity(),
        text.identity()
    );
    let none_string_error = string_state_parser::<ConfigNativeProvider>(NativeConfigValue::none())
        .expect_err("None is rejected by the required string parser");
    assert_eq!(
        none_string_error.source_class(),
        Some(SourceErrorClass::TypeError)
    );
    assert_eq!(
        none_string_error.message,
        "new string config value must be of type str, got None of type <class 'NoneType'>."
    );
    let none_string = NativeConfigValue::none();
    assert_eq!(
        optional_string_state_parser::<ConfigNativeProvider>(none_string.clone())
            .unwrap()
            .identity(),
        none_string.identity()
    );
    let promotion_string = NativeConfigValue::from(NumpyDtypePromotion::Standard);
    assert_eq!(
        promotion_string.source_string_input(),
        SourceStringInput::StringSubclass("standard")
    );
    assert_eq!(
        string_state_parser::<ConfigNativeProvider>(promotion_string.clone())
            .unwrap()
            .identity(),
        promotion_string.identity()
    );
    let native_options = NativeEnumOptions {
        values: vec!["native".to_owned()],
        display: "['native']".to_owned(),
    };
    let empty_tuple = NativeConfigValue::empty_tuple();
    assert_eq!(
        empty_tuple.identity(),
        NativeConfigValue::empty_tuple().identity()
    );
    assert!(!parse_bool_value(&empty_tuple).unwrap());
    assert!(
        RustTreeTuple::try_from(empty_tuple.clone())
            .unwrap()
            .0
            .is_empty()
    );
    assert_eq!(empty_tuple.source_numeric_diagnostic().unwrap().repr, "()");
    let empty_tuple_id = provider
        .register(
            "native_empty_tuple",
            empty_tuple.clone(),
            ConfigMetadata::default(),
        )
        .expect("register empty tuple value");
    let empty_tuple_roundtrip = provider
        .get(empty_tuple_id)
        .expect("read empty tuple value");
    assert_eq!(empty_tuple_roundtrip.identity(), empty_tuple.identity());
    assert!(
        RustTreeTuple::try_from(empty_tuple_roundtrip)
            .unwrap()
            .0
            .is_empty()
    );
    let nested_tuple = RustTreeTuple(vec![Arc::new(RustTreeNone)]);
    let tuple = RustTreeTuple(vec![
        Arc::new(BigInt::from(7_u8)),
        Arc::new("leaf".to_owned()),
        Arc::new(nested_tuple.clone()),
    ]);
    let tuple_value = NativeConfigValue::from(tuple.clone());
    assert!(parse_bool_value(&tuple_value).unwrap());
    assert_eq!(
        tuple_value.source_numeric_diagnostic().unwrap().repr,
        "(7, 'leaf', (None,))"
    );
    let tuple_roundtrip = RustTreeTuple::try_from(tuple_value.clone()).unwrap();
    assert_eq!(tuple_roundtrip.0.len(), 3);
    assert!(Arc::ptr_eq(&tuple.0[0], &tuple_roundtrip.0[0]));
    assert!(Arc::ptr_eq(&tuple.0[1], &tuple_roundtrip.0[1]));
    assert!(Arc::ptr_eq(&tuple.0[2], &tuple_roundtrip.0[2]));
    let tuple_id = provider
        .register(
            "native_nonempty_tuple",
            tuple_value.clone(),
            ConfigMetadata::default(),
        )
        .expect("register nonempty tuple value");
    let tuple_abi_roundtrip = provider.get(tuple_id).expect("read nonempty tuple value");
    assert_eq!(tuple_abi_roundtrip.identity(), tuple_value.identity());
    let tuple_abi_elements = RustTreeTuple::try_from(tuple_abi_roundtrip).unwrap();
    assert!(Arc::ptr_eq(&tuple.0[0], &tuple_abi_elements.0[0]));
    assert!(Arc::ptr_eq(&tuple.0[1], &tuple_abi_elements.0[1]));
    assert!(Arc::ptr_eq(&tuple.0[2], &tuple_abi_elements.0[2]));
    let enum_tuple = NativeConfigValue::from(RustTreeTuple(vec![
        Arc::new(ExplicitX64Mode::Warn),
        Arc::new(NumpyDtypePromotion::Standard),
    ]));
    assert_eq!(
        enum_tuple.source_numeric_diagnostic().unwrap().repr,
        "(<ExplicitX64Mode.WARN: 1>, <NumpyDtypePromotion.STANDARD: 'standard'>)"
    );
    let unit_tuple = NativeConfigValue::from(RustTreeTuple(vec![Arc::new(())]));
    assert_eq!(
        unit_tuple.source_numeric_diagnostic().unwrap().repr,
        "(None,)"
    );
    let tuple_string_error = string_state_parser::<ConfigNativeProvider>(tuple_value.clone())
        .expect_err("tuple is not a string config value");
    assert_eq!(
        tuple_string_error.message,
        "new string config value must be of type str, got (7, 'leaf', (None,)) of type <class 'tuple'>."
    );
    let opaque_tuple = NativeConfigValue::from(RustTreeTuple(vec![Arc::new(OpaqueTupleElement)]));
    assert!(parse_bool_value(&opaque_tuple).unwrap());
    let opaque_error = opaque_tuple
        .source_numeric_diagnostic()
        .expect_err("opaque tuple repr must remain an explicit protocol boundary");
    assert_eq!(
        opaque_error.source_class(),
        Some(SourceErrorClass::NotImplementedError)
    );
    let opaque_id = provider
        .register(
            "native_opaque_tuple",
            opaque_tuple.clone(),
            ConfigMetadata::default(),
        )
        .expect("register opaque tuple without eager repr");
    assert_eq!(
        provider.get(opaque_id).unwrap().identity(),
        opaque_tuple.identity()
    );
    let empty_tuple_int_error = int_state_parser::<ConfigNativeProvider>(empty_tuple.clone())
        .expect_err("empty tuple is not an int config value");
    assert_eq!(
        empty_tuple_int_error.message,
        "new int config value must be None or of type int, got () of type <class 'tuple'>"
    );
    let empty_tuple_string_error = string_state_parser::<ConfigNativeProvider>(empty_tuple.clone())
        .expect_err("empty tuple is not a string config value");
    assert_eq!(
        empty_tuple_string_error.message,
        "new string config value must be of type str, got () of type <class 'tuple'>."
    );
    let empty_tuple_enum_error =
        enum_string_state_parser::<ConfigNativeProvider, _>(empty_tuple, &native_options)
            .expect_err("empty tuple is not a string enum value");
    assert_eq!(
        empty_tuple_enum_error.message,
        "new enum value must be in ['native'], got () of type <class 'tuple'>."
    );
    assert_eq!(
        enum_string_state_parser::<ConfigNativeProvider, _>(text.clone(), &native_options)
            .unwrap()
            .identity(),
        text.identity()
    );
    let promotion_options = NativeEnumOptions {
        values: vec!["standard".to_owned()],
        display: "['standard']".to_owned(),
    };
    let promotion_error = enum_string_state_parser::<ConfigNativeProvider, _>(
        promotion_string.clone(),
        &promotion_options,
    )
    .expect_err("StrEnum subclasses are rejected by enum_state");
    assert_eq!(
        promotion_error.message,
        "new enum value must be in ['standard'], got standard of type <enum 'NumpyDtypePromotion'>."
    );
    let optional_none = NativeConfigValue::none();
    let optional_options = NativeEnumOptions {
        values: vec![],
        display: "options-display".to_owned(),
    };
    assert_eq!(
        optional_enum_string_state_parser::<ConfigNativeProvider, _>(
            optional_none.clone(),
            &optional_options,
        )
        .unwrap()
        .identity(),
        optional_none.identity()
    );
    let mut string_validator_called = false;
    let validator_options = NativeEnumOptions {
        values: vec!["native".to_owned()],
        display: "['native']".to_owned(),
    };
    assert_eq!(
        enum_string_state_parser_with_validator::<ConfigNativeProvider, _, _>(
            text.clone(),
            &validator_options,
            |_| {
                string_validator_called = true;
                Ok(())
            },
        )
        .unwrap()
        .identity(),
        text.identity()
    );
    assert!(string_validator_called);

    assert_eq!(
        NativeConfigValue::none().identity(),
        NativeConfigValue::none().identity()
    );
    assert_eq!(
        NativeConfigValue::from(false).identity(),
        NativeConfigValue::from(false).identity()
    );
    assert_eq!(
        NativeConfigValue::from(ExplicitX64Mode::Warn).identity(),
        NativeConfigValue::from(ExplicitX64Mode::Warn).identity()
    );
    assert_eq!(
        NativeConfigValue::from(NumpyDtypePromotion::Standard).identity(),
        NativeConfigValue::from(NumpyDtypePromotion::Standard).identity()
    );

    let mut validator_called = false;
    let parsed = enum_state_parser_with_validator::<ConfigNativeProvider, NumpyDtypePromotion, _>(
        NativeConfigValue::from(NumpyDtypePromotion::Standard),
        |_| {
            validator_called = true;
            Ok(())
        },
    )
    .expect("StrEnum input should parse as its source string");
    assert!(!validator_called);
    assert_eq!(
        parsed.identity(),
        NativeConfigValue::from(NumpyDtypePromotion::Standard).identity()
    );
    let explicit_from_promotion = enum_state_parser::<ConfigNativeProvider, ExplicitX64Mode>(
        NativeConfigValue::from(NumpyDtypePromotion::Standard),
    )
    .expect_err("a promotion StrEnum is invalid for ExplicitX64Mode");
    assert_eq!(
        explicit_from_promotion.message,
        "<NumpyDtypePromotion.STANDARD: 'standard'> is not a valid ExplicitX64Mode"
    );

    let (mesh_context_id, compute_context_id, metadata_context_id, pallas_context_id) = provider
        .register_context_managers()
        .expect("register pinned native context-manager defaults");
    let mesh_context = provider.get(mesh_context_id).unwrap();
    let compute_context = provider.get(compute_context_id).unwrap();
    let metadata_context = provider.get(metadata_context_id).unwrap();
    let pallas_context = provider.get(pallas_context_id).unwrap();
    assert_eq!(
        mesh_context.identity(),
        NativeConfigValue::empty_tuple().identity()
    );
    assert_eq!(
        compute_context.identity(),
        NativeConfigValue::none().identity()
    );
    assert_eq!(
        metadata_context.identity(),
        NativeConfigValue::none().identity()
    );
    assert_eq!(
        pallas_context.identity(),
        NativeConfigValue::none().identity()
    );
    let suffix = [
        "mesh_context_manager",
        "compute_on_context_manager",
        "xla_metadata_context_manager",
        "pallas_tpu_interpret_mode_context_manager",
    ];
    let mut jit_expected = vec![
        "jax_explicit_x64_dtypes",
        "jax_numpy_dtype_promotion",
        "jax_enable_x64",
        "native_config_state",
    ];
    jit_expected.extend(suffix.iter().copied());
    let jit_names = provider.jit_config_names().unwrap();
    assert_eq!(
        jit_names,
        jit_expected
            .iter()
            .map(|name| (*name).to_owned())
            .collect::<Vec<_>>()
    );
    assert_eq!(provider.trace_context_names().unwrap(), jit_names);
    let mut eqn_expected = vec!["native_config_state"];
    eqn_expected.push("compute_on_context_manager");
    assert_eq!(
        provider.jaxpr_eqn_ctx_names().unwrap(),
        eqn_expected
            .iter()
            .map(|name| (*name).to_owned())
            .collect::<Vec<_>>()
    );

    let user_default = NativeConfigValue::string("user-default");
    let user_config = make_user_context(Arc::clone(&provider), user_default.clone())
        .expect("native UserConfig should register through the C ABI");
    let user_alias = user_config.clone();
    assert_eq!(
        user_config.get_global().unwrap().identity(),
        user_default.identity()
    );
    let user_local = NativeConfigValue::string("user-local");
    let user_context = user_config.call(user_local.clone());
    user_context.enter().unwrap();
    assert_eq!(
        user_config.value().unwrap().identity(),
        user_local.identity()
    );
    let user_global = NativeConfigValue::string("user-global");
    user_alias.set_global(user_global.clone()).unwrap();
    assert_eq!(
        user_alias.get_global().unwrap().identity(),
        user_global.identity()
    );
    assert_eq!(
        user_config.value().unwrap().identity(),
        user_local.identity()
    );
    user_context.exit().unwrap();
    assert_eq!(
        user_config.value().unwrap().identity(),
        user_global.identity()
    );

    let surviving_state = state.clone();
    drop(config);
    drop(provider);
    assert_eq!(surviving_state.value().unwrap().identity(), updated_id);
}

trait SlotIdentity {
    fn value_identity(&self) -> *const jaxlib::config::JaxConfigValue;
}

impl SlotIdentity for NativeSlot<NativeConfigValue> {
    fn value_identity(&self) -> *const jaxlib::config::JaxConfigValue {
        match self {
            Self::Value(value) => value.identity(),
            Self::Unset => std::ptr::null(),
        }
    }
}

#[test]
fn all_flag_factory_macros_register_once_through_the_native_provider() {
    let provider = Arc::new(
        ConfigNativeProvider::open_bundled().expect("load the Cargo-built native config provider"),
    );
    let config = Config::new(Arc::clone(&provider));

    let name_calls = Arc::new(AtomicUsize::new(0));
    let default_calls = Arc::new(AtomicUsize::new(0));
    let name_calls_in_arg = Arc::clone(&name_calls);
    let default_calls_in_arg = Arc::clone(&default_calls);
    let int_macro = jax::macros::_src::config::int_flag!(
        &config,
        {
            name_calls_in_arg.fetch_add(1, Ordering::SeqCst);
            "native_macro_int_flag".to_owned()
        },
        {
            default_calls_in_arg.fetch_add(1, Ordering::SeqCst);
            BigInt::from(5_u8)
        },
        Vec::<String>::new(),
        HashMap::<String, String>::new(),
    )
    .expect("int flag macro registers");
    assert_eq!(name_calls.load(Ordering::SeqCst), 1);
    assert_eq!(default_calls.load(Ordering::SeqCst), 1);
    assert_eq!(
        BigInt::try_from((*int_macro.value()).clone()).unwrap(),
        BigInt::from(5_u8)
    );

    let float_macro = jax::macros::_src::config::float_flag!(
        &config,
        "native_macro_float_flag",
        2.5_f64,
        Vec::<String>::new(),
        HashMap::<String, String>::new(),
    )
    .expect("float flag macro registers");
    assert_eq!(f64::try_from((*float_macro.value()).clone()).unwrap(), 2.5);
    let string_macro = jax::macros::_src::config::string_flag!(
        &config,
        "native_macro_string_flag",
        String::from("stable"),
        Vec::<String>::new(),
        HashMap::<String, String>::new(),
    )
    .expect("string flag macro registers");
    assert_eq!(
        String::try_from((*string_macro.value()).clone()).unwrap(),
        "stable"
    );
    let enum_macro = jax::macros::_src::config::enum_flag!(
        &config,
        "native_macro_enum_flag",
        String::from("strict"),
        Vec::<String>::new(),
        HashMap::<String, String>::new(),
    )
    .expect("enum flag macro registers");
    assert_eq!(
        String::try_from((*enum_macro.value()).clone()).unwrap(),
        "strict"
    );

    // Raw updates preserve the provider-carried identity for every factory.
    for (name, value) in [
        (
            "native_macro_int_flag",
            NativeConfigValue::string("raw int"),
        ),
        (
            "native_macro_float_flag",
            NativeConfigValue::string("raw float"),
        ),
        (
            "native_macro_string_flag",
            NativeConfigValue::string("raw string"),
        ),
        (
            "native_macro_enum_flag",
            NativeConfigValue::string("raw enum"),
        ),
    ] {
        config.update(name, value.clone()).unwrap();
        assert_eq!(
            config.read(name).unwrap().identity(),
            value.identity(),
            "{name}"
        );
    }
}

#[test]
fn native_legacy_prng_key_state_roundtrips_as_singleton_enum_payload() {
    let provider = Arc::new(
        ConfigNativeProvider::open_bundled().expect("load the Cargo-built native config provider"),
    );
    let config = Config::new(Arc::clone(&provider));
    let states = register_prng_states_from(&config, |name| match name {
        "JAX_LEGACY_PRNG_KEY" => Some("warn".to_owned()),
        "JAX_ENABLE_CUSTOM_PRNG" => Some("true".to_owned()),
        "JAX_DEFAULT_PRNG_IMPL" => Some("rbg".to_owned()),
        "JAX_THREEFRY_PARTITIONABLE" => Some("false".to_owned()),
        "JAX_THREEFRY_GPU_KERNEL_LOWERING" => Some("true".to_owned()),
        "JAX_USE_DIRECT_LINEARIZE" => Some("false".to_owned()),
        "JAX_USE_SIMPLIFIED_JAXPR_CONSTANTS" => Some("false".to_owned()),
        "JAX_EMBEDDED_CONSTANTS_MAX_BYTES" => Some("2048".to_owned()),
        "JAX_REMOVE_SIZE_ONE_MESH_AXIS_FROM_TYPE" => Some("true".to_owned()),
        _ => None,
    })
    .expect("register PRNG config states");
    assert_eq!(
        states
            .legacy_prng_key
            .typed_value::<LegacyPrngKeyState>()
            .unwrap(),
        LegacyPrngKeyState::Warn
    );
    assert_eq!(
        states.legacy_prng_key.value().unwrap().identity(),
        NativeConfigValue::from(LegacyPrngKeyState::Warn).identity()
    );
    assert_eq!(
        NativeConfigValue::from(LegacyPrngKeyState::Allow).identity(),
        NativeConfigValue::from(LegacyPrngKeyState::Allow).identity()
    );
    assert!(states.enable_custom_prng.typed_value::<bool>().unwrap());
    assert_eq!(
        states.default_prng_impl.typed_value::<String>().unwrap(),
        "rbg"
    );
    assert!(!states.threefry_partitionable.typed_value::<bool>().unwrap());
    assert!(
        states
            .threefry_gpu_kernel_lowering
            .typed_value::<bool>()
            .unwrap()
    );
    assert!(!states.use_direct_linearize.typed_value::<bool>().unwrap());
    assert!(
        !states
            .use_simplified_jaxpr_constants
            .typed_value::<bool>()
            .unwrap()
    );
    assert_eq!(
        states
            .embedded_constants_max_bytes
            .typed_value::<BigInt>()
            .unwrap(),
        BigInt::from(2048_u16)
    );
    assert!(
        states
            .remove_size_one_mesh_axis_from_type
            .typed_value::<bool>()
            .unwrap()
    );
    assert_eq!(
        config
            .values()
            .unwrap()
            .into_iter()
            .map(|(name, _)| name)
            .collect::<Vec<_>>(),
        vec![
            "jax_legacy_prng_key",
            "jax_enable_custom_prng",
            "jax_default_prng_impl",
            "jax_threefry_partitionable",
            "jax_threefry_gpu_kernel_lowering",
            "jax_use_direct_linearize",
            "jax_use_simplified_jaxpr_constants",
            "jax_embedded_constants_max_bytes",
            "jax_remove_size_one_mesh_axis_from_type",
        ]
    );
    assert_eq!(
        config.jit_config_names().unwrap(),
        vec![
            "jax_threefry_partitionable",
            "jax_threefry_gpu_kernel_lowering",
            "jax_use_direct_linearize",
            "jax_use_simplified_jaxpr_constants",
            "jax_embedded_constants_max_bytes",
            "jax_remove_size_one_mesh_axis_from_type",
        ]
    );
    assert_eq!(
        config.trace_context_names().unwrap(),
        vec![
            "jax_threefry_partitionable",
            "jax_threefry_gpu_kernel_lowering",
            "jax_use_direct_linearize",
            "jax_use_simplified_jaxpr_constants",
            "jax_embedded_constants_max_bytes",
            "jax_remove_size_one_mesh_axis_from_type",
        ]
    );
    assert_eq!(
        config.jaxpr_eqn_ctx_names().unwrap(),
        vec![
            "jax_threefry_partitionable",
            "jax_remove_size_one_mesh_axis_from_type",
        ]
    );
}

#[test]
fn native_additional_states_preserve_source_order_environment_and_partial_registration() {
    let provider = Arc::new(
        ConfigNativeProvider::open(build_fixture_library())
            .expect("load the isolated native config provider"),
    );
    let config = Config::new(Arc::clone(&provider));
    let names = Arc::new(Mutex::new(Vec::<String>::new()));
    let names_in_lookup = Arc::clone(&names);
    let states = register_additional_states_from(&config, move |name| {
        names_in_lookup.lock().unwrap().push(name.to_owned());
        match name {
            "CHECK_VMA" => Some("true".to_owned()),
            "JAX_SOFTMAX_CUSTOM_JVP" => Some("false".to_owned()),
            "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS" => Some("2.5".to_owned()),
            "JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES" => Some("all".to_owned()),
            "JAX_TRACEBACK_IN_LOCATIONS_LIMIT" => Some("42".to_owned()),
            "JAX_SHARE_BINARY_BETWEEN_HOSTS_TIMEOUT_MS" => Some("900".to_owned()),
            _ => None,
        }
    })
    .expect("additional states should register");
    assert!(states.check_vma.typed_value::<bool>().unwrap());
    assert!(!states.softmax_custom_jvp.typed_value::<bool>().unwrap());
    assert_eq!(
        states
            .persistent_cache_min_compile_time_secs
            .typed_value::<f64>()
            .unwrap(),
        2.5
    );
    assert_eq!(
        states
            .persistent_cache_enable_xla_caches
            .typed_value::<String>()
            .unwrap(),
        "all"
    );
    assert_eq!(
        states
            .traceback_in_locations_limit
            .typed_value::<BigInt>()
            .unwrap(),
        BigInt::from(42)
    );
    assert_eq!(
        states
            .share_binary_between_hosts_timeout_ms
            .typed_value::<BigInt>()
            .unwrap(),
        BigInt::from(900)
    );
    let observed = names.lock().unwrap().clone();
    assert_eq!(observed.len(), 13);
    assert_eq!(
        observed,
        [
            "CHECK_VMA",
            "JAX_SOFTMAX_CUSTOM_JVP",
            "JAX_RAISE_PERSISTENT_CACHE_ERRORS",
            "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS",
            "JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES",
            "JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES",
            "JAX_COMPILATION_CACHE_INCLUDE_METADATA_IN_KEY",
            "JAX_HLO_SOURCE_FILE_CANONICALIZATION_REGEX",
            "JAX_SOURCE_URL_SCHEMA",
            "JAX_INCLUDE_FULL_TRACEBACKS_IN_LOCATIONS",
            "JAX_TRACEBACK_IN_LOCATIONS_LIMIT",
            "JAX_SHARE_BINARY_BETWEEN_HOSTS",
            "JAX_SHARE_BINARY_BETWEEN_HOSTS_TIMEOUT_MS",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect::<Vec<_>>()
    );
    assert!(
        config
            .jit_config_names()
            .unwrap()
            .contains(&"check_vma".to_owned())
    );
    assert!(
        config
            .trace_context_names()
            .unwrap()
            .contains(&"jax_hlo_source_file_canonicalization_regex".to_owned())
    );

    let partial_provider = Arc::new(
        ConfigNativeProvider::open(build_fixture_library())
            .expect("load the isolated native config provider"),
    );
    let partial = Config::new(Arc::clone(&partial_provider));
    let error = match register_additional_states_from(&partial, |name| {
        (name == "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS").then(|| "bad".to_owned())
    }) {
        Ok(_) => panic!("invalid environment value should fail"),
        Err(error) => error,
    };
    assert!(error.to_string().contains("Invalid value"));
    assert!(partial.read_current("check_vma").is_ok());
    assert!(partial.read_current("jax_softmax_custom_jvp").is_ok());
    assert!(
        partial
            .read("jax_persistent_cache_min_compile_time_secs")
            .is_err()
    );

    let macro_provider = Arc::new(
        ConfigNativeProvider::open(build_fixture_library())
            .expect("load the isolated native config provider"),
    );
    let macro_config = Config::new(macro_provider);
    let macro_states =
        jax::macros::_src::config::register_additional_states_from!(&macro_config, |_| None,)
            .unwrap();
    assert!(!macro_states.check_vma.typed_value::<bool>().unwrap());
}
#[test]
fn native_compilation_cache_states_preserve_order_defaults_and_partial_registration() {
    let provider = Arc::new(
        ConfigNativeProvider::open(build_fixture_library())
            .expect("load the isolated native config provider"),
    );
    let config = Config::new(Arc::clone(&provider));
    let observed = Arc::new(Mutex::new(Vec::<String>::new()));
    let observed_lookup = Arc::clone(&observed);
    let states = register_compilation_cache_states_from(&config, move |name| {
        observed_lookup.lock().unwrap().push(name.to_owned());
        match name {
            "JAX_ENABLE_PGLE" => Some("true".to_owned()),
            "JAX_PGLE_PROFILING_RUNS" => Some("7".to_owned()),
            "JAX_PGLE_AGGREGATION_PERCENTILE" => Some("80".to_owned()),
            "JAX_ENABLE_COMPILATION_CACHE" => Some("false".to_owned()),
            "JAX_COMPILATION_CACHE_DIR" => Some("/tmp/cache".to_owned()),
            "JAX_COMPILATION_CACHE_CHECK_CONTENTS" => Some("true".to_owned()),
            "JAX_COMPILATION_CACHE_EXPECT_PGLE" => Some("true".to_owned()),
            "JAX_COMPILATION_CACHE_MAX_SIZE" => Some("-5".to_owned()),
            "JAX_REMOVE_CUSTOM_PARTITIONING_PTR_FROM_CACHE_KEY" => Some("true".to_owned()),
            _ => None,
        }
    })
    .expect("compilation cache states should register");
    assert!(states.enable_pgle.typed_value::<bool>().unwrap());
    assert_eq!(
        states.pgle_profiling_runs.typed_value::<BigInt>().unwrap(),
        BigInt::from(7)
    );
    assert_eq!(
        states
            .pgle_aggregation_percentile
            .typed_value::<BigInt>()
            .unwrap(),
        BigInt::from(80)
    );
    assert!(
        !states
            .enable_compilation_cache
            .typed_value::<bool>()
            .unwrap()
    );
    assert_eq!(
        states
            .compilation_cache_dir
            .typed_value::<String>()
            .unwrap(),
        "/tmp/cache"
    );
    assert!(
        states
            .compilation_cache_check_contents
            .typed_value::<bool>()
            .unwrap()
    );
    assert!(
        states
            .compilation_cache_expect_pgle
            .typed_value::<bool>()
            .unwrap()
    );
    assert_eq!(
        states
            .compilation_cache_max_size
            .typed_value::<BigInt>()
            .unwrap(),
        BigInt::from(-5)
    );
    assert!(
        states
            .remove_custom_partitioning_ptr_from_cache_key
            .typed_value::<bool>()
            .unwrap()
    );
    assert_eq!(
        observed.lock().unwrap().clone(),
        [
            "JAX_ENABLE_PGLE",
            "JAX_PGLE_PROFILING_RUNS",
            "JAX_PGLE_AGGREGATION_PERCENTILE",
            "JAX_ENABLE_COMPILATION_CACHE",
            "JAX_COMPILATION_CACHE_DIR",
            "JAX_COMPILATION_CACHE_CHECK_CONTENTS",
            "JAX_COMPILATION_CACHE_EXPECT_PGLE",
            "JAX_COMPILATION_CACHE_MAX_SIZE",
            "JAX_REMOVE_CUSTOM_PARTITIONING_PTR_FROM_CACHE_KEY",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect::<Vec<_>>()
    );
    assert!(
        config
            .jit_config_names()
            .unwrap()
            .contains(&"jax_enable_pgle".to_owned())
    );
    assert!(
        config
            .trace_context_names()
            .unwrap()
            .contains(&"jax_pgle_profiling_runs".to_owned())
    );

    let partial_provider = Arc::new(
        ConfigNativeProvider::open(build_fixture_library())
            .expect("load the isolated native config provider"),
    );
    let partial = Config::new(Arc::clone(&partial_provider));
    let error = match register_compilation_cache_states_from(&partial, |name| {
        (name == "JAX_PGLE_PROFILING_RUNS").then(|| "bad".to_owned())
    }) {
        Ok(_) => panic!("invalid environment value should fail"),
        Err(error) => error,
    };
    assert!(error.to_string().contains("Invalid value"));
    assert!(partial.read_current("jax_enable_pgle").is_ok());
    assert!(partial.read_current("jax_pgle_profiling_runs").is_err());

    let macro_provider = Arc::new(
        ConfigNativeProvider::open(build_fixture_library())
            .expect("load the isolated native config provider"),
    );
    let macro_config = Config::new(macro_provider);
    let macro_states = jax::macros::_src::config::register_compilation_cache_states_from!(
        &macro_config,
        |_| None,
    )
    .unwrap();
    assert!(!macro_states.enable_pgle.typed_value::<bool>().unwrap());
}
#[test]
fn native_legacy_str_enum_uses_string_constructor_semantics() {
    let provider = Arc::new(
        ConfigNativeProvider::open_bundled().expect("load the Cargo-built native config provider"),
    );
    let legacy = NativeConfigValue::from(LegacyPrngKeyState::WARN);
    assert_eq!(LegacyPrngKeyState::ALLOW.value(), "allow");
    assert_eq!(LegacyPrngKeyState::WARN.name(), "WARN");
    assert_eq!(LegacyPrngKeyState::ERROR.to_string(), "error");
    assert_eq!(
        LegacyPrngKeyState::ERROR.repr(),
        "<LegacyPrngKeyState.ERROR: 'error'>"
    );

    let mut own_validator_called = false;
    let own = enum_state_parser_with_validator::<ConfigNativeProvider, LegacyPrngKeyState, _>(
        legacy.clone(),
        |_| {
            own_validator_called = true;
            Ok(())
        },
    )
    .expect("a LegacyPrngKeyState member should use its string value");
    assert!(!own_validator_called);
    assert_eq!(own.identity(), legacy.identity());

    let mut explicit_validator_called = false;
    let explicit = enum_state_parser_with_validator::<ConfigNativeProvider, ExplicitX64Mode, _>(
        legacy,
        |_| {
            explicit_validator_called = true;
            Ok(())
        },
    )
    .expect("a LegacyPrngKeyState string value should construct ExplicitX64Mode");
    assert!(!explicit_validator_called);
    assert_eq!(
        ExplicitX64Mode::try_from(explicit).unwrap(),
        ExplicitX64Mode::Warn
    );

    let wrong = enum_state_parser::<ConfigNativeProvider, LegacyPrngKeyState>(
        NativeConfigValue::from(NumpyDtypePromotion::Standard),
    )
    .expect_err("a different StrEnum member must fail LegacyPrngKeyState construction");
    assert_eq!(wrong.source_class(), Some(SourceErrorClass::ValueError));
    assert_eq!(
        wrong.message,
        "<NumpyDtypePromotion.STANDARD: 'standard'> is not a valid LegacyPrngKeyState"
    );
    assert!(std::error::Error::source(&wrong).is_none());

    let wrong_numpy = enum_state_parser::<ConfigNativeProvider, NumpyDtypePromotion>(
        NativeConfigValue::from(LegacyPrngKeyState::WARN),
    )
    .expect_err("a Legacy StrEnum member must preserve repr for Numpy errors");
    assert_eq!(
        wrong_numpy.source_class(),
        Some(SourceErrorClass::ValueError)
    );
    assert_eq!(
        wrong_numpy.message,
        "<LegacyPrngKeyState.WARN: 'warn'> is not a valid NumpyDtypePromotion"
    );
    assert!(std::error::Error::source(&wrong_numpy).is_none());

    let _ = provider;
}

#[test]
fn native_error_and_runtime_state_groups_preserve_order_metadata_and_errors() {
    let provider = Arc::new(
        ConfigNativeProvider::open(build_fixture_library())
            .expect("load the isolated native config provider"),
    );
    let config = Config::new(provider);
    let error_names = Arc::new(Mutex::new(Vec::new()));
    let error_names_in_lookup = Arc::clone(&error_names);
    let error_states = register_error_checking_states_from(&config, move |name| {
        error_names_in_lookup.lock().unwrap().push(name.to_owned());
        match name {
            "JAX_DISALLOW_MESH_CONTEXT_MANAGER" => Some("true".to_owned()),
            "JAX_ERROR_CHECKING_BEHAVIOR_NAN" => Some("raise".to_owned()),
            "JAX_ERROR_CHECKING_BEHAVIOR_DIVIDE" => Some("raise".to_owned()),
            _ => None,
        }
    })
    .expect("error-checking states should register");
    assert!(
        error_states
            .disallow_mesh_context_manager
            .typed_value::<bool>()
            .unwrap()
    );
    assert_eq!(
        error_states
            .error_checking_behavior_nan
            .typed_value::<String>()
            .unwrap(),
        "raise"
    );
    assert_eq!(
        error_states
            .error_checking_behavior_oob
            .typed_value::<String>()
            .unwrap(),
        "ignore"
    );
    assert_eq!(
        error_names.lock().unwrap().clone(),
        [
            "JAX_DISALLOW_MESH_CONTEXT_MANAGER",
            "JAX_ERROR_CHECKING_BEHAVIOR_NAN",
            "JAX_ERROR_CHECKING_BEHAVIOR_DIVIDE",
            "JAX_ERROR_CHECKING_BEHAVIOR_OOB",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect::<Vec<_>>()
    );
    assert_eq!(
        config.jit_config_names().unwrap(),
        [
            "jax_error_checking_behavior_nan",
            "jax_error_checking_behavior_divide",
            "jax_error_checking_behavior_oob",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect::<Vec<_>>()
    );
    assert_eq!(
        config.trace_context_names().unwrap(),
        config.jit_config_names().unwrap()
    );

    let runtime_provider = Arc::new(
        ConfigNativeProvider::open(build_fixture_library())
            .expect("load the isolated native config provider"),
    );
    let runtime_config = Config::new(runtime_provider);
    let runtime_states = register_runtime_states_from(&runtime_config, |name| {
        Some(
            match name {
                "JAX_ALLOW_F16_REDUCTIONS" => "false",
                "JAX_TRACEBACK_FILTERING" => "quiet_remove_frames",
                "JAX_USE_EMIT_PIPELINE_PRIMITIVE" => "true",
                "JAX_BCOO_CUSPARSE_LOWERING" => "true",
                "EAGER_CONSTANT_FOLDING" => "true",
                "JAX_COMPILER_ENABLE_REMAT_PASS" => "false",
                "JAX_NO_TRACING" => "true",
                "JAX_NO_EXECUTION" => "true",
                "JAX_DISABLE_VMAP_SHMAP_ERROR" => "true",
                "JAX_MUTABLE_ARRAY_CHECKS" => "false",
                "JAX_DISABLE_BWD_CHECKS" => "true",
                "JAX_USE_RGV3" => "false",
                "JAX_EXPERIMENTAL_UNSAFE_XLA_RUNTIME_ERRORS" => "true",
                "JAX_XLA_PROFILE_VERSION" => "7",
                _ => return None,
            }
            .to_owned(),
        )
    })
    .expect("runtime states should register");
    assert!(
        !runtime_states
            .allow_f16_reductions
            .typed_value::<bool>()
            .unwrap()
    );
    assert_eq!(
        runtime_states
            .traceback_filtering
            .typed_value::<String>()
            .unwrap(),
        "quiet_remove_frames"
    );
    assert!(
        runtime_states
            .use_emit_pipeline_primitive
            .typed_value::<bool>()
            .unwrap()
    );
    assert!(
        runtime_states
            .bcoo_cusparse_lowering
            .typed_value::<bool>()
            .unwrap()
    );
    assert!(
        runtime_states
            .eager_constant_folding
            .typed_value::<bool>()
            .unwrap()
    );
    assert!(
        !runtime_states
            .enable_remat_opt_pass
            .typed_value::<bool>()
            .unwrap()
    );
    assert!(runtime_states.no_tracing.typed_value::<bool>().unwrap());
    assert!(runtime_states.no_execution.typed_value::<bool>().unwrap());
    assert!(
        runtime_states
            .disable_vmap_shmap_error
            .typed_value::<bool>()
            .unwrap()
    );
    assert!(
        !runtime_states
            .mutable_array_checks
            .typed_value::<bool>()
            .unwrap()
    );
    assert!(
        runtime_states
            .disable_bwd_checks
            .typed_value::<bool>()
            .unwrap()
    );
    assert!(!runtime_states.use_rgv3.typed_value::<bool>().unwrap());
    assert!(
        runtime_states
            .xla_runtime_errors
            .typed_value::<bool>()
            .unwrap()
    );

    assert_eq!(
        runtime_states
            .jax_xla_profile_version
            .typed_value::<BigInt>()
            .unwrap(),
        BigInt::from(7)
    );
    assert_eq!(
        runtime_config.jaxpr_eqn_ctx_names().unwrap(),
        vec!["jax_allow_f16_reductions".to_owned()]
    );

    let partial_provider = Arc::new(
        ConfigNativeProvider::open(build_fixture_library())
            .expect("load the isolated native config provider"),
    );
    let partial = Config::new(partial_provider);
    let error = register_error_checking_states_from(&partial, |name| {
        (name == "JAX_ERROR_CHECKING_BEHAVIOR_NAN").then(|| "invalid".to_owned())
    })
    .err()
    .unwrap_or_else(|| panic!("invalid enum environment should fail"));
    assert!(error.to_string().contains("Invalid value"));
    assert!(
        partial
            .read_current("jax_disallow_mesh_context_manager")
            .is_ok()
    );
    assert!(
        partial
            .read_current("jax_error_checking_behavior_nan")
            .is_err()
    );

    let macro_provider = Arc::new(
        ConfigNativeProvider::open(build_fixture_library())
            .expect("load the isolated native config provider"),
    );
    let macro_config = Config::new(macro_provider);
    let macro_states =
        jax::macros::_src::config::register_runtime_states_from!(&macro_config, |_| None,)
            .expect("runtime macro should forward to the shared registration");
    assert!(
        macro_states
            .allow_f16_reductions
            .typed_value::<bool>()
            .unwrap()
    );
}

#[test]
fn native_numpy_states_preserve_optional_precision_and_metadata() {
    let provider = Arc::new(
        ConfigNativeProvider::open(build_fixture_library())
            .expect("load the isolated native config provider"),
    );
    let config = Config::new(provider);
    let states = register_numpy_states_from(&config, |name| {
        (name == "JAX_DEFAULT_MATMUL_PRECISION").then(|| "high".to_owned())
    })
    .expect("NumPy states should register");
    assert_eq!(
        states.numpy_rank_promotion.typed_value::<String>().unwrap(),
        "allow"
    );
    assert!(states.auto_pcast.typed_value::<bool>().unwrap());
    assert_eq!(
        states
            .default_matmul_precision
            .typed_value::<String>()
            .unwrap(),
        "high"
    );
    assert_eq!(
        config.jit_config_names().unwrap(),
        [
            "jax_numpy_rank_promotion",
            "jax_auto_pcast",
            "jax_default_matmul_precision",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect::<Vec<_>>()
    );
    assert_eq!(
        config.trace_context_names().unwrap(),
        config.jit_config_names().unwrap()
    );
    assert!(config.jaxpr_eqn_ctx_names().unwrap().is_empty());

    let none_provider = Arc::new(
        ConfigNativeProvider::open(build_fixture_library())
            .expect("load the isolated native config provider"),
    );
    let none_config = Config::new(Arc::clone(&none_provider));
    let none_states = register_numpy_states_from(&none_config, |_| None)
        .expect("optional precision default should register");
    assert!(none_provider.is_none(&none_states.default_matmul_precision.value().unwrap()));

    let macro_provider = Arc::new(
        ConfigNativeProvider::open(build_fixture_library())
            .expect("load the isolated native config provider"),
    );
    let macro_config = Config::new(macro_provider);
    let macro_states =
        jax::macros::_src::config::register_numpy_states_from!(&macro_config, |_| None,)
            .expect("NumPy macro should forward to shared registration");
    assert!(macro_states.auto_pcast.typed_value::<bool>().unwrap());
}

#[test]
fn native_compiler_memory_runtime_states_preserve_flags_and_order() {
    let provider = Arc::new(
        ConfigNativeProvider::open(build_fixture_library())
            .expect("load the isolated native config provider"),
    );
    let config = Config::new(provider);
    let states = register_compiler_memory_runtime_states_from(&config, |name| {
        Some(
            match name {
                "JAX_USE_SHARDY_PARTITIONER" => "false",
                "JAX_USE_MAGMA" => "on",
                "JAX_OPTIMIZATION_LEVEL" => "O3",
                "JAX_CPU_COLLECTIVES_IMPLEMENTATION" => "mpi",
                "JAX_RANDOM_NORMAL_MODE" => "high",
                "JAX_DUMP_IR_TO" => "out/ir",
                "JAX_INCLUDE_DEBUG_INFO_IN_DUMPS" => "false",
                "JAX_PALLAS_VERBOSE_ERRORS" => "true",
                "JAX_PALLAS_AUTO_ASSIGN_COLLECTIVE_IDS_LIMIT" => "7",
                "JAX_MTLS_CERT_FILE" => "cert.pem",
                "JAX_ACCURATE_ERF_INV" => "false",
                "JAX_PARTITIONING" => "true",
                _ => return None,
            }
            .to_owned(),
        )
    })
    .expect("compiler and runtime states should register");
    assert!(!states.use_shardy_partitioner.typed_value::<bool>().unwrap());
    assert_eq!(states.gpu_use_magma.typed_value::<String>().unwrap(), "on");
    assert_eq!(
        states.optimization_level.typed_value::<String>().unwrap(),
        "O3"
    );
    assert_eq!(
        states
            .cpu_collectives_implementation
            .typed_value::<String>()
            .unwrap(),
        "mpi"
    );
    assert_eq!(
        states.random_normal_mode.typed_value::<String>().unwrap(),
        "high"
    );
    assert_eq!(
        String::try_from((*states.jax_dump_ir_to.value()).clone()).unwrap(),
        "out/ir"
    );
    assert!(!bool::try_from((*states.jax_include_debug_info_in_dumps.value()).clone()).unwrap());
    assert!(bool::try_from((*states.jax_pallas_verbose_errors.value()).clone()).unwrap());
    for (name, help) in [
        (
            "jax_dump_ir_to",
            "Path to which IR(s) emitted by JAX should be dumped as text files.If omitted, JAX will not dump any IR. Supports the special value 'sponge' to pick the path from the environment variable TEST_UNDECLARED_OUTPUTS_DIR. See jax_dump_ir_modes for options governing what is dumped.",
        ),
        (
            "jax_include_debug_info_in_dumps",
            "Determine whether or not to keep debug symbols and location information when dumping IR code. By default, debug information will be preserved in the IR dump. To avoid exposing source code and potentially sensitive information, set to false ",
        ),
        (
            "jax_dump_ir_modes",
            "Comma-delimited modes in which to dump IR. Can be 'stablehlo' (the default), 'jaxpr', 'jaxpr_html', or 'eqn_count_pprof' for jaxpr equation count pprof profile.",
        ),
        (
            "jax_pallas_verbose_errors",
            "If True, print verbose error messages for Pallas kernels.",
        ),
    ] {
        let kwargs = config.option_meta_kwargs(name).unwrap();
        let kwargs = kwargs.downcast_ref::<IndexMap<String, String>>().unwrap();
        assert_eq!(kwargs.get("help"), Some(&help.to_owned()));
    }
    assert_eq!(
        states
            .jax_pallas_auto_assign_collective_ids_limit
            .typed_value::<BigInt>()
            .unwrap(),
        BigInt::from(7)
    );
    assert_eq!(
        states.mtls_cert_file.typed_value::<String>().unwrap(),
        "cert.pem"
    );
    assert!(!states.jax_accurate_erf_inv.typed_value::<bool>().unwrap());
    assert!(states.jax_partitioning.typed_value::<bool>().unwrap());
    assert_eq!(
        config.jit_config_names().unwrap(),
        [
            "jax_optimization_level",
            "jax_memory_fitting_level",
            "jax_high_dynamic_range_gumbel",
            "jax_random_normal_mode",
            "jax_legacy_random_uniform",
            "jax_pallas_enable_debug_checks",
            "jax_pallas_auto_assign_collective_ids",
            "jax_pallas_auto_assign_collective_ids_limit",
            "jax_accurate_erf_inv",
            "jax_tanh_sech_jvp",
            "jax_accurate_logistic",
            "jax_accurate_default_erfc",
            "jax_partitioning",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect::<Vec<_>>()
    );
    assert_eq!(
        config.jaxpr_eqn_ctx_names().unwrap(),
        vec!["jax_partitioning".to_owned()]
    );

    let macro_provider = Arc::new(
        ConfigNativeProvider::open(build_fixture_library())
            .expect("load the isolated native config provider"),
    );
    let macro_config = Config::new(macro_provider);
    let macro_states = jax::macros::_src::config::register_compiler_memory_runtime_states_from!(
        &macro_config,
        |_| None,
    )
    .expect("compiler/runtime macro should forward to shared registration");
    assert!(
        macro_states
            .jax_mosaic_unzip_debug_locations
            .typed_value::<bool>()
            .unwrap()
    );
}
