use super::*;


pub struct InitialStates<P: NativeConfigProvider> {
    pub enable_x64: State<P>,
    pub explicit_x64_dtypes: State<P>,
    pub numpy_dtype_promotion: State<P>,
}

/// The source debugging/checking states declared alongside the initial config
/// states. `checking_leaks` is the source `functools.partial` alias for the
/// tracer-leak state and is exposed as a context-manager constructor.
pub struct CheckStates<P: NativeConfigProvider> {
    pub enable_checks: State<P>,
    pub debug_key_reuse: State<P>,
    pub use_hlo_logistic_lowering: State<P>,
    pub check_tracer_leaks: State<P>,
    pub check_static_indices: State<P>,
}

impl<P: NativeConfigProvider> CheckStates<P> {
    pub fn checking_leaks(&self) -> Result<StateContextManager<P>, ConfigError<P::Error>>
    where
        P::Value: From<bool> + SourceTruthiness,
    {
        self.check_tracer_leaks
            .with(NativeSlot::Value(P::Value::from(true)))
    }
}

/// The source configuration declarations between the jax2tf and export flags.
///
/// Registration is deliberately sequential: if a later environment default or
/// provider registration fails, earlier declarations remain registered just as
/// they do in the Python module's top-level execution.
pub struct ExportStates<P: NativeConfigProvider> {
    pub jax2tf_associative_scan_reductions: State<P>,
    pub jax2tf_default_native_serialization: State<P>,
    pub jax_serialization_version: State<P>,
    pub jax_export_calling_convention_version: State<P>,
    pub export_ignore_forward_compatibility: State<P>,
    pub export_deserialize_expired_versions: State<P>,
}

pub fn register_export_states<P>(
    config: &Config<P>,
) -> Result<ExportStates<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    P::Value: From<bool> + SourceTruthiness + From<BigInt> + SourceNumericValue,
{
    register_export_states_from(config, |name| std::env::var(name).ok())
}

pub fn register_export_states_from<P>(
    config: &Config<P>,
    lookup: impl Fn(&str) -> Option<String>,
) -> Result<ExportStates<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    P::Value: From<bool> + SourceTruthiness + From<BigInt> + SourceNumericValue,
{
    let jax2tf_associative_scan_reductions = bool_state(
        config,
        "jax2tf_associative_scan_reductions",
        false,
        concat!(
            "JAX has two separate lowering rules for the cumulative reduction ",
            "primitives (cumsum, cumprod, cummax, cummin). On CPUs and GPUs it uses ",
            "a lax.associative_scan, while for TPUs it uses the HLO ReduceWindow. ",
            "The latter has a slow implementation on CPUs and GPUs. ",
            "By default, jax2tf uses the TPU lowering. Set this flag to True to ",
            "use the associative scan lowering usage, and only if it makes a difference ",
            "for your application. ",
            "See the jax2tf README.md for more details."
        ),
        &lookup,
        BoolStateOptions::default(),
    )?;

    let jax2tf_default_native_serialization =
        bool_env_from("JAX2TF_DEFAULT_NATIVE_SERIALIZATION", true, &lookup)
            .map_err(ConfigError::Parse)?;
    let jax2tf_default_native_serialization = bool_state(
        config,
        "jax2tf_default_native_serialization",
        jax2tf_default_native_serialization,
        concat!(
            "Sets the default value of the native_serialization parameter to ",
            "jax2tf.convert. Prefer using the parameter instead of the flag, ",
            "the flag may be removed in the future. ",
            "Starting with JAX 0.4.31 non-native serialization is deprecated."
        ),
        &lookup,
        BoolStateOptions::default(),
    )?;

    let jax_serialization_version =
        int_env_from("JAX_SERIALIZATION_VERSION", BigInt::from(0), &lookup)
            .map_err(ConfigError::Parse)?;
    let jax_serialization_version = int_state(
        config,
        "jax_serialization_version",
        jax_serialization_version,
        "DEPRECATED: use jax_export_calling_convention_version.",
        &lookup,
        IntStateOptions::default(),
    )?;

    let jax_export_calling_convention_version = int_env_from(
        "JAX_EXPORT_CALLING_CONVENTION_VERSION",
        BigInt::from(10),
        &lookup,
    )
    .map_err(ConfigError::Parse)?;
    let jax_export_calling_convention_version = int_state(
        config,
        "jax_export_calling_convention_version",
        jax_export_calling_convention_version,
        concat!(
            "The calling convention version number to use for exporting. This must be ",
            "within the range of versions supported by the tf.XlaCallModule ",
            "used in your deployment environment. ",
            "See https://docs.jax.dev/en/latest/501/export.html#calling-convention-versions."
        ),
        &lookup,
        IntStateOptions::default(),
    )?;

    let export_ignore_forward_compatibility =
        bool_env_from("JAX_EXPORT_IGNORE_FORWARD_COMPATIBILIY", false, &lookup)
            .map_err(ConfigError::Parse)?;
    let export_ignore_forward_compatibility = bool_state(
        config,
        "jax_export_ignore_forward_compatibility",
        export_ignore_forward_compatibility,
        concat!(
            "Whether to ignore the forward compatibility lowering rules. ",
            "See https://docs.jax.dev/en/latest/501/export.html#compatibility-guarantees-for-custom-calls."
        ),
        &lookup,
        BoolStateOptions::default(),
    )?;

    let export_deserialize_expired_versions =
        bool_env_from("JAX_EXPORT_DESERIALIZE_EXPIRED_VERSIONS", false, &lookup)
            .map_err(ConfigError::Parse)?;
    let export_deserialize_expired_versions = bool_state(
        config,
        "jax_export_deserialize_expired_versions",
        export_deserialize_expired_versions,
        concat!(
            "Whether to allow deserialization of expired versions of JAX exports. ",
            "If you turn this on, you may see obscure downstream errors in JAX or ",
            "the compiler and runtime. Furthermore, you accept the fact that the ",
            "behavior of the deserialized model may change at any time. ",
            "Read carefully ",
            "https://docs.jax.dev/en/latest/501/export.html#compatibility-guarantees."
        ),
        &lookup,
        BoolStateOptions::default(),
    )?;

    Ok(ExportStates {
        jax2tf_associative_scan_reductions,
        jax2tf_default_native_serialization,
        jax_serialization_version,
        jax_export_calling_convention_version,
        export_ignore_forward_compatibility,
        export_deserialize_expired_versions,
    })
}
/// The source configuration declarations from captured-constant diagnostics
/// through random seed offsets. They are registered in source order.
pub struct DebugStates<P: NativeConfigProvider> {
    pub captured_constants_warn_bytes: State<P>,
    pub captured_constants_report_frames: State<P>,
    pub raise_on_ppermute_sort_diff: State<P>,
    pub debug_leaked_clients_on_clear_backends: State<P>,
    pub debug_nans: State<P>,
    pub debug_infs: State<P>,
    pub log_compiles: State<P>,
    pub explain_cache_misses: State<P>,
    pub log_checkpoint_residuals: State<P>,
    pub scan3: State<P>,
    pub remat3: State<P>,
    pub custom_vjp3: State<P>,
    pub custom_jvp3: State<P>,
    pub remat_barrier_no_cotangents: State<P>,
    pub distributed_debug: State<P>,
    pub random_seed_offset: State<P>,
}

pub fn register_debug_states<P>(config: &Config<P>) -> Result<DebugStates<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    P::Value: From<bool> + SourceTruthiness + From<BigInt> + SourceNumericValue,
{
    register_debug_states_from(config, |name| std::env::var(name).ok())
}

pub fn register_debug_states_from<P>(
    config: &Config<P>,
    lookup: impl Fn(&str) -> Option<String>,
) -> Result<DebugStates<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    P::Value: From<bool> + SourceTruthiness + From<BigInt> + SourceNumericValue,
{
    let captured_constants_warn_bytes = int_state(
        config,
        "jax_captured_constants_warn_bytes",
        BigInt::from(2_000_000_000_i64),
        concat!(
            "The number of bytes of parameters that may be captured as constants ",
            "before a warning is issued. Defaults to approximately 2GB. ",
            "Set to -1 to disable issuing a warning."
        ),
        &lookup,
        IntStateOptions::default(),
    )?;
    let captured_constants_report_frames = int_state(
        config,
        "jax_captured_constants_report_frames",
        BigInt::from(0),
        concat!(
            "The number of stack frames reported for each captured constant ",
            "indicating the file and operation where the constant was captured. ",
            "Set to -1 to print the complete set of frames, or 0 to disable. ",
            "N.b. the report is only generated if the total amount of captured ",
            "constants exceeds `jax_captured_constants_warn_bytes`, as it is expensive ",
            "to generate the report."
        ),
        &lookup,
        IntStateOptions::default(),
    )?;
    let raise_on_ppermute_sort_diff = bool_state(
        config,
        "jax_raise_on_ppermute_sort_diff",
        true,
        concat!(
            "Raises an error if ppermute axis_name are not in the same order as the",
            " mesh axis_names because it leads to wrong answers."
        ),
        &lookup,
        BoolStateOptions {
            include_in_jit_key: true,
            include_in_trace_context: true,
            ..Default::default()
        },
    )?;
    let debug_leaked_clients_on_clear_backends = bool_state(
        config,
        "jax_debug_leaked_clients_on_clear_backends",
        false,
        "Check that clear_backends actually clears the backends.",
        &lookup,
        BoolStateOptions::default(),
    )?;
    let debug_nans = bool_state(
        config,
        "jax_debug_nans",
        false,
        concat!(
            "Add nan checks to every operation. When a nan is detected on the ",
            "output of a jit-compiled computation, call into the un-compiled ",
            "version in an attempt to more precisely identify the operation ",
            "which produced the nan."
        ),
        &lookup,
        BoolStateOptions::default(),
    )?;
    let debug_infs = bool_state(
        config,
        "jax_debug_infs",
        false,
        concat!(
            "Add inf checks to every operation. When an inf is detected on the ",
            "output of a jit-compiled computation, call into the un-compiled ",
            "version in an attempt to more precisely identify the operation ",
            "which produced the inf."
        ),
        &lookup,
        BoolStateOptions::default(),
    )?;
    let log_compiles = bool_state(
        config,
        "jax_log_compiles",
        false,
        concat!(
            "Log a message each time `jit` or `pmap` compiles an XLA computation.",
            " Logging is performed with `logging`. When this option is set, the log",
            " level is WARNING; otherwise the level is DEBUG.\n\nSee",
            " https://docs.jax.dev/en/latest/201/slow-compilation.html",
            " for more details."
        ),
        &lookup,
        BoolStateOptions::default(),
    )?;
    let explain_cache_misses = bool_state(
        config,
        "jax_explain_cache_misses",
        false,
        concat!(
            "Each time there is a miss on one of the main caches (e.g. the tracing",
            " cache), log an explanation. Logging is performed with `logging`. When",
            " this option is set, the log level is WARNING; otherwise the level is",
            " DEBUG.\n\nSee https://docs.jax.dev/en/latest/201/slow-compilation.html",
            " for more details."
        ),
        &lookup,
        BoolStateOptions::default(),
    )?;
    let log_checkpoint_residuals = bool_state(
        config,
        "jax_log_checkpoint_residuals",
        false,
        concat!(
            "Log a message every time jax.checkpoint (aka jax.remat) is ",
            "partially evaluated (e.g. for autodiff), printing what residuals ",
            "are saved."
        ),
        &lookup,
        BoolStateOptions::default(),
    )?;
    let scan3 = bool_state(
        config,
        "jax_scan3",
        false,
        "If True, embrace the future of loops.",
        &lookup,
        BoolStateOptions {
            upgrade: true,
            include_in_jit_key: true,
            include_in_trace_context: true,
            ..Default::default()
        },
    )?;
    let remat3 = bool_state(
        config,
        "jax_remat3",
        false,
        "If True, embrace the future of remat.",
        &lookup,
        BoolStateOptions {
            upgrade: true,
            include_in_jit_key: true,
            include_in_trace_context: true,
            ..Default::default()
        },
    )?;
    let custom_vjp3 = bool_state(
        config,
        "jax_custom_vjp3",
        false,
        "If True, embrace the future of custom autodiff rules.",
        &lookup,
        BoolStateOptions {
            upgrade: true,
            include_in_jit_key: true,
            include_in_trace_context: true,
            ..Default::default()
        },
    )?;
    let custom_jvp3 = bool_state(
        config,
        "jax_custom_jvp3",
        false,
        "If True, embrace the future of custom autodiff rules.",
        &lookup,
        BoolStateOptions {
            upgrade: true,
            include_in_jit_key: true,
            include_in_trace_context: true,
            ..Default::default()
        },
    )?;
    let remat_barrier_no_cotangents = bool_state(
        config,
        "jax_remat_barrier_no_cotangents",
        false,
        concat!(
            "If True, embrace the future of remat CSE-prevention barriers, ",
            "which do not pin cotangents."
        ),
        &lookup,
        BoolStateOptions {
            upgrade: true,
            include_in_jit_key: true,
            include_in_trace_context: true,
            ..Default::default()
        },
    )?;
    let distributed_debug = bool_state(
        config,
        "jax_distributed_debug",
        false,
        concat!(
            "Enable logging useful for debugging multi-process distributed ",
            "computations. Logging is performed with `logging` at WARNING ",
            "level."
        ),
        &lookup,
        BoolStateOptions::default(),
    )?;
    let random_seed_offset = int_state(
        config,
        "jax_random_seed_offset",
        BigInt::from(0),
        "Offset to all random seeds (e.g. argument to jax.random.key()).",
        &lookup,
        IntStateOptions {
            include_in_jit_key: true,
            include_in_trace_context: true,
            ..Default::default()
        },
    )?;
    Ok(DebugStates {
        captured_constants_warn_bytes,
        captured_constants_report_frames,
        raise_on_ppermute_sort_diff,
        debug_leaked_clients_on_clear_backends,
        debug_nans,
        debug_infs,
        log_compiles,
        explain_cache_misses,
        log_checkpoint_residuals,
        scan3,
        remat3,
        custom_vjp3,
        custom_jvp3,
        remat_barrier_no_cotangents,
        distributed_debug,
        random_seed_offset,
    })
}
/// The source PRNG and lowering declarations from LegacyPrngKeyState through
/// remove_size_one_mesh_axis_from_type, registered in source order.
pub struct PrngStates<P: NativeConfigProvider> {
    pub legacy_prng_key: State<P>,
    pub enable_custom_prng: State<P>,
    pub default_prng_impl: State<P>,
    pub threefry_partitionable: State<P>,
    pub threefry_gpu_kernel_lowering: State<P>,
    pub use_direct_linearize: State<P>,
    pub use_simplified_jaxpr_constants: State<P>,
    pub embedded_constants_max_bytes: State<P>,
    pub remove_size_one_mesh_axis_from_type: State<P>,
}

pub fn register_prng_states<P>(config: &Config<P>) -> Result<PrngStates<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    P::Value: From<bool>
        + SourceTruthiness
        + From<BigInt>
        + SourceNumericValue
        + From<String>
        + SourceStringStateValue
        + From<LegacyPrngKeyState>
        + SourceEnumValue<LegacyPrngKeyState>,
{
    register_prng_states_from(config, |name| std::env::var(name).ok())
}

pub fn register_prng_states_from<P>(
    config: &Config<P>,
    lookup: impl Fn(&str) -> Option<String>,
) -> Result<PrngStates<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    P::Value: From<bool>
        + SourceTruthiness
        + From<BigInt>
        + SourceNumericValue
        + From<String>
        + SourceStringStateValue
        + From<LegacyPrngKeyState>
        + SourceEnumValue<LegacyPrngKeyState>,
{
    let legacy_prng_key = enum_class_state(
        config,
        "jax_legacy_prng_key",
        LegacyPrngKeyState::Allow,
        "Specify the behavior when raw PRNG keys are passed to jax.random APIs.",
        &lookup,
        EnumClassStateOptions::default(),
    )?;
    let enable_custom_prng = bool_state(
        config,
        "jax_enable_custom_prng",
        false,
        concat!(
            "Enables an internal upgrade that allows one to define custom ",
            "pseudo-random number generator implementations."
        ),
        &lookup,
        BoolStateOptions {
            upgrade: true,
            ..Default::default()
        },
    )?;
    let default_prng_impl = enum_state_values(
        config,
        "jax_default_prng_impl",
        vec![
            "threefry2x32".to_owned(),
            "threefry4x32".to_owned(),
            "rbg".to_owned(),
            "unsafe_rbg".to_owned(),
            "philox2x32".to_owned(),
            "philox4x32".to_owned(),
        ],
        "threefry2x32".to_owned(),
        concat!(
            "Select the default PRNG implementation, used when one is not ",
            "explicitly provided at seeding time."
        ),
        &lookup,
        EnumStateOptions::default(),
    )?;
    let threefry_partitionable = bool_state(
        config,
        "jax_threefry_partitionable",
        true,
        concat!(
            "Enables internal threefry implementation changes that ",
            "render it automatically partitionable in some cases. Without this ",
            "flag, using the standard jax.random pseudo-random number generation ",
            "may result in extraneous communication and/or redundant distributed ",
            "computation. With this flag, the communication overheads disappear ",
            "in some cases."
        ),
        &lookup,
        BoolStateOptions {
            upgrade: true,
            include_in_jit_key: true,
            include_in_trace_context: true,
            include_in_jaxpr_eqn_ctx: true,
            ..Default::default()
        },
    )?;
    let threefry_gpu_kernel_lowering = bool_state(
        config,
        "jax_threefry_gpu_kernel_lowering",
        false,
        concat!(
            "On GPU, lower threefry PRNG operations to a kernel implementation. ",
            "This makes compile times faster at a potential runtime memory ",
            "cost."
        ),
        &lookup,
        BoolStateOptions {
            include_in_jit_key: true,
            include_in_trace_context: true,
            ..Default::default()
        },
    )?;
    let use_direct_linearize = bool_state(
        config,
        "jax_use_direct_linearize",
        true,
        "Use direct linearization instead JVP followed by partial eval",
        &lookup,
        BoolStateOptions {
            include_in_jit_key: true,
            include_in_trace_context: true,
            ..Default::default()
        },
    )?;
    let use_simplified_jaxpr_constants = bool_state(
        config,
        "jax_use_simplified_jaxpr_constants",
        true,
        concat!(
            "Enable a simplification of the handling of closed-over constants ",
            "in Jaxpr. The value `True` enables the new behavior. ",
            "This flag will exist only briefly, while we transition ",
            "users. See https://docs.jax.dev/en/latest/internals/constants.html. ",
            "DO NOT RELY ON THIS FLAG."
        ),
        &lookup,
        BoolStateOptions {
            include_in_jit_key: true,
            include_in_trace_context: true,
            ..Default::default()
        },
    )?;
    let embedded_constants_max_bytes = int_state(
        config,
        "jax_embedded_constants_max_bytes",
        BigInt::from(1024),
        concat!(
            "Maximum size in bytes of a constant that is allowed to be ",
            "embedded in the lowered HLO. Constants larger than this ",
            "are hoisted as additional arguments to the executable. ",
            "See https://docs.jax.dev/en/latest/internals/constants.html."
        ),
        &lookup,
        IntStateOptions {
            include_in_jit_key: true,
            include_in_trace_context: true,
            ..Default::default()
        },
    )?;
    let remove_size_one_mesh_axis_from_type = bool_state(
        config,
        "jax_remove_size_one_mesh_axis_from_type",
        false,
        "Removes mesh axes of size 1 from ShapedArray.sharding and vma",
        &lookup,
        BoolStateOptions {
            include_in_jit_key: true,
            include_in_trace_context: true,
            include_in_jaxpr_eqn_ctx: true,
            ..Default::default()
        },
    )?;
    Ok(PrngStates {
        legacy_prng_key,
        enable_custom_prng,
        default_prng_impl,
        threefry_partitionable,
        threefry_gpu_kernel_lowering,
        use_direct_linearize,
        use_simplified_jaxpr_constants,
        embedded_constants_max_bytes,
        remove_size_one_mesh_axis_from_type,
    })
}
pub fn register_check_states<P>(config: &Config<P>) -> Result<CheckStates<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    P::Value: From<bool> + SourceTruthiness + SourceOptionalBoolValue,
{
    register_check_states_from(config, |name| std::env::var(name).ok())
}

pub fn register_check_states_from<P>(
    config: &Config<P>,
    lookup: impl Fn(&str) -> Option<String>,
) -> Result<CheckStates<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    P::Value: From<bool> + SourceTruthiness + SourceOptionalBoolValue,
{
    let enable_checks = bool_state(
        config,
        "jax_enable_checks",
        false,
        "Turn on invariant checking for JAX internals. Makes things slower.",
        &lookup,
        BoolStateOptions::default(),
    )?;
    let debug_key_reuse = bool_state(
        config,
        "jax_debug_key_reuse",
        false,
        concat!(
            "Turn on experimental key reuse checking. With this configuration enabled, ",
            "typed PRNG keys (i.e. keys created with jax.random.key()) will have their ",
            "usage tracked, and incorrect reuse of a previously-used key will lead to ",
            "an error. Currently enabling this leads to a small Python overhead on ",
            "every call to a JIT-compiled function with keys as inputs or outputs."
        ),
        &lookup,
        BoolStateOptions {
            include_in_jit_key: true,
            include_in_trace_context: true,
            ..Default::default()
        },
    )?;
    let use_hlo_logistic_lowering = optional_bool_state(
        config,
        "jax_use_hlo_logistic_lowering",
        None,
        concat!(
            "Uses `hlo.logistic` during lowering of logistic_p on TPUs. There are 3 ",
            "valid values:\n",
            " `None` - JAX chooses (Uses `hlo.logistic` for TPU gen >= 8 else uses ",
            "current lowering)\n",
            " `True` - use `hlo.logistic`\n",
            " `False` - use the current lowering of logistic_p."
        ),
        &lookup,
        BoolStateOptions {
            include_in_jit_key: true,
            include_in_trace_context: true,
            ..Default::default()
        },
    )?;
    let check_tracer_leaks = bool_state(
        config,
        "jax_check_tracer_leaks",
        false,
        concat!(
            "Turn on checking for leaked tracers as soon as a trace completes. ",
            "Enabling leak checking may have performance impacts (some caching is ",
            "disabled, and other overheads may be added). Additionally, be aware ",
            "that some Python debuggers can cause false positives, so it is ",
            "recommended to disable any debuggers while leak checking is enabled."
        ),
        &lookup,
        BoolStateOptions::default(),
    )?;
    let check_static_indices = bool_state(
        config,
        "jax_check_static_indices",
        false,
        concat!(
            "Turn on bounds checks for static indices during array indexing operations.",
            " These will only be checked when indexing mode is PROMISE_IN_BOUNDS, which",
            " is the default for gather-type operations."
        ),
        &lookup,
        BoolStateOptions {
            include_in_jit_key: true,
            include_in_trace_context: true,
            ..Default::default()
        },
    )?;
    Ok(CheckStates {
        enable_checks,
        debug_key_reuse,
        use_hlo_logistic_lowering,
        check_tracer_leaks,
        check_static_indices,
    })
}

pub fn register_initial_states<P>(
    config: &Config<P>,
) -> Result<InitialStates<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    P::Value: From<bool>
        + SourceTruthiness
        + TryInto<bool>
        + From<ExplicitX64Mode>
        + From<NumpyDtypePromotion>
        + SourceEnumValue<ExplicitX64Mode>
        + SourceEnumValue<NumpyDtypePromotion>,
    <P::Value as TryInto<bool>>::Error: Error + Send + Sync + fmt::Display + 'static,
{
    register_initial_states_from(config, |name| std::env::var(name).ok())
}

pub fn register_initial_states_from<P>(
    config: &Config<P>,
    lookup: impl Fn(&str) -> Option<String>,
) -> Result<InitialStates<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    P::Value: From<bool>
        + SourceTruthiness
        + TryInto<bool>
        + From<ExplicitX64Mode>
        + From<NumpyDtypePromotion>
        + SourceEnumValue<ExplicitX64Mode>
        + SourceEnumValue<NumpyDtypePromotion>,
    <P::Value as TryInto<bool>>::Error: Error + Send + Sync + fmt::Display + 'static,
{
    let bool_default =
        bool_env_from("JAX_ENABLE_X64", false, &lookup).map_err(ConfigError::Parse)?;
    let explicit = lookup("JAX_EXPLICIT_X64_DTYPES")
        .map(|value| {
            ExplicitX64Mode::from_source_str(&value).map_err(|error| {
                ConfigParseError::with_source(
                    format!("Invalid value \"{value}\" for JAX flag jax_explicit_x64_dtypes"),
                    error,
                )
            })
        })
        .transpose()
        .map_err(ConfigError::Parse)?
        .unwrap_or(ExplicitX64Mode::Warn);
    let promotion = lookup("JAX_NUMPY_DTYPE_PROMOTION")
        .map(|value| {
            NumpyDtypePromotion::from_source_str(&value).map_err(|error| {
                ConfigParseError::with_source(
                    format!("Invalid value \"{value}\" for JAX flag jax_numpy_dtype_promotion"),
                    error,
                )
            })
        })
        .transpose()
        .map_err(ConfigError::Parse)?
        .unwrap_or(NumpyDtypePromotion::Standard);

    let explicit_x64_dtypes = config.register_state(
        "jax_explicit_x64_dtypes",
        P::Value::from(explicit),
        StateOptions {
            parser: Some(Arc::new(enum_state_parser::<P, ExplicitX64Mode>)),
            contextmanager_flag: true,
            metadata: ConfigMetadata {
                include_in_jit_key: true,
                include_in_trace_context: true,
                ..Default::default()
            },
            ..Default::default()
        },
    )?;
    let numpy_dtype_promotion = config.register_state(
        "jax_numpy_dtype_promotion",
        P::Value::from(promotion),
        StateOptions {
            parser: Some(Arc::new(enum_state_parser::<P, NumpyDtypePromotion>)),
            contextmanager_flag: true,
            metadata: ConfigMetadata {
                include_in_jit_key: true,
                include_in_trace_context: true,
                ..Default::default()
            },
            ..Default::default()
        },
    )?;
    let enable_x64 = config.register_state(
        "jax_enable_x64",
        P::Value::from(bool_default),
        StateOptions {
            parser: Some(Arc::new(bool_state_parser::<P>)),
            default_context_manager_value: Some(P::Value::from(true)),
            contextmanager_flag: true,
            metadata: ConfigMetadata {
                include_in_jit_key: true,
                include_in_trace_context: true,
                ..Default::default()
            },
            ..Default::default()
        },
    )?;
    config.remove_contextmanager_flag("jax_enable_x64");
    Ok(InitialStates {
        enable_x64,
        explicit_x64_dtypes,
        numpy_dtype_promotion,
    })
}


pub use registrations::{
    AdditionalStates, CompilationCacheStates, CompilerMemoryRuntimeStates,
    DEFAULT_CPU_COLLECTIVES_IMPL, ErrorCheckingStates, NumpyStates, RuntimeStates,
    register_additional_states, register_additional_states_from, register_compilation_cache_states,
    register_compilation_cache_states_from, register_compiler_memory_runtime_states,
    register_compiler_memory_runtime_states_from, register_error_checking_states,
    register_error_checking_states_from, register_numpy_states, register_numpy_states_from,
    register_runtime_states, register_runtime_states_from,
};

#[cfg(test)]
mod factory_parser_tests {
    use super::super::state_core::{
        parse_float_environment, parse_integer_environment, valid_float_literal,
    };
    use num_bigint::BigInt;

    #[test]
    fn integer_environment_matches_unicode_and_digit_limit_boundaries() {
        assert_eq!(
            parse_integer_environment("  +١٢٣_٤٥٦  "),
            Some(BigInt::from(123_456_u32))
        );
        assert_eq!(
            parse_integer_environment(&"1".repeat(4300))
                .unwrap()
                .to_string()
                .len(),
            4300
        );
        assert!(parse_integer_environment(&"1".repeat(4301)).is_none());
        assert!(parse_integer_environment("_1").is_none());
        assert!(parse_integer_environment("1_").is_none());
        assert!(parse_integer_environment("1__2").is_none());
    }

    #[test]
    fn float_environment_rejects_malformed_underscores_and_accepts_forms() {
        for invalid in ["_1", "1_", "1__2", "1_.0", "1._0", "1e_2", "1e+"] {
            assert!(
                !valid_float_literal(invalid),
                "{invalid} should be rejected"
            );
            assert!(parse_float_environment(invalid).is_none());
        }
        for valid in ["1", ".5", "1.", "1_000.25", "1.0e+2", "١.٢"] {
            assert!(
                parse_float_environment(valid).is_some(),
                "{valid} should parse"
            );
        }
        assert!(parse_float_environment("-Infinity").unwrap().is_infinite());
        assert!(parse_float_environment("nan").unwrap().is_nan());
        assert_eq!(
            parse_float_environment("-nan").unwrap().to_bits(),
            (-f64::NAN).to_bits()
        );
    }
}
