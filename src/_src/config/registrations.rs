use super::*;

/// The source configuration declarations from `_check_vma` through
/// `share_binary_between_hosts_timeout_ms`, registered in source order.
pub struct AdditionalStates<P: NativeConfigProvider> {
    pub check_vma: State<P>,
    pub softmax_custom_jvp: State<P>,
    pub raise_persistent_cache_errors: State<P>,
    pub persistent_cache_min_compile_time_secs: State<P>,
    pub persistent_cache_min_entry_size_bytes: State<P>,
    pub persistent_cache_enable_xla_caches: State<P>,
    pub compilation_cache_include_metadata_in_key: State<P>,
    pub hlo_source_file_canonicalization_regex: State<P>,
    pub source_url_schema: State<P>,
    pub include_full_tracebacks_in_locations: State<P>,
    pub traceback_in_locations_limit: State<P>,
    pub share_binary_between_hosts: State<P>,
    pub share_binary_between_hosts_timeout_ms: State<P>,
}

pub fn register_additional_states<P>(
    config: &Config<P>,
) -> Result<AdditionalStates<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    P::Value: From<bool>
        + SourceTruthiness
        + From<BigInt>
        + SourceNumericValue
        + From<f64>
        + SourceOptionalStringStateValue,
{
    register_additional_states_from(config, |name| std::env::var(name).ok())
}

pub fn register_additional_states_from<P>(
    config: &Config<P>,
    lookup: impl Fn(&str) -> Option<String>,
) -> Result<AdditionalStates<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    P::Value: From<bool>
        + SourceTruthiness
        + From<BigInt>
        + SourceNumericValue
        + From<f64>
        + SourceOptionalStringStateValue,
{
    let check_vma = bool_state(
        config,
        "check_vma",
        false,
        "internal implementation detail of shard_map, DO NOT USE",
        &lookup,
        BoolStateOptions {
            include_in_jit_key: true,
            include_in_trace_context: true,
            ..Default::default()
        },
    )?;
    let softmax_custom_jvp = bool_state(
        config,
        "jax_softmax_custom_jvp",
        true,
        concat!(
            "Use a new custom_jvp rule for jax.nn.softmax. The new rule should ",
            "improve memory usage and stability. Set True to use new ",
            "behavior. See https://github.com/jax-ml/jax/pull/15677"
        ),
        &lookup,
        BoolStateOptions {
            upgrade: true,
            include_in_jit_key: true,
            include_in_trace_context: true,
            ..Default::default()
        },
    )?;
    let raise_persistent_cache_errors = bool_state(
        config,
        "jax_raise_persistent_cache_errors",
        false,
        concat!(
            "If true, exceptions raised when reading or writing to the ",
            "persistent compilation cache will be allowed through, halting ",
            "program execution if not manually caught. If false, exceptions are ",
            "caught and raised as warnings, allowing program execution to ",
            "continue. Defaults to false so cache bugs or intermittent issues ",
            "are non-fatal."
        ),
        &lookup,
        BoolStateOptions::default(),
    )?;
    let persistent_cache_min_compile_time_secs = float_state(
        config,
        "jax_persistent_cache_min_compile_time_secs",
        1.0,
        concat!(
            "The minimum compile time of a computation to be written to the ",
            "persistent compilation cache. This threshold can be raised to ",
            "decrease the number of entries written to the cache."
        ),
        &lookup,
        FloatStateOptions::default(),
    )?;
    let persistent_cache_min_entry_size_bytes = int_state(
        config,
        "jax_persistent_cache_min_entry_size_bytes",
        BigInt::from(0),
        concat!(
            "The minimum size (in bytes) of an entry that will be cached in the ",
            "persistent compilation cache: ",
            "* -1: disable the size restriction and prevent overrides. ",
            "* Leave at default (0) to allow for overrides. The override will ",
            "  typically ensure that the minimum size is optimal for the ",
            "  filesystem being used for the cache. ",
            "* > 0: the actual minimum size desired; no overrides."
        ),
        &lookup,
        IntStateOptions::default(),
    )?;
    let persistent_cache_enable_xla_caches = optional_string_state(
        config,
        "jax_persistent_cache_enable_xla_caches",
        Some("xla_gpu_per_fusion_autotune_cache_dir".to_owned()),
        concat!(
            "When the persistent cache is enabled, additional XLA caching will ",
            "also be enabled automatically. This option can be used to configure",
            "which XLA caching methods will be enabled."
        ),
        &lookup,
        StringStateOptions::default(),
    )?;
    let compilation_cache_include_metadata_in_key = bool_state(
        config,
        "jax_compilation_cache_include_metadata_in_key",
        false,
        concat!(
            "Include metadata, such as file names and line numbers, in the",
            " compilation cache key. If false, the cache will still get hits even",
            " if functions or files are moved, etc. However, it means that",
            " executables loaded from the cache may have stale metadata, which",
            " may show up in, e.g., profiles."
        ),
        &lookup,
        BoolStateOptions::default(),
    )?;
    let hlo_source_file_canonicalization_regex = optional_string_state(
        config,
        "jax_hlo_source_file_canonicalization_regex",
        None,
        concat!(
            "Used to canonicalize the source_path metadata of HLO instructions ",
            "by removing the given regex. If set, re.sub() is called on each ",
            "source_file with the given regex, and all matches are removed."
        ),
        &lookup,
        StringStateOptions {
            include_in_trace_context: true,
            ..Default::default()
        },
    )?;
    let source_url_schema = optional_string_state(
        config,
        "jax_source_url_schema",
        None,
        concat!(
            "URL format string used to generate links to source files in the HTML",
            " jaxpr dumps. Can contain `{file}` and `{line}` placeholders."
        ),
        &lookup,
        StringStateOptions::default(),
    )?;
    let include_full_tracebacks_in_locations = bool_state(
        config,
        "jax_include_full_tracebacks_in_locations",
        true,
        "Include Python tracebacks in MLIR locations in IR emitted by JAX.",
        &lookup,
        BoolStateOptions::default(),
    )?;
    let traceback_in_locations_limit = int_state(
        config,
        "jax_traceback_in_locations_limit",
        BigInt::from(100),
        concat!(
            "Limit the number of frames at the Python traceback frames included in ",
            "MLIR locations. If set to the negative value, traceback will not be ",
            "limited."
        ),
        &lookup,
        IntStateOptions::default(),
    )?;
    let share_binary_between_hosts = bool_state(
        config,
        "jax_share_binary_between_hosts",
        false,
        "If set to True, the compiled module will be shared between hosts directly.",
        &lookup,
        BoolStateOptions::default(),
    )?;
    let share_binary_between_hosts_timeout_ms = int_state(
        config,
        "jax_share_binary_between_hosts_timeout_ms",
        BigInt::from(20 * 60 * 1000),
        "Timeout for the compiled module share.",
        &lookup,
        IntStateOptions::default(),
    )?;
    Ok(AdditionalStates {
        check_vma,
        softmax_custom_jvp,
        raise_persistent_cache_errors,
        persistent_cache_min_compile_time_secs,
        persistent_cache_min_entry_size_bytes,
        persistent_cache_enable_xla_caches,
        compilation_cache_include_metadata_in_key,
        hlo_source_file_canonicalization_regex,
        source_url_schema,
        include_full_tracebacks_in_locations,
        traceback_in_locations_limit,
        share_binary_between_hosts,
        share_binary_between_hosts_timeout_ms,
    })
}
/// The source compilation-cache and PGLE declarations following the initial
/// persistent-cache options, registered in source order.
pub struct CompilationCacheStates<P: NativeConfigProvider> {
    pub enable_pgle: State<P>,
    pub pgle_profiling_runs: State<P>,
    pub pgle_aggregation_percentile: State<P>,
    pub enable_compilation_cache: State<P>,
    pub compilation_cache_dir: State<P>,
    pub compilation_cache_check_contents: State<P>,
    pub compilation_cache_expect_pgle: State<P>,
    pub compilation_cache_max_size: State<P>,
    pub remove_custom_partitioning_ptr_from_cache_key: State<P>,
}

pub fn register_compilation_cache_states<P>(
    config: &Config<P>,
) -> Result<CompilationCacheStates<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    P::Value: From<bool>
        + SourceTruthiness
        + From<BigInt>
        + SourceNumericValue
        + SourceOptionalStringStateValue,
{
    register_compilation_cache_states_from(config, |name| std::env::var(name).ok())
}

pub fn register_compilation_cache_states_from<P>(
    config: &Config<P>,
    lookup: impl Fn(&str) -> Option<String>,
) -> Result<CompilationCacheStates<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    P::Value: From<bool>
        + SourceTruthiness
        + From<BigInt>
        + SourceNumericValue
        + SourceOptionalStringStateValue,
{
    let enable_pgle = bool_state(
        config,
        "jax_enable_pgle",
        false,
        concat!(
            "If set to True and the property jax_pgle_profiling_runs is set to ",
            "greater than 0, the modules will be recompiled after running specified ",
            "number times with collected data provided to the profile guided latency ",
            "estimator."
        ),
        &lookup,
        BoolStateOptions {
            include_in_jit_key: true,
            include_in_trace_context: true,
            ..Default::default()
        },
    )?;
    let pgle_profiling_runs = int_state(
        config,
        "jax_pgle_profiling_runs",
        BigInt::from(3),
        "Amount of times module should be profiled before recompilation when PGLE is used.",
        &lookup,
        IntStateOptions {
            include_in_jit_key: true,
            include_in_trace_context: true,
            ..Default::default()
        },
    )?;
    let pgle_aggregation_percentile = int_state(
        config,
        "jax_pgle_aggregation_percentile",
        BigInt::from(90),
        concat!(
            "Percentile used to aggregate performance data between devices when ",
            "PGLE is used."
        ),
        &lookup,
        IntStateOptions::default(),
    )?;
    let enable_compilation_cache = bool_state(
        config,
        "jax_enable_compilation_cache",
        true,
        concat!(
            "If set to False, the compilation cache will be disabled regardless ",
            "of whether set_cache_dir() was called. If set to True, the ",
            "path could be set to a default value or via a call to ",
            "set_cache_dir()."
        ),
        &lookup,
        BoolStateOptions::default(),
    )?;
    let compilation_cache_dir = optional_string_state(
        config,
        "jax_compilation_cache_dir",
        None,
        concat!(
            "Path for the cache. ",
            "Precedence: ",
            "1. A call to compilation_cache.set_cache_dir(). ",
            "2. The value of this flag set in the command line or by default."
        ),
        &lookup,
        StringStateOptions::default(),
    )?;
    let compilation_cache_check_contents = bool_state(
        config,
        "jax_compilation_cache_check_contents",
        false,
        concat!(
            "When the compilation cache is enabled, check that the value ",
            "found in the disk cache matches the result of a fresh compilation. ",
            "This check is performed only the first time a key is encountered ",
            "in a process."
        ),
        &lookup,
        BoolStateOptions::default(),
    )?;
    let compilation_cache_expect_pgle = bool_state(
        config,
        "jax_compilation_cache_expect_pgle",
        false,
        concat!(
            "If set to True, compilation cache entries that were compiled with ",
            "profile data (i.e. PGLE was enabled and the requisite number of ",
            "executions were profiled) will be preferentially loaded, even if ",
            "PGLE is not currently enabled. A warning will be printed when no ",
            "preferred cache entry is found."
        ),
        &lookup,
        BoolStateOptions::default(),
    )?;
    let compilation_cache_max_size = int_state(
        config,
        "jax_compilation_cache_max_size",
        BigInt::from(-1),
        concat!(
            "The maximum size (in bytes) allowed for the persistent compilation ",
            "cache. When set, the least recently accessed cache entry(s) ",
            "will be deleted once the total cache directory size ",
            "exceeds the specified limit. ",
            "Caching will be disabled if this value is set to 0. A ",
            "special value of -1 indicates no limit, allowing the cache ",
            "size to grow indefinitely."
        ),
        &lookup,
        IntStateOptions::default(),
    )?;
    let remove_custom_partitioning_ptr_from_cache_key = bool_state(
        config,
        "jax_remove_custom_partitioning_ptr_from_cache_key",
        false,
        concat!(
            "If set to True, remove the custom partitioning pointer ",
            "present in the precompiled stableHLO before hashing  ",
            "during cache key computation. This is a potentially ",
            "unsafe flag to set and only users who are sure of ",
            "what they are trying to achieve should set it."
        ),
        &lookup,
        BoolStateOptions::default(),
    )?;
    Ok(CompilationCacheStates {
        enable_pgle,
        pgle_profiling_runs,
        pgle_aggregation_percentile,
        enable_compilation_cache,
        compilation_cache_dir,
        compilation_cache_check_contents,
        compilation_cache_expect_pgle,
        compilation_cache_max_size,
        remove_custom_partitioning_ptr_from_cache_key,
    })
}
/// Error-checking configuration declarations after the dtype modes.
pub struct ErrorCheckingStates<P: NativeConfigProvider> {
    pub disallow_mesh_context_manager: State<P>,
    pub error_checking_behavior_nan: State<P>,
    pub error_checking_behavior_divide: State<P>,
    pub error_checking_behavior_oob: State<P>,
}

pub fn register_error_checking_states<P>(
    config: &Config<P>,
) -> Result<ErrorCheckingStates<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    P::Value: From<bool> + SourceTruthiness + From<String> + SourceStringStateValue,
{
    register_error_checking_states_from(config, |name| std::env::var(name).ok())
}

pub fn register_error_checking_states_from<P>(
    config: &Config<P>,
    lookup: impl Fn(&str) -> Option<String>,
) -> Result<ErrorCheckingStates<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    P::Value: From<bool> + SourceTruthiness + From<String> + SourceStringStateValue,
{
    let disallow_mesh_context_manager = bool_state(
        config,
        "jax_disallow_mesh_context_manager",
        false,
        concat!(
            "If set to True, trying to use a mesh as a context manager will",
            " result in a RuntimeError."
        ),
        &lookup,
        BoolStateOptions::default(),
    )?;
    let error_checking_behavior_nan = enum_state_values(
        config,
        "jax_error_checking_behavior_nan",
        vec!["ignore".to_owned(), "raise".to_owned()],
        "ignore".to_owned(),
        concat!(
            "Specify the behavior when a NaN is encountered. Options are \"ignore\"",
            " or \"raise\"."
        ),
        &lookup,
        EnumStateOptions {
            include_in_jit_key: true,
            include_in_trace_context: true,
            ..Default::default()
        },
    )?;
    let error_checking_behavior_divide = enum_state_values(
        config,
        "jax_error_checking_behavior_divide",
        vec!["ignore".to_owned(), "raise".to_owned()],
        "ignore".to_owned(),
        concat!(
            "Specify the behavior when a divide by zero is encountered. Options are",
            " \"ignore\" or \"raise\"."
        ),
        &lookup,
        EnumStateOptions {
            include_in_jit_key: true,
            include_in_trace_context: true,
            ..Default::default()
        },
    )?;
    let error_checking_behavior_oob = enum_state_values(
        config,
        "jax_error_checking_behavior_oob",
        vec!["ignore".to_owned(), "raise".to_owned()],
        "ignore".to_owned(),
        concat!(
            "Specify the behavior when an out of bounds access is encountered.",
            " Options are \"ignore\" or \"raise\"."
        ),
        &lookup,
        EnumStateOptions {
            include_in_jit_key: true,
            include_in_trace_context: true,
            ..Default::default()
        },
    )?;
    Ok(ErrorCheckingStates {
        disallow_mesh_context_manager,
        error_checking_behavior_nan,
        error_checking_behavior_divide,
        error_checking_behavior_oob,
    })
}

/// NumPy promotion and matrix-multiplication precision declarations.
pub struct NumpyStates<P: NativeConfigProvider> {
    pub numpy_rank_promotion: State<P>,
    pub auto_pcast: State<P>,
    pub default_matmul_precision: State<P>,
}

pub fn register_numpy_states<P>(config: &Config<P>) -> Result<NumpyStates<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    P::Value: From<bool>
        + SourceTruthiness
        + From<String>
        + SourceStringStateValue
        + SourceOptionalStringStateValue,
{
    register_numpy_states_from(config, |name| std::env::var(name).ok())
}

pub fn register_numpy_states_from<P>(
    config: &Config<P>,
    lookup: impl Fn(&str) -> Option<String>,
) -> Result<NumpyStates<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    P::Value: From<bool>
        + SourceTruthiness
        + From<String>
        + SourceStringStateValue
        + SourceOptionalStringStateValue,
{
    let numpy_rank_promotion = enum_state_values(
        config,
        "jax_numpy_rank_promotion",
        vec!["allow".to_owned(), "warn".to_owned(), "raise".to_owned()],
        "allow".to_owned(),
        concat!(
            "Control NumPy-style automatic rank promotion broadcasting ",
            "(\"allow\", \"warn\", or \"raise\")."
        ),
        &lookup,
        EnumStateOptions {
            include_in_jit_key: true,
            include_in_trace_context: true,
            ..Default::default()
        },
    )?;
    let auto_pcast = bool_state(
        config,
        "jax_auto_pcast",
        true,
        "If True, automatically insert `pvary` to match VMAs on simple ops.",
        &lookup,
        BoolStateOptions {
            include_in_jit_key: true,
            include_in_trace_context: true,
            ..Default::default()
        },
    )?;
    let default_matmul_precision = optional_enum_state_values(
        config,
        "jax_default_matmul_precision",
        vec![
            "default".to_owned(),
            "high".to_owned(),
            "highest".to_owned(),
            "bfloat16".to_owned(),
            "tensorfloat32".to_owned(),
            "float32".to_owned(),
            "ANY_F8_ANY_F8_F32".to_owned(),
            "ANY_F8_ANY_F8_F32_FAST_ACCUM".to_owned(),
            "ANY_F8_ANY_F8_ANY".to_owned(),
            "ANY_F8_ANY_F8_ANY_FAST_ACCUM".to_owned(),
            "F16_F16_F16".to_owned(),
            "F16_F16_F32".to_owned(),
            "BF16_BF16_BF16".to_owned(),
            "BF16_BF16_F32".to_owned(),
            "BF16_BF16_F32_X3".to_owned(),
            "BF16_BF16_F32_X6".to_owned(),
            "BF16_BF16_F32_X9".to_owned(),
            "F8E4M3FN_F8E4M3FN_F32_X3".to_owned(),
            "F8E4M3FN_F8E4M3FN_F32_X4".to_owned(),
            "TF32_TF32_F32".to_owned(),
            "TF32_TF32_F32_X3".to_owned(),
            "F32_F32_F32".to_owned(),
            "F64_F64_F64".to_owned(),
        ],
        None,
        concat!(
            "Control the default matmul and conv precision for 32bit inputs.\n\n",
            "Some platforms, like TPU, offer configurable precision levels for ",
            "matrix multiplication and convolution computations, trading off ",
            "accuracy for speed. The precision can be controlled for each ",
            "operation; for example, see the :func:`jax.lax.conv_general_dilated` ",
            "and :func:`jax.lax.dot` docstrings. But it can be useful to control ",
            "the default behavior obtained when an operation is not given a ",
            "specific precision.\n\n",
            "This option can be used to control the default precision ",
            "level for computations involved in matrix multiplication and ",
            "convolution on 32bit inputs. The levels roughly describe the ",
            "precision at which scalar products are computed. The 'bfloat16' ",
            "option is the fastest and least precise; 'float32' is similar to ",
            "full float32 precision; 'tensorfloat32' is intermediate.\n\n",
            "This parameter can also be used to specify an accumulation ",
            "\"algorithm\" for functions that perform matrix multiplications, like ",
            ":func:`jax.lax.dot`. To specify an algorithm, set this option to ",
            "the name of a :class:`~jax.lax.DotAlgorithmPreset`.\n\n"
        ),
        &lookup,
        OptionalEnumStateOptions {
            include_in_jit_key: true,
            include_in_trace_context: true,
            ..Default::default()
        },
    )?;
    Ok(NumpyStates {
        numpy_rank_promotion,
        auto_pcast,
        default_matmul_precision,
    })
}
/// Runtime and lowering configuration declarations from `allow_f16_reductions`
/// through `jax_xla_profile_version`, registered in source order.
pub struct RuntimeStates<P: NativeConfigProvider> {
    pub allow_f16_reductions: State<P>,
    pub traceback_filtering: State<P>,
    pub use_emit_pipeline_primitive: State<P>,
    pub bcoo_cusparse_lowering: State<P>,
    pub eager_constant_folding: State<P>,
    pub enable_remat_opt_pass: State<P>,
    pub no_tracing: State<P>,
    pub no_execution: State<P>,
    pub disable_vmap_shmap_error: State<P>,
    pub mutable_array_checks: State<P>,
    pub disable_bwd_checks: State<P>,
    pub use_rgv3: State<P>,
    pub xla_runtime_errors: State<P>,
    pub jax_xla_profile_version: State<P>,
}

pub fn register_runtime_states<P>(
    config: &Config<P>,
) -> Result<RuntimeStates<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    P::Value: From<bool>
        + SourceTruthiness
        + From<BigInt>
        + SourceNumericValue
        + From<String>
        + SourceStringStateValue,
{
    register_runtime_states_from(config, |name| std::env::var(name).ok())
}

pub fn register_runtime_states_from<P>(
    config: &Config<P>,
    lookup: impl Fn(&str) -> Option<String>,
) -> Result<RuntimeStates<P>, ConfigError<P::Error>>
where
    P: NativeConfigProvider,
    P::Value: From<bool>
        + SourceTruthiness
        + From<BigInt>
        + SourceNumericValue
        + From<String>
        + SourceStringStateValue,
{
    let allow_f16_reductions = bool_state(
        config,
        "jax_allow_f16_reductions",
        true,
        concat!(
            "If False, `reduce_sum` on `f16` or `bf16` inputs will raise an error.",
            "Defaults to True."
        ),
        &lookup,
        BoolStateOptions {
            include_in_jit_key: true,
            include_in_trace_context: true,
            include_in_jaxpr_eqn_ctx: true,
            ..Default::default()
        },
    )?;
    let traceback_filtering = enum_state_values(
        config,
        "jax_traceback_filtering",
        vec![
            "off".to_owned(),
            "tracebackhide".to_owned(),
            "remove_frames".to_owned(),
            "quiet_remove_frames".to_owned(),
            "auto".to_owned(),
        ],
        "auto".to_owned(),
        concat!(
            "Controls how JAX filters internal frames out of tracebacks. Valid values are:\n",
            "- ``off``: disables traceback filtering.\n",
            "- ``auto``: use ``tracebackhide`` if running under a sufficiently ",
            "new IPython, or ``remove_frames`` otherwise.\n",
            "- ``tracebackhide``: adds ``__tracebackhide__`` annotations to ",
            "hidden stack frames, which some traceback printers support.\n",
            "- ``remove_frames``: removes hidden frames from tracebacks, and adds ",
            "the unfiltered traceback as a ``__cause__`` of the exception.\n",
            "- ``quiet_remove_frames``: removes hidden frames from tracebacks, and adds ",
            "a brief message (to the ``__cause__`` of the exception) describing that this has ",
            "happened.\n\n"
        ),
        &lookup,
        EnumStateOptions::default(),
    )?;
    let use_emit_pipeline_primitive = bool_state(
        config,
        "jax_use_emit_pipeline_primitive",
        false,
        "Controls whether to use the emit_pipeline primitive.",
        &lookup,
        BoolStateOptions {
            include_in_jit_key: true,
            include_in_trace_context: true,
            ..Default::default()
        },
    )?;
    let bcoo_cusparse_lowering = bool_state(
        config,
        "jax_bcoo_cusparse_lowering",
        false,
        "Enables lowering BCOO ops to cuSparse.",
        &lookup,
        BoolStateOptions::default(),
    )?;
    let eager_constant_folding = bool_state(
        config,
        "eager_constant_folding",
        false,
        "Attempt constant folding during staging.",
        &lookup,
        BoolStateOptions {
            include_in_jit_key: true,
            include_in_trace_context: true,
            ..Default::default()
        },
    )?;
    let enable_remat_opt_pass = bool_state(
        config,
        "jax_compiler_enable_remat_pass",
        true,
        concat!(
            "Config to enable / disable the rematerialization HLO pass. ",
            "Useful to allow XLA to automatically trade off memory and ",
            "compute when encountering OOM errors. However, you are ",
            "likely to get better results manually with jax.checkpoint"
        ),
        &lookup,
        BoolStateOptions::default(),
    )?;
    let no_tracing = bool_state(
        config,
        "jax_no_tracing",
        false,
        "Disallow tracing for JIT compilation.",
        &lookup,
        BoolStateOptions::default(),
    )?;
    let no_execution = bool_state(
        config,
        "jax_no_execution",
        false,
        "Disallow JAX executions.",
        &lookup,
        BoolStateOptions {
            include_in_jit_key: true,
            include_in_trace_context: true,
            ..Default::default()
        },
    )?;
    let disable_vmap_shmap_error = bool_state(
        config,
        "jax_disable_vmap_shmap_error",
        false,
        "Temporary workaround to disable an error check in vmap-of-shmap.",
        &lookup,
        BoolStateOptions::default(),
    )?;
    let mutable_array_checks = bool_state(
        config,
        "jax_mutable_array_checks",
        true,
        "Enable error checks for mutable arrays that rule out aliasing.",
        &lookup,
        BoolStateOptions {
            upgrade: true,
            include_in_trace_context: true,
            ..Default::default()
        },
    )?;
    let disable_bwd_checks = bool_state(
        config,
        "jax_disable_bwd_checks",
        false,
        "Disables all bwd pass checks",
        &lookup,
        BoolStateOptions {
            upgrade: true,
            ..Default::default()
        },
    )?;
    let use_rgv3 = bool_state(
        config,
        "jax_use_rgv3",
        true,
        concat!(
            "Whether to use StableHLO RGV3 (mesh-axes based replica groups) during",
            " shard_map lowering."
        ),
        &lookup,
        BoolStateOptions::default(),
    )?;
    let xla_runtime_errors = bool_state(
        config,
        "jax_experimental_unsafe_xla_runtime_errors",
        false,
        concat!(
            "Enable XLA runtime errors for jax.experimental.checkify.checks ",
            "on CPU and GPU. These errors are async, might get lost and are not ",
            "very readable. But, they crash the computation and enable you to ",
            "write jittable checks without needing to checkify. Does not work ",
            "under pmap/pjit."
        ),
        &lookup,
        BoolStateOptions::default(),
    )?;
    let jax_xla_profile_version = int_state(
        config,
        "jax_xla_profile_version",
        BigInt::from(0),
        concat!(
            "Optional profile version for XLA compilation. This is meaningful ",
            "only when XLA is configured to support the remote compilation ",
            "profile feature."
        ),
        &lookup,
        IntStateOptions {
            include_in_jit_key: true,
            include_in_trace_context: true,
            ..Default::default()
        },
    )?;
    Ok(RuntimeStates {
        allow_f16_reductions,
        traceback_filtering,
        use_emit_pipeline_primitive,
        bcoo_cusparse_lowering,
        eager_constant_folding,
        enable_remat_opt_pass,
        no_tracing,
        no_execution,
        disable_vmap_shmap_error,
        mutable_array_checks,
        disable_bwd_checks,
        use_rgv3,
        xla_runtime_errors,
        jax_xla_profile_version,
    })
}
