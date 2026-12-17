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
