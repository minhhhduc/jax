//! JAX 0.12.1 explicit same-name re-exports in modules with Rust export registries.
//! R-24 maps PyTree to RustTree. These checks cover discovery, not execution.
macro_rules! exports {
    ($test:ident, $has:path, $names:literal) => {
        #[test]
        fn $test() {
            let missing: Vec<_> = $names
                .split_ascii_whitespace()
                .filter(|name| !$has(name))
                .collect();
            assert!(
                missing.is_empty(),
                "missing from {}: {missing:?}",
                stringify!($has)
            );
        }
    };
}
exports!(
    jax,
    jax::has_jax_export,
    "Array tree typing config enable_checks enable_x64 debug_key_reuse check_tracer_leaks
     checking_leaks enable_custom_prng softmax_custom_jvp debug_nans debug_infs log_compiles
     no_tracing no_execution explain_cache_misses default_device default_matmul_precision
     default_prng_impl numpy_dtype_promotion numpy_rank_promotion allow_f16_reductions
     jax2tf_associative_scan_reductions legacy_prng_key threefry_partitionable
     array_garbage_collection_guard transfer_guard transfer_guard_host_to_device
     transfer_guard_device_to_device transfer_guard_device_to_host make_user_context
     remove_size_one_mesh_axis_from_type thread_guard auto_pcast print_environment_info typeof
     ensure_compile_time_eval ShapeDtypeStruct CompilerEffortLevel effects_barrier
     block_until_ready clear_caches copy_to_host_async device_get device_put disable_jit
     eval_shape fwd_and_bwd grad hessian jacobian jacfwd jacrev jit Inline jvp linearize
     linear_transpose live_arrays make_jaxpr named_call named_scope value_and_grad vjp vmap
     checkpoint checkpoint_policies remat closure_convert custom_gradient custom_jvp custom_vjp
     float0 default_backend device_count devices host_count host_id host_ids local_device_count
     local_devices process_count process_index process_indices pmap pure_callback ds
     NamedSharding make_mesh set_mesh get_mesh use_abstract_mesh get_abstract_mesh P reshard
     shard_map smap new_ref empty_ref free_ref freeze Ref make_array_from_single_device_arrays
     make_array_from_callback make_array_from_process_local_data custom_derivatives
     custom_batching api_util avals distributed debug dlpack dtypes errors export ffi image lax
     lib monitoring nn numpy ops profiler random scipy sharding stages tree_util Shard"
);
exports!(
    jax_ad_checkpoint,
    jax::ad_checkpoint::has_ad_checkpoint_export,
    "checkpoint_policies checkpoint_name checkpoint_name_fwd name_p print_saved_residuals
     Recompute Saveable Offloadable"
);
exports!(
    jax_api_util,
    jax::api_util::has_api_util_export,
    "shaped_abstractify argnums_partial debug_info donation_vector flatten_axes flatten_fun
     flatten_fun_nokwargs rebase_donate_argnums safe_map"
);
exports!(
    jax_avals,
    jax::avals::has_avals_export,
    "AvalDType MeshAxis bf16 bool_ c64 c128 f16 f32 f64 float0 i2 i4 i8 i16 i32 i64 u2 u4 u8 u16
     u32 u64"
);
exports!(
    jax_core,
    jax::core::has_core_export,
    "AbstractValue Atom ParamDict ShapedArray Trace Tracer Value ensure_compile_time_eval
     eval_context eval_jaxpr max_dim min_dim"
);
exports!(
    jax_custom_batching,
    jax::custom_batching::has_custom_batching_export,
    "custom_vmap sequential_vmap"
);
exports!(
    jax_custom_derivatives,
    jax::custom_derivatives::has_custom_derivatives_export,
    "closure_convert custom_gradient custom_jvp custom_jvp_call_p custom_vjp custom_vjp_call_p
     custom_vjp_primal_tree_values CustomVJPPrimal linear_call remat_opt_p SymbolicZero
     zero_from_primal"
);
exports!(
    jax_distributed,
    jax::distributed::has_distributed_export,
    "initialize is_initialized shutdown"
);
exports!(
    jax_dlpack,
    jax::dlpack::has_dlpack_export,
    "from_dlpack is_supported_dtype"
);
exports!(
    jax_dtypes,
    jax::dtypes::has_dtypes_export,
    "bfloat16 itemsize_bits canonicalize_dtype"
);
exports!(
    jax_errors,
    jax::errors::has_errors_export,
    "InconclusiveDimensionOperation JaxprTypeError JAXTypeError JAXIndexError
     ConcretizationTypeError NonConcreteBooleanIndexError TracerArrayConversionError
     TracerBoolConversionError TracerIntegerConversionError UnexpectedTracerError KeyReuseError"
);
exports!(
    jax_experimental,
    jax::experimental::has_experimental_export,
    "io_callback primal_tangent_dtype EArray"
);
exports!(
    jax_experimental_hijax,
    jax::experimental::hijax::has_hijax_export,
    "Zero AbstractValue ShapedArray aval_method aval_property GradAccum NullAccum RefAccum
     ValAccum instantiate_zeros is_undefined_primal control_flow_allowed_effects HiPrim HiPspec
     HiType MappingSpec bdims_at_front jvp_from_lin linearize_from_jvp register_hitype
     unmap_avals vjp_from_jvp vjp_from_lin vmap_rule AbstractRef TransformedRef"
);
exports!(
    jax_experimental_jax2tf,
    jax::experimental::jax2tf::has_jax2tf_export,
    "convert eval_polymorphic_shape dtype_of_val split_to_logical_devices DisabledSafetyCheck
     PolyShape call_tf"
);
exports!(
    jax_experimental_thunky,
    jax::experimental::thunky::has_thunky_export,
    "all_gather_p all_gather all_reduce_p all_reduce all_to_all_p all_to_all async_done_p
     async_done async_start_p async_start call_jax_p call_jax call_thunky_p collective_group_p
     collective_group collective_permute_p collective_permute cond_p cond copy_p copy
     custom_call_p custom_call jit memset_p memset memzero_p memzero ptx_kernel_p ptx_kernel
     reduce_scatter_p reduce_scatter switch while_loop while_p"
);
exports!(
    jax_extend,
    jax::extend::has_extend_export,
    "backend core linear_util lowering mlir pallas random sharding source_info_util xla"
);
exports!(
    jax_extend_core,
    jax::extend::core::has_core_export,
    "array_types AbstractToken DebugInfo DropVar Effect Effects InconclusiveDimensionOperation
     Jaxpr JaxprEqn JaxprTypeError Literal Primitive Token TraceTag Var check_jaxpr
     concrete_or_error find_top_trace gensym get_opaque_trace_state jaxpr_as_fun jaxprs_in_params
     mapped_aval new_jaxpr_eqn no_effects primal_dtype_to_tangent_dtype set_current_trace
     subjaxprs take_current_trace unmapped_aval valid_jaxtype create_call_primitive
     eval_jaxpr_transpose register_call_primitive_rules primitives"
);
exports!(
    jax_extend_core_primitives,
    jax::extend::core::primitives::has_primitive_export,
    "name_p remat_p stop_gradient_p call_p closed_call_p create_call_primitive
     eval_jaxpr_transpose register_call_primitive_rules custom_jvp_call_p custom_vjp_call_p
     device_put_p add_jaxvals_p custom_lin_p abs_p acos_p acosh_p add_p after_all_p and_p
     argmax_p argmin_p asin_p asinh_p atan_p atan2_p atanh_p bitcast_convert_type_p
     broadcast_in_dim_p cbrt_p ceil_p clamp_p clz_p complex_p concatenate_p conj_p
     convert_element_type_p copy_p cos_p cosh_p create_token_p div_p dot_general_p eq_p eq_to_p
     exp_p exp2_p expm1_p floor_p fma_p fmuladd_p ge_p gt_p imag_p integer_pow_p iota_p
     is_finite_p le_p le_to_p log1p_p log2_p log_p logistic_p lt_p lt_to_p max_p min_p mul_p ne_p
     neg_p nextafter_p not_p one_minus_square_p or_p pad_p polynomial_p population_count_p pow_p
     real_p reduce_and_p reduce_max_p reduce_min_p reduce_or_p reduce_p reduce_precision_p
     reduce_prod_p reduce_sum_p reduce_xor_p rem_p reshape_p rev_p rng_bit_generator_p
     rng_uniform_p round_p rsqrt_p select_n_p shift_left_p shift_right_arithmetic_p
     shift_right_logical_p sign_p sin_p sinh_p sort_p sqrt_p square_p squeeze_p sub_p tan_p
     tanh_p top_k_p transpose_p xor_p empty2_p bessel_i0e_p bessel_i1e_p digamma_p erfc_p
     erf_inv_p erf_p igammac_p igamma_grad_a_p igamma_p lgamma_p polygamma_p
     regularized_incomplete_beta_p zeta_p dynamic_slice_p dynamic_update_slice_p gather_p
     scatter_add_p scatter_max_p scatter_min_p scatter_mul_p scatter_p slice_p
     conv_general_dilated_p reduce_window_max_p reduce_window_min_p reduce_window_p
     reduce_window_sum_p select_and_gather_add_p select_and_scatter_p select_and_scatter_add_p
     cond_p cumlogsumexp_p cummax_p cummin_p cumprod_p cumsum_p linear_solve_p scan_p while_p
     fft_p all_gather_p all_to_all_p axis_index_p pmax_p pmin_p ppermute_p psum_p
     ragged_all_to_all_p approx_top_k_p exp2m1_p log2p1_p acospi_p asinpi_p atan2pi_p atanpi_p
     cospi_p sinpi_p tanpi_p cholesky_p eig_p eigh_p hessenberg_p lu_p householder_product_p qr_p
     svd_p triangular_solve_p tridiagonal_p tridiagonal_solve_p schur_p jit_p
     sharding_constraint_p random_bits_p random_fold_in_p random_seed_p random_split_p
     threefry2x32_p random_gamma_p get_p swap_p"
);
exports!(
    jax_extend_mlir,
    jax::extend::mlir::has_mlir_export,
    "lower_with_sharding_in_types"
);
exports!(
    jax_extend_pallas,
    jax::extend::pallas::has_pallas_export,
    "GridMapping register_lowering_rule"
);
exports!(
    jax_ffi,
    jax::ffi::has_ffi_export,
    "build_ffi_lowering_function ffi_call ffi_lowering include_dir pycapsule register_ffi_target
     register_ffi_type_id register_ffi_type register_ffi_target_as_batch_partitionable
     abstract_token"
);
exports!(
    jax_flatten_util,
    jax::flatten_util::has_flatten_util_export,
    "ravel_rusttree"
);
exports!(
    jax_image,
    jax::image::has_image_export,
    "resize ResizeMethod scale_and_translate"
);
exports!(
    jax_interpreters_ad,
    jax::interpreters::ad::has_ad_export,
    "JVPTrace JVPTracer UndefinedPrimal Zero add_jaxvals add_jaxvals_p add_tangents backward_pass
     defbilinear defjvp defjvp2 deflinear deflinear2 get_primitive_transpose instantiate_zeros
     is_undefined_primal jvp jvp_jaxpr linearize primitive_jvps primitive_transposes
     zeros_like_aval"
);
exports!(
    jax_interpreters_batching,
    jax::interpreters::batching::has_batching_export,
    "axis_primitive_batchers batch_jaxpr_axes batch_subtrace bdim_at_front broadcast
     defbroadcasting defreducer defvectorized fancy_primitive_batchers primitive_batchers
     register_vmappable unregister_vmappable zero_if_mapped"
);
exports!(
    jax_interpreters_mlir,
    jax::interpreters::mlir::has_mlir_export,
    "AxisContext ConstantHandler DEVICE_TO_DEVICE_TYPE LoweringParameters LoweringResult
     LoweringRule LoweringRuleContext ModuleContext RECV_FROM_HOST_TYPE SEND_TO_HOST_TYPE
     ShapePolyLoweringState Token TokenSet Value aval_to_ir_type aval_to_ir_types
     core_call_lowering dense_int_array dense_int_elements dtype_to_ir_type flatten_ir_types
     flatten_ir_values ir_tree_registry i32_attr i64_attr ir ir_attribute ir_constant
     ir_constants ir_type_handlers jaxpr_subcomp lower_fun lower_jaxpr_to_fun
     lower_jaxpr_to_module make_ir_context merge_mlir_modules module_to_bytecode module_to_string
     register_constant_handler register_lowering shape_tensor token_type
     unflatten_ir_values_like_types Mesh MeshAxisName SPMDAxisContext ShardingContext
     lowerable_effects emit_python_callback"
);
exports!(
    jax_interpreters_partial_eval,
    jax::interpreters::partial_eval::has_partial_eval_export,
    "DynamicJaxprTracer JaxprTracer PartialVal Val abstract_eval_fun close_jaxpr
     convert_constvars_jaxpr custom_partial_eval_rules dce_jaxpr dce_jaxpr_call_rule
     dce_jaxpr_closed_call_rule dce_jaxpr_consts dce_rules lower_jaxpr lower_jaxpr2
     move_binders_to_back new_eqn_recipe partial_eval_jaxpr_custom_rules
     partial_eval_jaxpr_nounits prune_closed_jaxpr_outputs trace_to_jaxpr_dynamic
     trace_to_jaxpr_nounits"
);
exports!(
    jax_interpreters_pxla,
    jax::interpreters::pxla::has_pxla_export,
    "create_compile_options"
);
exports!(
    jax_interpreters_xla,
    jax::interpreters::xla::has_xla_export,
    "apply_primitive"
);
exports!(
    jax_lax,
    jax::lax::has_lax_public_export,
    "DotDimensionNumbers RaggedDotDimensionNumbers AccuracyMode Tolerance Precision PrecisionLike
     DotAlgorithm DotAlgorithmPreset RandomAlgorithm RoundingMethod abs abs_p acos acos_p acosh
     acosh_p add add_p after_all after_all_p and_p argmax argmax_p argmin argmin_p asin asin_p
     asinh asinh_p atan atan_p atan2 atan2_p atanh atanh_p batch_matmul bitcast_convert_type
     bitcast_convert_type_p bitwise_and bitwise_not bitwise_or bitwise_xor broadcast
     broadcast_like broadcast_in_dim broadcast_in_dim_p broadcast_shapes broadcast_to_rank
     broadcasted_iota cbrt cbrt_p ceil ceil_p clamp clamp_p clz clz_p collapse complex complex_p
     composite concatenate concatenate_p conj conj_p convert_element_type convert_element_type_p
     copy_p cos dce_sink cos_p cosh cosh_p create_token create_token_p div div_p dot dot_general
     dot_general_p dtype eq eq_p eq_to_p exp exp_p exp2 exp2_p expand_dims expm1 expm1_p floor
     floor_p fma fma_p fmuladd fmuladd_p full full_like ge ge_p gt gt_p imag imag_p integer_pow
     integer_pow_p iota iota_p is_finite is_finite_p le le_p le_to_p log log1p log1p_p log2
     log2_p log_p logistic logistic_p lt lt_p lt_to_p max max_p min min_p mul mul_p mulhi mulhi_p
     ne ne_p neg neg_p nextafter nextafter_p not_p one_minus_square one_minus_square_p
     optimization_barrier optimization_barrier_p or_p pad pad_p padtype_to_pads polynomial
     polynomial_p population_count population_count_p pow pow_p ragged_dot ragged_dot_general
     real real_p reciprocal reduce reduce_and reduce_and_p reduce_max reduce_max_p reduce_min
     reduce_min_p reduce_or reduce_or_p reduce_p reduce_precision reduce_precision_p reduce_prod
     reduce_prod_p reduce_sum reduce_sum_p reduce_xor reduce_xor_p rem rem_p reshape reshape_p
     rev rev_p rng_bit_generator rng_bit_generator_p rng_uniform rng_uniform_p round round_p
     rsqrt rsqrt_p select select_n select_n_p shape_as_value shift_left shift_left_p
     shift_right_arithmetic shift_right_arithmetic_p shift_right_logical shift_right_logical_p
     sign sign_p sin sin_p sinh sinh_p sort sort_key_val sort_p stage stage_p split split_p sqrt
     sqrt_p square square_p squeeze squeeze_p stack stack_p stop_gradient sub sub_p tan tan_p
     tanh tanh_p tile tile_p top_k top_k_p transpose transpose_p unstack unstack_p xor_p empty
     bessel_i0e bessel_i0e_p bessel_i1e bessel_i1e_p betainc digamma digamma_p erf erfc erfc_p
     erf_inv erf_inv_p erf_p igamma igammac igammac_p igamma_grad_a igamma_grad_a_p igamma_p
     lgamma lgamma_p polygamma polygamma_p random_gamma_grad regularized_incomplete_beta_p zeta
     zeta_p GatherDimensionNumbers GatherScatterMode ScatterDimensionNumbers dynamic_index_in_dim
     dynamic_slice dynamic_slice_in_dim dynamic_slice_p dynamic_update_index_in_dim
     dynamic_update_slice dynamic_update_slice_in_dim dynamic_update_slice_p gather gather_p
     index_in_dim index_take scatter scatter_apply scatter_add scatter_add_p scatter_max
     scatter_max_p scatter_min scatter_min_p scatter_mul scatter_mul_p scatter_p scatter_sub
     scatter_sub_p slice slice_in_dim slice_p ConvDimensionNumbers
     ConvGeneralDilatedDimensionNumbers conv conv_dimension_numbers conv_general_dilated
     conv_general_dilated_p conv_general_permutations conv_general_shape_tuple conv_shape_tuple
     conv_transpose conv_transpose_shape_tuple conv_with_general_padding reduce_window
     reduce_window_max_p reduce_window_min_p reduce_window_p reduce_window_shape_tuple
     reduce_window_sum_p select_and_gather_add_p select_and_scatter_p select_and_scatter_add_p
     associative_scan cond cond_p cumlogsumexp cumlogsumexp_p cummax cummax_p cummin cummin_p
     cumprod cumprod_p cumsum cumsum_p custom_linear_solve custom_root fori_loop linear_solve_p
     map scan scan_p switch while_loop while_p platform_dependent fft fft_p FftType all_gather
     pcast all_gather_p all_to_all all_to_all_p axis_index axis_index_p axis_size pbroadcast pmax
     pmax_p pmean pmin pmin_p ppermute ppermute_p pshuffle psum psum_p psum_scatter
     psum_scatter_start pswapaxes ragged_all_to_all ragged_all_to_all_p
     conv_general_dilated_local conv_general_dilated_patches approx_max_k approx_min_k
     approx_top_k_p stop_gradient_p linalg with_sharding_constraint sharding_constraint_p
     device_put_p scaled_dot exp2m1 exp2m1_p log2p1 log2p1_p acospi acospi_p asinpi asinpi_p
     atan2pi atan2pi_p atanpi atanpi_p cospi cospi_p sinpi sinpi_p tanpi tanpi_p"
);
exports!(
    jax_lax_linalg,
    jax::lax::linalg::has_linalg_export,
    "cholesky cholesky_p cholesky_update cholesky_update_p EigImplementation eig eig_p eigh
     EighImplementation eigh_p hessenberg hessenberg_p householder_product householder_product_p
     lu lu_p lu_pivots_to_permutation lu_pivots_to_permutation_p ormqr ormqr_p qr qr_p schur
     schur_p svd svd_p SvdAlgorithm symmetric_product symmetric_product_p triangular_solve
     triangular_solve_p tridiagonal tridiagonal_p tridiagonal_solve tridiagonal_solve_p qdwh"
);
exports!(
    jax_monitoring,
    jax::monitoring::has_monitoring_export,
    "clear_event_listeners record_event_duration_secs record_event_time_span record_event
     record_scalar register_event_duration_secs_listener register_event_listener
     register_event_time_span_listener register_scalar_listener
     unregister_event_duration_listener unregister_event_listener
     unregister_event_time_span_listener unregister_scalar_listener"
);
exports!(
    jax_nn,
    jax::nn::has_nn_export,
    "tanh initializers celu elu gelu glu hard_sigmoid hard_silu hard_swish hard_tanh leaky_relu
     log_sigmoid log_softmax logmeanexp logsumexp standardize one_hot relu identity relu6
     dot_product_attention get_scaled_dot_general_config scaled_dot_general scaled_matmul selu
     sigmoid soft_sign softmax softplus sparse_plus sparse_sigmoid silu swish squareplus mish
     log1mexp"
);
exports!(
    jax_nn_initializers,
    jax::nn::initializers::has_initializer_export,
    "constant Initializer delta_orthogonal glorot_normal glorot_uniform he_normal he_uniform
     kaiming_normal kaiming_uniform lecun_normal lecun_uniform normal ones orthogonal
     truncated_normal uniform variance_scaling xavier_normal xavier_uniform zeros"
);
exports!(
    jax_numpy_linalg,
    jax::numpy::linalg::has_linalg_export,
    "cholesky cond cross det diagonal eig eigh eigvals eigvalsh inv lstsq matmul matrix_norm
     matrix_power matrix_rank matrix_transpose multi_dot norm outer pinv qr slogdet solve svd
     svdvals tensordot tensorinv tensorsolve trace vector_norm vecdot"
);
exports!(
    jax_ops,
    jax::ops::has_ops_export,
    "segment_sum segment_prod segment_min segment_max"
);
exports!(
    jax_pallas,
    jax::pallas::has_pallas_export,
    "BlockDim Blocked BlockSpec BoundedSlice Buffered CompilerParams CostEstimate debug_check
     Element enable_debug_checks enable_poison_buffers Indirect lower_as_mlir MemoryRef
     MemorySpace no_block_spec pad_ref pallas_export_experimental RevisitMode semaphore Squeezed
     squeezed estimate_cost empty empty_like empty_ref_like kernel loop select_ref when
     with_scoped pallas_call debug_print delay get_global multiple_of num_programs program_id
     run_scoped semaphore_read semaphore_signal semaphore_wait align_to cdiv next_power_of_2
     strides_from_shape run_state ds dslice Slice broadcast_to"
);
exports!(
    jax_pallas_fuser,
    jax::pallas::fuser::has_fuser_export,
    "BlockIndexTransform get_fusion_values get_stateful_input_fusion_values
     get_stateful_output_fusion_values make_scalar_prefetch_handler pull_block_spec
     push_block_spec push_pull_block_spec evaluate custom_fusion block_spec_with_prefetch
     filter_no_block_specs fusible Fusion fuse"
);
exports!(
    jax_pallas_mosaic_gpu,
    jax::pallas::mosaic_gpu::has_mosaic_gpu_export,
    "alloc_semaphore Barrier BlockSpec cluster_ref ClusterBarrier CompilerParams im2col_ref
     kernel Layout layout_cast MemorySpace Mesh multicast_ref PeerMemRef RefUnion remote_ref
     SemaphoreType SwizzleTransform TilingTransform TMEMLayout TraceScope TryClusterCancelResult
     WarpMesh WGMMAAccumulatorRef dynamic_scheduling_loop find_swizzle
     format_tcgen05_sparse_metadata nd_loop NDLoopInfo planar_snake warp_map
     force_gpu_interpret_mode InterpretGPUParams set_gpu_interpret_mode emit_pipeline
     emit_pipeline_warp_specialized PipelinePipeline async_copy_scales_to_tmem
     async_copy_smem_to_tmem async_copy_sparse_metadata_to_tmem async_load_tmem async_prefetch
     async_store_smem async_store_tmem atomic_add atomic_and atomic_max atomic_min atomic_or
     atomic_xor barrier_arrive barrier_arrive_and_wait barrier_test barrier_wait broadcasted_iota
     commit_smem commit_smem_to_gmem_group commit_tmem copy_gmem_to_smem copy_smem_to_gmem
     get_barrier_semaphore griddepcontrol_launch_dependents griddepcontrol_wait inline_mgpu load
     max min mma multimem_load_reduce multimem_store print_layout prod query_cluster_cancel
     RefType semaphore_signal semaphore_signal_multicast semaphore_signal_parallel semaphore_wait
     SemaphoreSignal set_max_registers ShapeDtypeStruct store sum tcgen05_commit_arrive
     tcgen05_mma try_cluster_cancel wait_gmem_to_smem wait_load_tmem wait_smem_to_gmem wgmma
     wgmma_accumulator_load wgmma_wait as_torch_kernel Transform LoweringSemantics Replicated
     Tiling CopyPartition OOBFillMode"
);
exports!(
    jax_pallas_tpu,
    jax::pallas::tpu::has_tpu_export,
    "einshape CompilerParams CoreType dma_semaphore GridDimensionSemantics MemorySpace
     PrefetchScalarGridSpec SemaphoreType SideEffectType TensorCoreMesh core_barrier join_bits
     pack_fp6 run_on_first_core split_bits sync_copy unpack_fp6 force_tpu_interpret_mode
     reset_tpu_interpret_mode_state set_tpu_interpret_mode InterpretParams LoweringException
     BufferedRef BufferType emit_pipeline emit_pipeline_with_allocations PipelineStep
     emit_pipeline_with_async_prefetch annotate async_copy async_remote_copy bitcast conv
     get_barrier_semaphore has_memory_space load make_async_copy make_async_remote_copy
     matmul_acc_lhs matmul_lhs_fifo matmul_pop matmul_pop_fifo matmul_push_rhs pack_elementwise
     prng_random_bits prng_seed request_p_state roll stochastic_round store touch trace_value
     unpack_elementwise with_memory_space_constraint sample_block stateful_bernoulli
     stateful_bits stateful_normal stateful_uniform to_pallas_key ChipVersion get_tpu_info
     get_tpu_info_for_chip is_tpu_device Tiling TpuInfo reciprocal"
);
exports!(
    jax_pallas_tpu_sc,
    jax::pallas::tpu_sc::has_tpu_sc_export,
    "get_sparse_core_info Indices ScalarSubcoreMesh SparseCorePushStreamWarning VectorSubcoreMesh
     addupdate addupdate_compressed addupdate_scatter all_reduce_ffs all_reduce_population_count
     bitcast cummax cumsum fetch_and_add load_expanded load_gather pack PackFormat parallel_loop
     scan_count slice_subcore_vmem_from_shared sort_key_val store_compressed store_scatter
     subcore_barrier unpack"
);
exports!(
    jax_profiler,
    jax::profiler::has_profiler_export,
    "ProfileData ProfileEvent ProfileLine ProfileOptions ProfilePlane ProfileSession
     StepTraceAnnotation TraceAnnotation annotate_function device_memory_profile
     export_profile_data register_subprocess save_device_memory_profile start_server start_trace
     stop_server stop_trace trace"
);
exports!(
    jax_random,
    jax::random::has_random_export,
    "Key PRNGKey ball bernoulli binomial beta bits categorical cauchy chisquare choice clone
     dirichlet double_sided_maxwell exponential f fold_in gamma generalized_normal geometric
     gumbel key key_data key_dtype key_impl laplace logistic loggamma lognormal maxwell
     multinomial multivariate_normal normal orthogonal pareto permutation poisson rademacher
     randint random_gamma_p rayleigh split t triangular truncated_normal uniform wald weibull_min
     wrap_key_data"
);
exports!(
    jax_scipy_interpolate,
    jax::scipy::interpolate::has_interpolate_export,
    "RegularGridInterpolator"
);
exports!(
    jax_scipy_linalg,
    jax::scipy::linalg::has_linalg_export,
    "block_diag cholesky cho_factor cho_solve circulant companion convolution_matrix det dft eigh
     eigh_tridiagonal expm expm_frechet fiedler fiedler_companion hadamard helmert hessenberg
     hankel hilbert inv invhilbert invpascal leslie lu lu_factor lu_solve pascal polar qr
     qr_multiply rsf2csf schur sqrtm solve solve_sylvester solve_triangular svd toeplitz funm"
);
exports!(
    jax_scipy_optimize,
    jax::scipy::optimize::has_optimize_export,
    "minimize OptimizeResults"
);
exports!(
    jax_scipy_special,
    jax::scipy::special::has_special_export,
    "bernoulli beta betainc betaln boxcox boxcox1p comb dawsn digamma entr erf erfc erfcinv erfcx
     erfinv exp1 expi expit expn factorial gamma gammainc gammaincc gammainccinv gammaincinv
     gammaln gammasgn hyp1f1 hyp2f1 i0 i0e i1 i1e iv jn kl_div kn log_ndtr log_softmax loggamma
     logit logsumexp multigammaln ndtr ndtri ndtri_exp owens_t poch polygamma rel_entr sici
     softmax spence sph_harm_y wofz xlog1py xlogy yn zeta fresnel"
);
exports!(
    jax_sharding,
    jax::sharding::has_sharding_export,
    "Sharding NamedSharding set_mesh get_mesh make_single_device_sharding
     is_single_device_sharding PartitionSpec UnreducedKind Mesh AbstractDevice AbstractMesh
     AxisType get_abstract_mesh use_abstract_mesh ManualAxisType no_collectives reshard auto_axes
     explicit_axes"
);
exports!(
    jax_stages,
    jax::stages::has_stages_export,
    "Compiled CompilerOptions Lowered Wrapped ArgInfo Traced"
);
exports!(
    jax_test_util,
    jax::test_util::has_test_util_export,
    "check_grads check_jvp check_vjp"
);
exports!(
    jax_tree,
    jax::tree::has_tree_export,
    "all broadcast flatten_with_path flatten leaves_with_path leaves map_with_path map reduce
     reduce_associative static structure transpose unflatten"
);
exports!(
    jax_tree_util,
    jax::tree_util::has_tree_util_export,
    "DictKey FlattenedIndexKey GetAttrKey KeyEntry KeyPath Partial RustTreeDef SequenceKey
     all_leaves default_registry flatten_one_level flatten_one_level_with_keys is_tree_node
     keystr register_dataclass register_rusttree_node_class register_rusttree_node
     register_rusttree_with_keys_class register_rusttree_with_keys register_static tree_all
     tree_broadcast tree_flatten_with_path tree_flatten tree_leaves_with_path tree_leaves
     tree_map_with_path tree_map tree_reduce_associative tree_reduce tree_structure
     tree_transpose tree_unflatten treedef_children treedef_is_leaf treedef_tuple"
);
exports!(
    jax_typing,
    jax::typing::has_typing_export,
    "ArrayLike DTypeLike"
);
