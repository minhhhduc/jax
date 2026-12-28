use num_bigint::BigInt;
use std::cell::Cell;
use std::sync::{Mutex, OnceLock};

static WARNING_TEST_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

fn warning_test_lock() -> std::sync::MutexGuard<'static, ()> {
    WARNING_TEST_LOCK
        .get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap()
}

use jax::_src::dtypes::{
    ArrayDType, DType, DTypeInput, DTypeKind, DtypeConfig, DtypeError, DtypePromotionError,
    DtypeResult, ExplicitX64Mode, ExtendedDType, FinfoValueError, NdArrayScalarType,
    NumpyDtypePromotion, PrimalTangentDType, WeakScalar, canonicalize_dtype,
    canonicalize_explicit_dtype, canonicalize_explicit_dtype_with_name, default_complex_dtype,
    default_float_dtype, default_int_dtype, default_uint_dtype, isdtype, issubdtype, itemsize_bits,
    jax_dtype, lattice_result_type, promote_types, result_type_with_weak_flag, safe_to_cast,
    scalar_type_to_dtype, short_dtype_name, to_complex_dtype, to_floating_dtype, to_inexact_dtype,
    to_numeric_dtype,
};

#[test]
fn defaults_follow_the_supplied_x64_state() {
    let x32 = DtypeConfig::default();
    assert_eq!(default_int_dtype(&x32), DType::Int32);
    assert_eq!(default_uint_dtype(&x32), DType::Uint32);
    assert_eq!(default_float_dtype(&x32), DType::Float32);
    assert_eq!(default_complex_dtype(&x32), DType::Complex64);

    let x64 = DtypeConfig {
        enable_x64: true,
        ..x32
    };
    assert_eq!(default_int_dtype(&x64), DType::Int64);
    assert_eq!(default_uint_dtype(&x64), DType::Uint64);
    assert_eq!(default_float_dtype(&x64), DType::Float64);
    assert_eq!(default_complex_dtype(&x64), DType::Complex128);
}

#[test]
fn canonicalization_does_not_conflate_strong_and_weak_inputs() {
    let config = DtypeConfig::default();
    assert_eq!(canonicalize_dtype(&config, DType::Float64), DType::Float32);
    assert_eq!(short_dtype_name(DType::Complex128), "c128");
    assert_eq!(
        jax::_src::dtypes::result_type(&config, &[DTypeInput::Strong(DType::Int64)]).unwrap(),
        DType::Int32
    );
    assert_eq!(
        promote_types(
            &config,
            DTypeInput::Strong(DType::Float16),
            DTypeInput::Weak(WeakScalar::Float)
        )
        .unwrap(),
        DType::Float16
    );
    assert_ne!(
        DTypeInput::Strong(DType::Int32),
        DTypeInput::Weak(WeakScalar::Int)
    );
}

#[test]
fn jax_dtype_preserves_explicit_strong_dtype_metadata() {
    for config in [
        DtypeConfig {
            enable_x64: false,
            explicit_x64_dtypes: ExplicitX64Mode::Warn,
            ..DtypeConfig::default()
        },
        DtypeConfig {
            enable_x64: false,
            explicit_x64_dtypes: ExplicitX64Mode::Error,
            ..DtypeConfig::default()
        },
        DtypeConfig {
            enable_x64: false,
            explicit_x64_dtypes: ExplicitX64Mode::Allow,
            ..DtypeConfig::default()
        },
        DtypeConfig {
            enable_x64: true,
            explicit_x64_dtypes: ExplicitX64Mode::Warn,
            ..DtypeConfig::default()
        },
        DtypeConfig {
            enable_x64: true,
            explicit_x64_dtypes: ExplicitX64Mode::Error,
            ..DtypeConfig::default()
        },
        DtypeConfig {
            enable_x64: true,
            explicit_x64_dtypes: ExplicitX64Mode::Allow,
            ..DtypeConfig::default()
        },
    ] {
        assert_eq!(
            jax_dtype(&config, Some(DTypeInput::Strong(DType::Int64))).unwrap(),
            DTypeInput::Strong(DType::Int64)
        );
        assert_eq!(
            jax_dtype(&config, Some(DTypeInput::Strong(DType::Float64))).unwrap(),
            DTypeInput::Strong(DType::Float64)
        );
        assert_eq!(
            jax_dtype(&config, Some(DTypeInput::Strong(DType::Complex128))).unwrap(),
            DTypeInput::Strong(DType::Complex128)
        );
        assert_eq!(
            jax_dtype(&config, Some(DTypeInput::Strong(DType::Uint64))).unwrap(),
            DTypeInput::Strong(DType::Uint64)
        );
    }
}

#[test]
fn explicit_x64_modes_are_not_silently_collapsed() {
    let _lock = warning_test_lock();
    let base = DtypeConfig::default();
    assert_eq!(
        canonicalize_explicit_dtype(&base, DType::Float64).unwrap(),
        DType::Float32
    );
    let allow = DtypeConfig {
        explicit_x64_dtypes: ExplicitX64Mode::Allow,
        ..base
    };
    assert_eq!(
        canonicalize_explicit_dtype(&allow, DType::Float64).unwrap(),
        DType::Float64
    );
    let error = DtypeConfig {
        explicit_x64_dtypes: ExplicitX64Mode::Error,
        ..base
    };
    assert!(matches!(
        canonicalize_explicit_dtype(&error, DType::Float64),
        Err(DtypeError::ExplicitX64Unavailable { .. })
    ));
}

#[test]
fn host_int_range_is_checked_without_narrowing_python_ints() {
    let config = DtypeConfig::default();
    assert_eq!(
        scalar_type_to_dtype(&config, NdArrayScalarType::Int, Some(&BigInt::from(42))).unwrap(),
        DType::Int32
    );
    let too_large = BigInt::from(1_u8) << 40;
    assert!(matches!(
        scalar_type_to_dtype(&config, NdArrayScalarType::Int, Some(&too_large)),
        Err(DtypeError::IntegerOverflow { .. })
    ));
}

#[test]
fn catalog_categories_and_item_sizes_preserve_subbyte_types() {
    assert_eq!(itemsize_bits(DType::Bool).unwrap(), 8);
    assert_eq!(itemsize_bits(DType::Bfloat16).unwrap(), 16);
    assert_eq!(itemsize_bits(DType::Int4).unwrap(), 4);
    assert_eq!(itemsize_bits(DType::Float6E2M3Fn).unwrap(), 6);
    assert!(issubdtype(DType::Int4, DTypeKind::SignedInteger));
    assert!(issubdtype(DType::Uint4, DTypeKind::Integral));
    assert!(isdtype(DType::Float32, DTypeKind::RealFloating));
    assert!(!issubdtype(DType::Float32, DTypeKind::ComplexFloating));
    assert!(!issubdtype(DType::Float0, DTypeKind::Float0));
    assert!(!isdtype(DType::String, DTypeKind::String));
}

#[test]
fn numeric_conversion_helpers_match_source_tables() {
    assert_eq!(to_numeric_dtype(DType::Bool), DType::Int32);
    assert_eq!(to_inexact_dtype(DType::Int16), DType::Float32);
    assert_eq!(to_inexact_dtype(DType::Int1), DType::Int1);
    assert_eq!(to_inexact_dtype(DType::Int2), DType::Int2);
    assert_eq!(to_inexact_dtype(DType::Uint1), DType::Uint1);
    assert_eq!(to_inexact_dtype(DType::Uint2), DType::Uint2);
    assert_eq!(to_inexact_dtype(DType::Int64), DType::Float64);
    assert_eq!(to_floating_dtype(DType::Complex64).unwrap(), DType::Float32);
    assert_eq!(
        to_floating_dtype(DType::Complex128).unwrap(),
        DType::Float64
    );
    assert_eq!(to_floating_dtype(DType::Complex32).unwrap(), DType::Float16);
    assert_eq!(
        to_floating_dtype(DType::Bcomplex32).unwrap(),
        DType::Bfloat16
    );
    assert_eq!(
        to_floating_dtype(DType::Float8E4M3).unwrap(),
        DType::Float8E4M3
    );
    assert!(to_floating_dtype(DType::Int1).is_err());
    assert!(to_floating_dtype(DType::Int2).is_err());
    assert!(to_floating_dtype(DType::Uint1).is_err());
    assert!(to_floating_dtype(DType::Uint2).is_err());
    assert!(to_floating_dtype(DType::Float0).is_err());
    assert!(to_floating_dtype(DType::String).is_err());
    assert_eq!(to_complex_dtype(DType::Float64), DType::Complex128);
    assert!(!DType::Float8E4M3Fn.supports_inf());
    assert!(DType::Float8E4M3.supports_inf());
}

#[test]
fn floating_conversion_table_covers_every_catalog_branch() {
    let float32 = [
        DType::Bool,
        DType::Int4,
        DType::Int8,
        DType::Int16,
        DType::Int32,
        DType::Uint4,
        DType::Uint8,
        DType::Uint16,
        DType::Uint32,
        DType::Complex64,
    ];
    for dtype in float32 {
        assert_eq!(to_floating_dtype(dtype).unwrap(), DType::Float32);
    }
    for dtype in [DType::Int64, DType::Uint64, DType::Complex128] {
        assert_eq!(to_floating_dtype(dtype).unwrap(), DType::Float64);
    }
    assert_eq!(to_floating_dtype(DType::Complex32).unwrap(), DType::Float16);
    assert_eq!(
        to_floating_dtype(DType::Bcomplex32).unwrap(),
        DType::Bfloat16
    );
    for dtype in [
        DType::Bfloat16,
        DType::Float4E2M1Fn,
        DType::Float6E2M3Fn,
        DType::Float6E3M2Fn,
        DType::Float8E3M4,
        DType::Float8E4M3,
        DType::Float8E4M3B11Fnuz,
        DType::Float8E4M3Fn,
        DType::Float8E4M3Fnuz,
        DType::Float8E5M2,
        DType::Float8E5M2Fnuz,
        DType::Float8E5M3Fnu,
        DType::Float8E8M0Fnu,
        DType::Float16,
        DType::Float32,
        DType::Float64,
    ] {
        assert_eq!(to_floating_dtype(dtype).unwrap(), dtype);
    }
    for (dtype, expected_message) in [
        (
            DType::Int1,
            "data type <class 'ml_dtypes.int1'> not inexact",
        ),
        (
            DType::Int2,
            "data type <class 'ml_dtypes.int2'> not inexact",
        ),
        (
            DType::Uint1,
            "data type <class 'ml_dtypes.uint1'> not inexact",
        ),
        (
            DType::Uint2,
            "data type <class 'ml_dtypes.uint2'> not inexact",
        ),
        (DType::Float0, "data type <class 'numpy.void'> not inexact"),
        (DType::String, "data type <class 'str'> not inexact"),
    ] {
        let error = to_floating_dtype(dtype).unwrap_err();
        let DtypeError::Finfo(provider_error) = &error else {
            panic!("expected finfo ValueError family for {dtype}");
        };
        assert_eq!(provider_error.dtype, dtype);
        assert_eq!(provider_error.message, expected_message);
        assert_eq!(error.to_string(), expected_message);
        assert!(
            std::error::Error::source(&error)
                .and_then(|source| source.downcast_ref::<FinfoValueError>())
                .is_some()
        );
    }
}

#[test]
fn optional_int1_edges_follow_provider_catalog() {
    static WITHOUT_INT1: &[DType] = &[
        DType::Bool,
        DType::Int2,
        DType::Uint2,
        DType::Int4,
        DType::Uint4,
        DType::Int8,
        DType::Uint8,
        DType::Int16,
        DType::Uint16,
        DType::Int32,
        DType::Uint32,
        DType::Int64,
        DType::Uint64,
        DType::Float32,
        DType::Float64,
        DType::Complex64,
        DType::Complex128,
    ];
    let without = DtypeConfig {
        available_dtypes: WITHOUT_INT1,
        ..DtypeConfig::default()
    };
    assert!(
        promote_types(
            &without,
            DTypeInput::Weak(WeakScalar::Int),
            DTypeInput::Strong(DType::Int1)
        )
        .is_err()
    );
    let with = DtypeConfig::default();
    assert_eq!(
        promote_types(
            &with,
            DTypeInput::Weak(WeakScalar::Int),
            DTypeInput::Strong(DType::Int1)
        )
        .unwrap(),
        DType::Int1
    );
}

#[test]
fn provider_absence_rejects_singleton_and_repeated_dtype() {
    static ONLY_INT32: &[DType] = &[DType::Int32];
    let config = DtypeConfig {
        available_dtypes: ONLY_INT32,
        ..DtypeConfig::default()
    };
    let input = DTypeInput::Strong(DType::Float8E4M3);
    assert!(lattice_result_type(&config, std::slice::from_ref(&input)).is_err());
    assert!(lattice_result_type(&config, &[input.clone(), input]).is_err());

    let error = promote_types(
        &config,
        DTypeInput::Strong(DType::Float32),
        DTypeInput::Strong(DType::Int32),
    )
    .unwrap_err();
    assert_eq!(
        error.to_string(),
        "dtype=dtype('float32') is not a valid dtype for JAX type promotion."
    );
}

#[test]
fn array_origin_preserves_existing_x64_dtype() {
    let config = DtypeConfig::default();
    assert_eq!(
        jax::_src::dtypes::result_type(
            &config,
            &[DTypeInput::Array(ArrayDType::strong(DType::Int64))]
        )
        .unwrap(),
        DtypeResult::Builtin(DType::Int64)
    );
    let (dtype, weak) = result_type_with_weak_flag(
        &config,
        &[DTypeInput::Array(ArrayDType::weak(DType::Int64))],
    )
    .unwrap();
    assert_eq!(dtype, DtypeResult::Builtin(DType::Int32));
    assert!(weak);
}

#[test]
fn lattice_frontdoor_applies_explicit_x64_policy_but_direct_promotion_does_not() {
    let _lock = warning_test_lock();
    let base = DtypeConfig::default();
    let warn = jax::_src::dtypes::lattice_result_type(
        &base,
        &[
            DTypeInput::Strong(DType::Int64),
            DTypeInput::Strong(DType::Int64),
        ],
    )
    .unwrap();
    assert_eq!(warn.0, DtypeResult::Builtin(DType::Int32));
    let error_config = DtypeConfig {
        explicit_x64_dtypes: ExplicitX64Mode::Error,
        ..base
    };
    let error = jax::_src::dtypes::result_type(&error_config, &[DTypeInput::Strong(DType::Int64)])
        .unwrap_err();
    assert!(matches!(
        error,
        DtypePromotionError::Dtype(DtypeError::ExplicitX64Unavailable { .. })
    ));
    assert_eq!(
        promote_types(
            &base,
            DTypeInput::Strong(DType::Int64),
            DTypeInput::Strong(DType::Int64)
        )
        .unwrap(),
        DType::Int64
    );
}

#[test]
fn bool_weak_result_flag_is_suppressed_on_singleton_and_repeated_paths() {
    let config = DtypeConfig::default();
    let (_, singleton_weak) =
        result_type_with_weak_flag(&config, &[DTypeInput::Array(ArrayDType::weak(DType::Bool))])
            .unwrap();
    assert!(!singleton_weak);
    let (_, repeated_weak) = result_type_with_weak_flag(
        &config,
        &[
            DTypeInput::Array(ArrayDType::weak(DType::Bool)),
            DTypeInput::Array(ArrayDType::weak(DType::Bool)),
        ],
    )
    .unwrap();
    assert!(!repeated_weak);
}

#[test]
fn extended_result_preserves_owner_and_rejects_unequal_values() {
    let config = DtypeConfig::default();
    let same = ExtendedDType::new("key", DType::Uint32, DType::Float32, true);
    let same_result = jax::_src::dtypes::result_type(
        &config,
        &[
            DTypeInput::Extended(same.clone()),
            DTypeInput::Extended(same.clone()),
        ],
    )
    .unwrap();
    assert_eq!(same_result, DtypeResult::Extended(same.clone()));
    assert_eq!(short_dtype_name(same), "key");
    let unequal = ExtendedDType::new("key", DType::Uint64, DType::Float64, true);
    assert!(
        jax::_src::dtypes::result_type(
            &config,
            &[
                DTypeInput::Extended(ExtendedDType::new(
                    "key",
                    DType::Uint32,
                    DType::Float32,
                    true,
                )),
                DTypeInput::Extended(unequal),
            ],
        )
        .is_err()
    );
    let primal = PrimalTangentDType::new(DType::Int32, DType::Float32, "pt");
    assert_eq!(primal.as_extended().owner_type, "PrimalTangentDType");
}

#[test]
fn explicit_x64_diagnostics_keep_function_context() {
    let _lock = warning_test_lock();
    let config = DtypeConfig {
        explicit_x64_dtypes: ExplicitX64Mode::Error,
        ..DtypeConfig::default()
    };
    let error =
        canonicalize_explicit_dtype_with_name(&config, DType::Int64, Some("foo")).unwrap_err();
    assert!(error.to_string().contains("requested in foo"));
    assert!(
        canonicalize_explicit_dtype_with_name(&DtypeConfig::default(), DType::Int64, Some("foo"))
            .is_ok()
    );
}

#[test]
fn explicit_x64_warns_through_shared_provider_and_promotes_to_error() {
    let _lock = warning_test_lock();
    use jax::_src::deprecations::{
        WarningFilter, clear_warnings, reset_warning_filter, set_warning_filter, take_warnings,
    };

    clear_warnings();
    reset_warning_filter();
    canonicalize_explicit_dtype_with_name(&DtypeConfig::default(), DType::Int64, Some("foo"))
        .unwrap();
    let warnings = take_warnings();
    let warning = warnings
        .iter()
        .find(|warning| warning.message.contains("requested in foo"))
        .expect("explicit x64 warning was captured");
    assert_eq!(warning.category, "UserWarning");
    assert_eq!(warning.stacklevel, BigInt::from(5_u8));

    set_warning_filter(WarningFilter::Error);
    let error =
        canonicalize_explicit_dtype_with_name(&DtypeConfig::default(), DType::Int64, Some("foo"))
            .unwrap_err();
    assert!(matches!(error, DtypeError::Warning(_)));
    reset_warning_filter();
    clear_warnings();
}

#[test]
fn dtype_bang_forms_forward_to_canonical_functions() {
    let config = DtypeConfig::default();
    let result =
        jax::macros::_src::dtypes::result_type!(&config, &[DTypeInput::Strong(DType::Int64)])
            .unwrap();
    assert_eq!(result, DtypeResult::Builtin(DType::Int32));
    assert_eq!(
        jax::macros::_src::dtypes::promote_types!(
            &config,
            DTypeInput::Strong(DType::Int16),
            DTypeInput::Strong(DType::Float32)
        )
        .unwrap(),
        DType::Float32
    );
    assert_eq!(
        jax::macros::_src::dtypes::short_dtype_name!(DType::Int32),
        "i32"
    );

    let config_calls = Cell::new(0);
    let dtype_calls = Cell::new(0);
    let _ = jax::macros::_src::dtypes::canonicalize_dtype!(
        {
            config_calls.set(config_calls.get() + 1);
            &config
        },
        {
            dtype_calls.set(dtype_calls.get() + 1);
            DType::Int32
        }
    );
    assert_eq!(config_calls.get(), 1);
    assert_eq!(dtype_calls.get(), 1);

    let _ = jax::macros::_src::dtypes::jax_dtype!(&config, None);
    let _ = jax::macros::_src::dtypes::default_int_dtype!(&config);
    let _ = jax::macros::_src::dtypes::default_uint_dtype!(&config);
    let _ = jax::macros::_src::dtypes::default_float_dtype!(&config);
    let _ = jax::macros::_src::dtypes::default_complex_dtype!(&config);
    let _ = jax::macros::_src::dtypes::canonicalize_explicit_dtype!(&config, DType::Int32);
    let _ = jax::macros::_src::dtypes::canonicalize_explicit_dtype_with_name!(
        &config,
        DType::Int32,
        Some("macro")
    );
    let _ = jax::macros::_src::dtypes::itemsize_bits!(DType::Int32);
    let _ = jax::macros::_src::dtypes::to_numeric_dtype!(DType::Bool);
    let _ = jax::macros::_src::dtypes::to_inexact_dtype!(DType::Int32);
    let _ = jax::macros::_src::dtypes::to_floating_dtype!(DType::Complex64);
    let _ = jax::macros::_src::dtypes::to_complex_dtype!(DType::Float32);
    let _ = jax::macros::_src::dtypes::scalar_type_to_dtype!(&config, NdArrayScalarType::Int, None);
    let _ = jax::macros::_src::dtypes::scalar_type_of!(DType::Int32);
    let _ = jax::macros::_src::dtypes::check_valid_dtype!(DType::Int32);
    let _ = jax::macros::_src::dtypes::issubdtype!(DType::Int32, DTypeKind::Numeric);
    let _ = jax::macros::_src::dtypes::isdtype!(DType::Int32, DTypeKind::Numeric);
    let nodes = [DTypeInput::Strong(DType::Int32)];
    let _ = jax::macros::_src::dtypes::lattice_result_type!(&config, &nodes);
    let _ = jax::macros::_src::dtypes::lattice_builtin_result_type!(&config, &nodes);
    let _ = jax::macros::_src::dtypes::result_type_with_weak_flag!(&config, &nodes);
    let _ = jax::macros::_src::dtypes::safe_to_cast!(
        &config,
        DTypeInput::Strong(DType::Int32),
        DTypeInput::Strong(DType::Float32)
    );
}

#[test]
fn standard_and_strict_promotion_have_distinct_failures() {
    let standard = DtypeConfig::default();
    assert_eq!(
        promote_types(
            &standard,
            DTypeInput::Strong(DType::Int32),
            DTypeInput::Strong(DType::Float32)
        )
        .unwrap(),
        DType::Float32
    );
    let strict = DtypeConfig {
        numpy_dtype_promotion: NumpyDtypePromotion::Strict,
        ..standard
    };
    assert!(
        promote_types(
            &strict,
            DTypeInput::Strong(DType::Int32),
            DTypeInput::Strong(DType::Float32)
        )
        .is_err()
    );
    let (_, weak) = lattice_result_type(
        &standard,
        &[
            DTypeInput::Weak(WeakScalar::Int),
            DTypeInput::Weak(WeakScalar::Float),
        ],
    )
    .unwrap();
    assert!(weak);
}

#[test]
fn promotion_failures_use_source_python_tuple_diagnostics() {
    let strict = DtypeConfig {
        numpy_dtype_promotion: NumpyDtypePromotion::Strict,
        ..DtypeConfig::default()
    };
    let error = promote_types(
        &strict,
        DTypeInput::Strong(DType::Int32),
        DTypeInput::Strong(DType::Float32),
    )
    .unwrap_err();
    assert_eq!(
        error.to_string(),
        "Input dtypes ('int32', 'float32') have no available implicit dtype promotion path when jax_numpy_dtype_promotion=strict. Try explicitly casting inputs to the desired output type, or set jax_numpy_dtype_promotion=standard."
    );

    let error = promote_types(
        &strict,
        DTypeInput::Weak(WeakScalar::Int),
        DTypeInput::Extended(ExtendedDType::new(
            "custom",
            DType::Int32,
            DType::Float32,
            true,
        )),
    )
    .unwrap_err();
    assert_eq!(
        error.to_string(),
        "Input dtypes (\"<class 'int'>\", 'custom') have no available implicit dtype promotion path when jax_numpy_dtype_promotion=strict. Try explicitly casting inputs to the desired output type, or set jax_numpy_dtype_promotion=standard."
    );

    let error = promote_types(
        &DtypeConfig::default(),
        DTypeInput::Strong(DType::Float8E4M3),
        DTypeInput::Strong(DType::Float16),
    )
    .unwrap_err();
    assert_eq!(
        error.to_string(),
        "Input dtypes ('float8_e4m3', 'float16') have no available implicit dtype promotion path. To avoid unintended promotion, 8-bit floats do not support implicit promotion. If you'd like your inputs to be promoted to another type, you can do so explicitly using e.g. x.astype('float32')"
    );
}

#[test]
fn all_weak_standard_and_strict_pairs_keep_source_weak_results() {
    for promotion in [NumpyDtypePromotion::Standard, NumpyDtypePromotion::Strict] {
        let config = DtypeConfig {
            numpy_dtype_promotion: promotion,
            ..DtypeConfig::default()
        };
        for (left, right, expected) in [
            (WeakScalar::Int, WeakScalar::Float, DType::Float32),
            (WeakScalar::Int, WeakScalar::Complex, DType::Complex64),
        ] {
            let (result, weak) = result_type_with_weak_flag(
                &config,
                &[DTypeInput::Weak(left), DTypeInput::Weak(right)],
            )
            .unwrap();
            assert_eq!(result, DtypeResult::Builtin(expected));
            assert!(weak);
        }
    }
}

#[test]
fn safe_cast_uses_the_same_lattice() {
    let config = DtypeConfig::default();
    assert!(
        safe_to_cast(
            &config,
            DTypeInput::Strong(DType::Int16),
            DTypeInput::Strong(DType::Float32)
        )
        .unwrap()
    );
    assert!(
        !safe_to_cast(
            &config,
            DTypeInput::Strong(DType::Float32),
            DTypeInput::Strong(DType::Int16)
        )
        .unwrap()
    );
}

#[test]
fn safe_cast_extracts_source_dtypes_from_array_weak_and_extended_inputs() {
    let config = DtypeConfig::default();
    assert!(
        safe_to_cast(
            &config,
            DTypeInput::Array(ArrayDType::strong(DType::Float16)),
            DTypeInput::Array(ArrayDType::strong(DType::Float32)),
        )
        .unwrap()
    );
    assert!(
        safe_to_cast(
            &config,
            DTypeInput::Weak(WeakScalar::Int),
            DTypeInput::Strong(DType::Int32),
        )
        .unwrap()
    );
    assert!(
        safe_to_cast(
            &config,
            DTypeInput::Strong(DType::Int16),
            DTypeInput::Weak(WeakScalar::Int),
        )
        .unwrap()
    );
    let extended = ExtendedDType::new("same", DType::Uint32, DType::Float32, true);
    assert!(
        safe_to_cast(
            &config,
            DTypeInput::Extended(extended.clone()),
            DTypeInput::Extended(extended),
        )
        .unwrap()
    );
    assert!(
        safe_to_cast(
            &config,
            DTypeInput::Extended(ExtendedDType::new(
                "left",
                DType::Uint32,
                DType::Float32,
                true,
            )),
            DTypeInput::Extended(ExtendedDType::new(
                "right",
                DType::Uint32,
                DType::Float32,
                true,
            )),
        )
        .is_err()
    );
    let strict = DtypeConfig {
        numpy_dtype_promotion: NumpyDtypePromotion::Strict,
        ..config
    };
    assert!(
        safe_to_cast(
            &strict,
            DTypeInput::Strong(DType::Float32),
            DTypeInput::Strong(DType::Float32),
        )
        .unwrap()
    );
    assert!(
        safe_to_cast(
            &strict,
            DTypeInput::Strong(DType::Int16),
            DTypeInput::Strong(DType::Float32),
        )
        .is_err()
    );
    let error_config = DtypeConfig {
        explicit_x64_dtypes: ExplicitX64Mode::Error,
        ..config
    };
    assert!(matches!(
        safe_to_cast(
            &error_config,
            DTypeInput::Strong(DType::Int32),
            DTypeInput::Strong(DType::Int64),
        ),
        Err(DtypePromotionError::Dtype(
            DtypeError::ExplicitX64Unavailable { .. }
        ))
    ));
}

#[test]
fn dtype_values_feed_the_shared_effect_shape_protocol() {
    let metadata = jax::_src::effects::ShapeDtype::new(
        [jax::_src::effects::ShapeDim::from(3_u64)],
        DType::Float32,
    );
    assert_eq!(
        metadata.shape,
        vec![jax::_src::effects::ShapeDim::from(3_u64)]
    );
    assert_eq!(metadata.dtype.display(), "float32");
}
