use jax::_src::core::{SourceErrorClass, primal_dtype_to_tangent_dtype};
use jax::_src::dtypes::{
    DType, DtypeConfig, DynDType, ExplicitX64Mode, check_and_canonicalize_user_dtype, is_inexact,
    primal_tangent_dtype,
};

#[test]
fn primal_tangent_dtype_names_follow_the_source() {
    let dtype = primal_tangent_dtype(DType::Float32, DType::Float16, None);
    assert_eq!(dtype.name, "PrimalTangentDType{f32/f16}");
    assert_eq!(dtype.primal_dtype, DType::Float32);
    assert_eq!(dtype.tangent_dtype, DType::Float16);
    assert_eq!(dtype.to_string(), "PrimalTangentDType{f32/f16}");
    assert_eq!(dtype.as_extended().owner_type, "PrimalTangentDType");

    let named = primal_tangent_dtype(DType::Int32, DType::Float32, Some("Custom{ab}"));
    assert_eq!(named.name, "Custom{ab}");
}

#[test]
fn primal_tangent_mapping_matches_the_source() {
    assert!(!is_inexact(DType::Int32));
    assert!(is_inexact(DType::Float32));
    assert!(is_inexact(DType::Complex64));
    assert!(!is_inexact(DType::Bool));

    assert_eq!(
        primal_dtype_to_tangent_dtype(&DynDType::Builtin(DType::Float32)),
        DynDType::Builtin(DType::Float32)
    );
    assert_eq!(
        primal_dtype_to_tangent_dtype(&DynDType::Builtin(DType::Complex64)),
        DynDType::Builtin(DType::Complex64)
    );
    assert_eq!(
        primal_dtype_to_tangent_dtype(&DynDType::Builtin(DType::Int32)),
        DynDType::Builtin(DType::Float0)
    );
    assert_eq!(
        primal_dtype_to_tangent_dtype(&DynDType::Builtin(DType::Bool)),
        DynDType::Builtin(DType::Float0)
    );

    let extended = primal_tangent_dtype(DType::Float32, DType::Float16, None).as_extended();
    assert_eq!(
        primal_dtype_to_tangent_dtype(&DynDType::Extended(extended)),
        DynDType::Builtin(DType::Float16)
    );
}

#[test]
fn user_dtype_validation_reports_the_source_messages() {
    let config = DtypeConfig::default();
    let error = check_and_canonicalize_user_dtype(&config, None, None).unwrap_err();
    assert_eq!(error.class(), SourceErrorClass::ValueError);
    assert_eq!(error.message(), "dtype must be specified.");

    // Extended dtypes pass through untouched.
    let extended = DynDType::Extended(
        primal_tangent_dtype(DType::Float32, DType::Float16, None).as_extended(),
    );
    assert_eq!(
        check_and_canonicalize_user_dtype(&config, Some(&extended), None).unwrap(),
        extended
    );

    // Explicit x64 canonicalization: allow keeps, error rejects.
    let allow = DtypeConfig {
        explicit_x64_dtypes: ExplicitX64Mode::Allow,
        ..DtypeConfig::default()
    };
    assert_eq!(
        check_and_canonicalize_user_dtype(&allow, Some(&DynDType::Builtin(DType::Float64)), None)
            .unwrap(),
        DynDType::Builtin(DType::Float64)
    );

    let error_mode = DtypeConfig {
        explicit_x64_dtypes: ExplicitX64Mode::Error,
        ..DtypeConfig::default()
    };
    let error = check_and_canonicalize_user_dtype(
        &error_mode,
        Some(&DynDType::Builtin(DType::Float64)),
        Some("my_fun"),
    )
    .unwrap_err();
    assert_eq!(error.class(), SourceErrorClass::ValueError);
    assert!(
        error
            .message()
            .contains("Explicitly requested dtype float64 requested in my_fun"),
        "{}",
        error.message()
    );
}
