use std::sync::{Arc, Mutex, OnceLock};

use num_bigint::BigInt;

use jax::_src::abstract_arrays::{ensure_registered, set_dtype_config};
use jax::_src::core::{
    AbstractValueRef, CoreIrValue, ShapedArray, is_literalable, register_pytype_aval_mapping,
    typeof_value, valid_jaxtype,
};
use jax::_src::dtypes::{DType, DtypeConfig};
use jax::_src::ndarray_host::{NdArrayValue, NdArrayScalar};
use jax::_src::literals::{TypedInt, TypedNdArray};

/// Serializes tests that change the installed dtype configuration.
static CONFIG_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

fn config_lock() -> std::sync::MutexGuard<'static, ()> {
    CONFIG_LOCK
        .get_or_init(|| Mutex::new(()))
        .lock()
        .expect("config test lock poisoned")
}

fn value_of<T: 'static + Send + Sync>(value: T) -> CoreIrValue {
    Arc::new(value)
}

#[test]
fn registered_host_scalars_abstractify_like_python() {
    let _lock = config_lock();
    ensure_registered();
    set_dtype_config(DtypeConfig::default());

    let bool_aval = typeof_value(&value_of(true)).unwrap();
    assert_eq!(bool_aval.str_short(true, false).unwrap(), "bool[]");
    let int_aval = typeof_value(&value_of(3_i64)).unwrap();
    assert_eq!(int_aval.str_short(true, false).unwrap(), "i32[]");
    let float_aval = typeof_value(&value_of(1.5_f64)).unwrap();
    assert_eq!(float_aval.str_short(true, false).unwrap(), "f32[]");

    set_dtype_config(DtypeConfig {
        enable_x64: true,
        ..DtypeConfig::default()
    });
    let int_aval = typeof_value(&value_of(3_i64)).unwrap();
    assert_eq!(int_aval.str_short(true, false).unwrap(), "i64[]");
    let float_aval = typeof_value(&value_of(1.5_f64)).unwrap();
    assert_eq!(float_aval.str_short(true, false).unwrap(), "f64[]");

    // Python int overflow keeps the source message.
    let too_big = value_of(BigInt::from(i32::MAX) + BigInt::from(1));
    set_dtype_config(DtypeConfig::default());
    let error = typeof_value(&too_big).unwrap_err();
    assert_eq!(
        error.class(),
        jax::_src::core::SourceErrorClass::OverflowError
    );
    assert!(
        error.message().contains("too large to convert to int32"),
        "{}",
        error.message()
    );
}

#[test]
fn typed_scalars_use_their_own_aval() {
    let _lock = config_lock();
    ensure_registered();
    let typed = value_of(TypedInt::new(BigInt::from(7), DType::Int8));
    let aval = typeof_value(&typed).unwrap();
    assert_eq!(aval.str_short(true, false).unwrap(), "i8[]");
    assert!(is_literalable(&typed));
}

#[test]
fn text_is_not_a_valid_jax_type() {
    ensure_registered();
    let error = typeof_value(&value_of("hello".to_owned())).unwrap_err();
    assert_eq!(error.class(), jax::_src::core::SourceErrorClass::TypeError);
    assert_eq!(
        error.message(),
        "Argument 'hello' of type str is not a valid JAX type"
    );
    assert!(!valid_jaxtype(&value_of("hello".to_owned())));
    assert!(!is_literalable(&value_of("hello".to_owned())));
}

#[test]
fn fixed_width_rust_ints_abstractify_as_strong_dtypes() {
    let _lock = config_lock();
    ensure_registered();
    set_dtype_config(DtypeConfig {
        enable_x64: true,
        ..DtypeConfig::default()
    });
    let i32_aval = typeof_value(&value_of(5_i32)).unwrap();
    assert_eq!(i32_aval.str_short(true, false).unwrap(), "i32[]");
    assert!(!i32_aval.comparison().unwrap().weak_type);

    let u64_aval = typeof_value(&value_of(u64::MAX)).unwrap();
    assert_eq!(u64_aval.str_short(true, false).unwrap(), "u64[]");
    assert!(!u64_aval.comparison().unwrap().weak_type);

    let usize_aval = typeof_value(&value_of(7_usize)).unwrap();
    assert!(!usize_aval.comparison().unwrap().weak_type);

    set_dtype_config(DtypeConfig::default());
    let u64_32 = typeof_value(&value_of(u64::MAX)).unwrap();
    assert_eq!(u64_32.str_short(true, false).unwrap(), "u32[]");
}

#[test]
fn unknown_types_report_the_source_error_and_are_not_literalable() {
    #[derive(Clone)]
    struct Host;

    let error = typeof_value(&value_of(Host)).unwrap_err();
    assert!(
        error.message().contains("is not a valid JAX type"),
        "{}",
        error.message()
    );
    assert!(!valid_jaxtype(&value_of(Host)));
    assert!(!is_literalable(&value_of(Host)));

    // Custom registrations can abstractify a host type and make it literalable.
    register_pytype_aval_mapping::<Host>(
        "Host",
        Arc::new(|_value: &CoreIrValue| {
            Ok(AbstractValueRef::new(ShapedArray::new(
                Vec::new(),
                DType::Float32,
                false,
            )))
        }),
    );
    let aval = typeof_value(&value_of(Host)).unwrap();
    assert_eq!(aval.str_short(true, false).unwrap(), "f32[]");
    assert!(valid_jaxtype(&value_of(Host)));
}

#[test]
fn typecheck_uses_registered_host_types() {
    let _lock = config_lock();
    ensure_registered();
    set_dtype_config(DtypeConfig::default());

    let int_aval = typeof_value(&value_of(3_i64)).unwrap();
    assert!(jax::_src::core::typecheck(&int_aval, &value_of(4_i64)));
    let float_aval = typeof_value(&value_of(1.5_f64)).unwrap();
    assert!(!jax::_src::core::typecheck(&float_aval, &value_of(4_i64)));

    // Text is registered to reject, so it never matches.
    assert!(!jax::_src::core::typecheck(
        &float_aval,
        &value_of("text".to_owned())
    ));

    // Opaque provider-owned values cannot be abstractified and are accepted.
    #[derive(Clone)]
    struct Opaque;
    assert!(jax::_src::core::typecheck(&float_aval, &value_of(Opaque)));
}

#[test]
fn abstract_value_handles_are_their_own_aval() {
    ensure_registered();
    let aval: AbstractValueRef =
        AbstractValueRef::new(ShapedArray::new(Vec::new(), DType::Int32, false));
    let value: CoreIrValue = Arc::new(aval.clone());
    let resolved = typeof_value(&value).unwrap();
    assert!(resolved.ptr_eq(&aval));

    assert!(is_literalable(&value_of(1_usize)));
    assert!(is_literalable(&value_of(2.5_f64)));
    assert!(is_literalable(&value_of(1_i32)));
    assert!(is_literalable(&value_of(1_u64)));
    assert!(is_literalable(&value_of(false)));
}

#[test]
fn host_and_device_arrays_use_source_abstractification_contracts() {
    let _lock = config_lock();
    ensure_registered();
    set_dtype_config(DtypeConfig::default());

    let host = NdArrayValue::from_vec_f32(vec![1.0, 2.0, 3.0, 4.0])
        .reshape(&[2, 2])
        .unwrap();
    let host_aval = typeof_value(&value_of(host.clone())).unwrap();
    assert_eq!(host_aval.str_short(true, false).unwrap(), "f32[2,2]");
    assert!(!is_literalable(&value_of(host)));

    let scalar = NdArrayValue::scalar(NdArrayScalar::F32(1.0)).unwrap();
    assert!(is_literalable(&value_of(scalar)));

    let typed = TypedNdArray::new(
        NdArrayValue::from_vec_f64(vec![1.0, 2.0]),
        Some(ShapedArray::new(vec![BigInt::from(2)], DType::Float64, true)),
    );
    let typed_aval = typeof_value(&value_of(typed)).unwrap();
    assert_eq!(typed_aval.str_short(true, false).unwrap(), "f64[2]");

}
