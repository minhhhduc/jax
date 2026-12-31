//! Source `jax._src.abstract_arrays`: host-type abstractification registrations.
//!
//! Python installs `pytype_aval_mappings` entries for NumPy arrays/scalars,
//! Python scalars and the typed literal classes. The port registers the value
//! types represented by its host-array substrate in the core `TypeId`-keyed
//! registry. Masked arrays and unsupported NumPy dtype families remain active
//! provider boundaries.
//!
//! The source reads `config.enable_x64` live; the port keeps an installed
//! [`DtypeConfig`] snapshot because configuration is provider-owned here.

use std::any::Any;
use std::sync::{Arc, LazyLock, RwLock};

use num_bigint::BigInt;

pub use super::core::{
    AbstractToken, PyTypeAvalFn, ShapedArray, abstract_token, canonicalize_shape,
    register_literalable_scalar_type, register_literalable_type, register_pytype_aval_mapping,
};
use super::core::{
    AbstractValueRef, CoreIrValue, SourceError, SourceErrorClass, python_bool_aval,
    python_float_aval, python_int_aval,
};
use super::dtypes::{DType, DtypeConfig, canonicalize_dtype};
use super::array::PjrtElement;
use ndarray::ArrayD;
use super::literals::{TypedComplex, TypedFloat, TypedInt, TypedNdArray};

static INSTALLED_CONFIG: LazyLock<RwLock<DtypeConfig>> = LazyLock::new(|| {
    // Python JAX reads the `jax_enable_x64` flag (env `JAX_ENABLE_X64`) at import; the port
    // must derive the same switch from the same variable, otherwise 64-bit dtypes silently
    // canonicalise to 32-bit and every recorded Python expectation disagrees.
    let mut config = DtypeConfig::default();
    if let Some(value) = std::env::var_os("JAX_ENABLE_X64") {
        let text = value.to_string_lossy().to_ascii_lowercase();
        config.enable_x64 = matches!(text.as_str(), "1" | "true" | "yes" | "on");
    }
    RwLock::new(config)
});
/// Blocking once-init: the source installs these mappings at module import, so
/// every caller must observe a fully populated registry.
static REGISTERED: LazyLock<()> = LazyLock::new(|| {
    register_pytype_aval_mapping::<bool>("bool", aval_fn_bool());
    register_pytype_aval_mapping::<i64>("int", aval_fn_int());
    register_pytype_aval_mapping::<i32>("int32", aval_fn_i32());
    register_pytype_aval_mapping::<u64>("uint64", aval_fn_u64());
    register_pytype_aval_mapping::<usize>("uintp", aval_fn_usize());
    register_pytype_aval_mapping::<BigInt>("int", aval_fn_int());
    register_pytype_aval_mapping::<f64>("float", aval_fn_float());
    register_pytype_aval_mapping::<String>("str", aval_fn_str());
    register_pytype_aval_mapping::<TypedInt>("TypedInt", aval_fn_typed_int());
    register_pytype_aval_mapping::<TypedFloat>("TypedFloat", aval_fn_typed_float());
    register_pytype_aval_mapping::<TypedComplex>("TypedComplex", aval_fn_typed_complex());
    register_arrays::<bool>();
    register_arrays::<i8>();
    register_arrays::<i16>();
    register_arrays::<i32>();
    register_arrays::<i64>();
    register_arrays::<u8>();
    register_arrays::<u16>();
    register_arrays::<u32>();
    register_arrays::<u64>();
    register_arrays::<f32>();
    register_arrays::<f64>();
    register_arrays::<num_complex::Complex32>();
    register_arrays::<num_complex::Complex64>();

    register_literalable_scalar_type::<bool>();
    register_literalable_scalar_type::<i64>();
    register_literalable_scalar_type::<i32>();
    register_literalable_scalar_type::<u64>();
    register_literalable_scalar_type::<usize>();
    register_literalable_scalar_type::<BigInt>();
    register_literalable_scalar_type::<f64>();
    register_literalable_scalar_type::<TypedInt>();
    register_literalable_scalar_type::<TypedFloat>();
    register_literalable_scalar_type::<TypedComplex>();
});

/// Install the dtype configuration used by the registered abstractifiers.
pub fn set_dtype_config(config: DtypeConfig) {
    *INSTALLED_CONFIG
        .write()
        .expect("abstract_arrays config lock poisoned") = config;
}

/// The installed dtype configuration.
pub fn dtype_config() -> DtypeConfig {
    *INSTALLED_CONFIG
        .read()
        .expect("abstract_arrays config lock poisoned")
}

fn runtime_config() -> DtypeConfig {
    dtype_config()
}

fn aval_fn_bool() -> PyTypeAvalFn {
    Arc::new(|_value: &CoreIrValue| Ok(AbstractValueRef::new(python_bool_aval())))
}

fn aval_fn_i32() -> PyTypeAvalFn {
    Arc::new(|_value: &CoreIrValue| {
        Ok(AbstractValueRef::new(ShapedArray::new(
            Vec::new(),
            DType::Int32,
            false,
        )))
    })
}

fn aval_fn_u64() -> PyTypeAvalFn {
    Arc::new(|_value: &CoreIrValue| {
        Ok(AbstractValueRef::new(ShapedArray::new(
            Vec::new(),
            canonicalize_dtype(&runtime_config(), DType::Uint64),
            false,
        )))
    })
}

fn aval_fn_usize() -> PyTypeAvalFn {
    Arc::new(|_value: &CoreIrValue| {
        let base = if usize::BITS >= 64 {
            DType::Uint64
        } else {
            DType::Uint32
        };
        Ok(AbstractValueRef::new(ShapedArray::new(
            Vec::new(),
            canonicalize_dtype(&runtime_config(), base),
            false,
        )))
    })
}

fn aval_fn_int() -> PyTypeAvalFn {
    Arc::new(|value: &CoreIrValue| {
        let any = &**value as &dyn Any;
        let big = if let Some(number) = any.downcast_ref::<i64>() {
            BigInt::from(*number)
        } else if let Some(number) = any.downcast_ref::<BigInt>() {
            number.clone()
        } else {
            return Err(SourceError::new(
                SourceErrorClass::TypeError,
                "integer abstractification received a different value type",
            ));
        };
        let aval = python_int_aval(&big, runtime_config().enable_x64)?;
        Ok(AbstractValueRef::new(aval))
    })
}

fn aval_fn_float() -> PyTypeAvalFn {
    Arc::new(|_value: &CoreIrValue| {
        Ok(AbstractValueRef::new(python_float_aval(
            runtime_config().enable_x64,
        )))
    })
}

fn aval_fn_str() -> PyTypeAvalFn {
    Arc::new(|value: &CoreIrValue| {
        let text = (&**value as &dyn Any)
            .downcast_ref::<String>()
            .cloned()
            .unwrap_or_default();
        Err(SourceError::new(
            SourceErrorClass::TypeError,
            format!("Argument '{text}' of type str is not a valid JAX type"),
        ))
    })
}

fn aval_fn_typed_int() -> PyTypeAvalFn {
    Arc::new(|value: &CoreIrValue| {
        let literal = (&**value as &dyn Any)
            .downcast_ref::<TypedInt>()
            .ok_or_else(|| {
                SourceError::new(
                    SourceErrorClass::TypeError,
                    "typed int abstractification received a different value type",
                )
            })?;
        Ok(AbstractValueRef::new(literal.aval()))
    })
}

fn aval_fn_typed_float() -> PyTypeAvalFn {
    Arc::new(|value: &CoreIrValue| {
        let literal = (&**value as &dyn Any)
            .downcast_ref::<TypedFloat>()
            .ok_or_else(|| {
                SourceError::new(
                    SourceErrorClass::TypeError,
                    "typed float abstractification received a different value type",
                )
            })?;
        Ok(AbstractValueRef::new(literal.aval()))
    })
}

fn aval_fn_typed_complex() -> PyTypeAvalFn {
    Arc::new(|value: &CoreIrValue| {
        let literal = (&**value as &dyn Any)
            .downcast_ref::<TypedComplex>()
            .ok_or_else(|| {
                SourceError::new(
                    SourceErrorClass::TypeError,
                    "typed complex abstractification received a different value type",
                )
            })?;
        Ok(AbstractValueRef::new(literal.aval()))
    })
}

fn register_arrays<T: PjrtElement + Send + Sync>() {
    register_literalable_type::<ArrayD<T>>();
    register_literalable_type::<TypedNdArray<T>>();
    register_pytype_aval_mapping::<ArrayD<T>>("ndarray", Arc::new(|value: &CoreIrValue| {
        let array = (&**value as &dyn Any)
            .downcast_ref::<ArrayD<T>>()
            .ok_or_else(|| {
                SourceError::new(
                    SourceErrorClass::TypeError,
                    "host array abstractification received a different value type",
                )
            })?;
        Ok(AbstractValueRef::new(ShapedArray::new(
            array
                .shape()
                .iter()
                .map(|&dimension| BigInt::from(dimension))
                .collect(),
            canonicalize_dtype(&runtime_config(), T::DTYPE),
            false,
        )))
    }));
    register_pytype_aval_mapping::<TypedNdArray<T>>("TypedNdArray", Arc::new(|value: &CoreIrValue| {
        let array = (&**value as &dyn Any)
            .downcast_ref::<TypedNdArray<T>>()
            .ok_or_else(|| {
                SourceError::new(
                    SourceErrorClass::TypeError,
                    "typed ndarray abstractification received a different value type",
                )
            })?;
        Ok(AbstractValueRef::new(array.aval()))
    }));
}

/// Source module import side effects: install every registration once.
///
/// Blocking: concurrent first callers wait for the full registry.
pub fn ensure_registered() {
    LazyLock::force(&REGISTERED);
}

/// The source module's aliases, exposed for parity.
pub fn shaped_array(shape: Vec<BigInt>, dtype: DType) -> ShapedArray {
    ShapedArray::new(shape, dtype, false)
}
