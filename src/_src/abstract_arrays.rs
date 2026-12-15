//! Abstract array mappings from `jax._src.abstract_arrays`.

pub use super::core::{
    AbstractToken, ShapeDtypeStruct, ShapedArray, abstract_token, canonicalize_shape,
};
use super::core::{SourceError, SourceErrorClass};
use super::dtypes::{DType, DtypeConfig, canonicalize_dtype};

/// Source `masked_array_error`: rejects masked arrays passed directly to JAX operations.
pub fn masked_array_error() -> SourceError {
    SourceError::new(
        SourceErrorClass::ValueError,
        "numpy masked arrays are not supported as direct inputs to JAX functions. Use arr.filled() to convert the value to a standard numpy array.",
    )
}

/// Abstractify a boolean scalar (`bool`, non-weak, `DType::Bool`).
pub fn shaped_abstractify_bool() -> ShapedArray {
    ShapedArray::new([], DType::Bool, false)
}

/// Abstractify an untyped integer scalar with upstream range checks and weak type.
pub fn shaped_abstractify_int(
    value: i128,
    config: &DtypeConfig,
) -> Result<ShapedArray, SourceError> {
    if config.enable_x64 {
        if value < i128::from(i64::MIN) || value > i128::from(i64::MAX) {
            return Err(SourceError::new(
                SourceErrorClass::OverflowError,
                format!("Python int {value} too large to convert to int64"),
            ));
        }
        Ok(ShapedArray::new([], DType::Int64, true))
    } else {
        if value < i128::from(i32::MIN) || value > i128::from(i32::MAX) {
            return Err(SourceError::new(
                SourceErrorClass::OverflowError,
                format!("Python int {value} too large to convert to int32"),
            ));
        }
        Ok(ShapedArray::new([], DType::Int32, true))
    }
}

/// Abstractify an untyped floating scalar (`float64` under x64 else `float32`, weak-typed).
pub fn shaped_abstractify_float(config: &DtypeConfig) -> ShapedArray {
    let dtype = if config.enable_x64 {
        DType::Float64
    } else {
        DType::Float32
    };
    ShapedArray::new([], dtype, true)
}

/// Abstractify an untyped complex scalar (`complex128` under x64 else `complex64`, weak-typed).
pub fn shaped_abstractify_complex(config: &DtypeConfig) -> ShapedArray {
    let dtype = if config.enable_x64 {
        DType::Complex128
    } else {
        DType::Complex64
    };
    ShapedArray::new([], dtype, true)
}

/// Abstractify a typed host array/scalar by canonicalizing `dtype` against `config` (`weak_type=false`).
pub fn shaped_abstractify_typed_array(
    shape: impl IntoIterator<Item = usize>,
    dtype: DType,
    config: &DtypeConfig,
) -> ShapedArray {
    ShapedArray::new(shape, canonicalize_dtype(config, dtype), false)
}

/// Trait mapping typed host values and existing [`ShapedArray`] descriptors to [`ShapedArray`].
pub trait AbstractifyHostValue {
    fn abstractify(&self, config: &DtypeConfig) -> Result<ShapedArray, SourceError>;
}

impl AbstractifyHostValue for ShapedArray {
    fn abstractify(&self, _config: &DtypeConfig) -> Result<ShapedArray, SourceError> {
        Ok(self.clone())
    }
}

impl AbstractifyHostValue for ShapeDtypeStruct {
    fn abstractify(&self, _config: &DtypeConfig) -> Result<ShapedArray, SourceError> {
        Ok(self.to_shaped_array())
    }
}

impl AbstractifyHostValue for bool {
    fn abstractify(&self, _config: &DtypeConfig) -> Result<ShapedArray, SourceError> {
        Ok(shaped_abstractify_bool())
    }
}

impl AbstractifyHostValue for i8 {
    fn abstractify(&self, config: &DtypeConfig) -> Result<ShapedArray, SourceError> {
        Ok(shaped_abstractify_typed_array([], DType::Int8, config))
    }
}

impl AbstractifyHostValue for i16 {
    fn abstractify(&self, config: &DtypeConfig) -> Result<ShapedArray, SourceError> {
        Ok(shaped_abstractify_typed_array([], DType::Int16, config))
    }
}

impl AbstractifyHostValue for i32 {
    fn abstractify(&self, config: &DtypeConfig) -> Result<ShapedArray, SourceError> {
        Ok(shaped_abstractify_typed_array([], DType::Int32, config))
    }
}

impl AbstractifyHostValue for i64 {
    fn abstractify(&self, config: &DtypeConfig) -> Result<ShapedArray, SourceError> {
        shaped_abstractify_int(i128::from(*self), config)
    }
}

impl AbstractifyHostValue for i128 {
    fn abstractify(&self, config: &DtypeConfig) -> Result<ShapedArray, SourceError> {
        shaped_abstractify_int(*self, config)
    }
}

impl AbstractifyHostValue for u8 {
    fn abstractify(&self, config: &DtypeConfig) -> Result<ShapedArray, SourceError> {
        Ok(shaped_abstractify_typed_array([], DType::Uint8, config))
    }
}

impl AbstractifyHostValue for u16 {
    fn abstractify(&self, config: &DtypeConfig) -> Result<ShapedArray, SourceError> {
        Ok(shaped_abstractify_typed_array([], DType::Uint16, config))
    }
}

impl AbstractifyHostValue for u32 {
    fn abstractify(&self, config: &DtypeConfig) -> Result<ShapedArray, SourceError> {
        Ok(shaped_abstractify_typed_array([], DType::Uint32, config))
    }
}

impl AbstractifyHostValue for u64 {
    fn abstractify(&self, config: &DtypeConfig) -> Result<ShapedArray, SourceError> {
        Ok(shaped_abstractify_typed_array([], DType::Uint64, config))
    }
}

impl AbstractifyHostValue for f32 {
    fn abstractify(&self, config: &DtypeConfig) -> Result<ShapedArray, SourceError> {
        Ok(shaped_abstractify_typed_array([], DType::Float32, config))
    }
}

impl AbstractifyHostValue for f64 {
    fn abstractify(&self, config: &DtypeConfig) -> Result<ShapedArray, SourceError> {
        Ok(shaped_abstractify_float(config))
    }
}

/// Source `shaped_abstractify`: convert a host scalar or array descriptor into [`ShapedArray`].
pub fn shaped_abstractify<T: AbstractifyHostValue + ?Sized>(
    value: &T,
    config: &DtypeConfig,
) -> Result<ShapedArray, SourceError> {
    value.abstractify(config)
}
