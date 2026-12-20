use std::borrow::Cow;
use std::error::Error;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use num_bigint::BigInt;

use jax::_src::custom_api_util::ClassToken;
use jax::_src::effects::ShapeDim;
use jax::_src::typing::{
    DLDeviceType, DType, DTypeLike, DeprecatedArg, DuckTypedArray, ExtendedDType, Shape,
    SupportsDType, SupportsNdim, SupportsShape, SupportsSize, TypingError,
};

#[derive(Debug)]
struct ProviderError;

impl fmt::Display for ProviderError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("provider failed")
    }
}

impl Error for ProviderError {}

#[derive(Debug)]
struct ShapeGetterError(ProviderError);

impl fmt::Display for ShapeGetterError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("shape getter failed")
    }
}

impl Error for ShapeGetterError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        Some(&self.0)
    }
}

struct Metadata {
    calls: Arc<AtomicUsize>,
    dtype: DType,
    shape: Shape,
    size: BigInt,
    ndim: BigInt,
    fail: bool,
}

impl SupportsDType for Metadata {
    fn dtype(&self) -> Result<DType, TypingError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        if self.fail {
            Err(Box::new(ProviderError))
        } else {
            Ok(self.dtype)
        }
    }
}

impl SupportsShape for Metadata {
    fn shape(&self) -> Result<Cow<'_, [ShapeDim]>, TypingError> {
        if self.fail {
            Err(Box::new(ShapeGetterError(ProviderError)))
        } else {
            Ok(Cow::Owned(self.shape.clone()))
        }
    }
}

impl SupportsSize for Metadata {
    fn size(&self) -> Result<BigInt, TypingError> {
        Ok(self.size.clone())
    }
}

impl SupportsNdim for Metadata {
    fn ndim(&self) -> Result<BigInt, TypingError> {
        Ok(self.ndim.clone())
    }
}

fn accepts_duck_typed_array<T: DuckTypedArray>(_value: &T) {}

#[test]
fn provider_dtype_is_lazy_identity_preserving_and_fallible() {
    let calls = Arc::new(AtomicUsize::new(0));
    let provider = Arc::new(Metadata {
        calls: calls.clone(),
        dtype: DType::Float32,
        shape: vec![],
        size: BigInt::from(0),
        ndim: BigInt::from(0),
        fail: false,
    });
    let first = DTypeLike::provider(provider.clone());
    let second = first.clone();

    assert_eq!(calls.load(Ordering::SeqCst), 0);
    assert!(first.same_provider(&second));
    assert_eq!(first.provider_dtype().unwrap(), DType::Float32);
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    let failing = DTypeLike::provider(Arc::new(Metadata {
        calls: Arc::new(AtomicUsize::new(0)),
        dtype: DType::Float64,
        shape: vec![],
        size: BigInt::from(0),
        ndim: BigInt::from(0),
        fail: true,
    }));
    let error = failing.provider_dtype().unwrap_err();
    assert_eq!(
        error.to_string(),
        "provider dtype getter failed: provider failed"
    );
    assert!(error.source().is_some());
}

#[test]
fn dtype_like_keeps_source_origin_until_coercion() {
    let class = ClassToken::source("float", "typing-test-float");
    let extended = ExtendedDType::new("custom", DType::Uint32, DType::Float32, true);

    assert!(matches!(DTypeLike::name("float32"), DTypeLike::Name(_)));
    assert!(
        matches!(DTypeLike::scalar_class(class), DTypeLike::ScalarClass(token) if token == class)
    );
    assert!(matches!(
        DTypeLike::numpy_dtype(DType::Float32),
        DTypeLike::NumpyDType(DType::Float32)
    ));
    assert!(matches!(
        DTypeLike::extended(extended),
        DTypeLike::Extended(_)
    ));
}

#[test]
fn protocol_getters_preserve_owned_shapes_and_arbitrary_integer_metadata() {
    let metadata = Metadata {
        calls: Arc::new(AtomicUsize::new(0)),
        dtype: DType::Int32,
        shape: vec![
            ShapeDim::from(BigInt::from(1_u64) << 100),
            ShapeDim::from("batch"),
        ],
        size: BigInt::from(1_u64) << 120,
        ndim: BigInt::from(-7),
        fail: false,
    };
    let shape = metadata.shape().unwrap();

    assert_eq!(
        shape.as_ref()[0],
        ShapeDim::Integer(BigInt::from(1_u64) << 100)
    );
    assert_eq!(shape.as_ref()[1], ShapeDim::Symbolic("batch".to_owned()));
    assert_eq!(metadata.size().unwrap(), BigInt::from(1_u64) << 120);
    assert_eq!(metadata.ndim().unwrap(), BigInt::from(-7));
    accepts_duck_typed_array(&metadata);

    let borrowed = BorrowedShape {
        shape: vec![ShapeDim::from(3_i64)],
    };
    let borrowed_shape = borrowed.shape().unwrap();
    assert!(matches!(borrowed_shape, Cow::Borrowed(_)));

    let failing = Metadata {
        calls: Arc::new(AtomicUsize::new(0)),
        dtype: DType::Int32,
        shape: vec![],
        size: BigInt::from(0),
        ndim: BigInt::from(0),
        fail: true,
    };
    let error = failing.shape().unwrap_err();
    assert_eq!(error.to_string(), "shape getter failed");
    assert!(error.source().is_some());
}

struct BorrowedShape {
    shape: Shape,
}

impl SupportsDType for BorrowedShape {
    fn dtype(&self) -> Result<DType, TypingError> {
        Ok(DType::Int32)
    }
}

impl SupportsShape for BorrowedShape {
    fn shape(&self) -> Result<Cow<'_, [ShapeDim]>, TypingError> {
        Ok(Cow::Borrowed(&self.shape))
    }
}

#[test]
fn deprecated_arg_has_source_repr() {
    let value = DeprecatedArg::new();
    let alias = value.clone();
    let distinct = DeprecatedArg::default();
    assert!(value.same_identity(&alias));
    assert!(!value.same_identity(&distinct));
    assert_ne!(value, distinct);

    let mut value_hash = std::collections::hash_map::DefaultHasher::new();
    let mut alias_hash = std::collections::hash_map::DefaultHasher::new();
    let mut distinct_hash = std::collections::hash_map::DefaultHasher::new();
    value.hash(&mut value_hash);
    alias.hash(&mut alias_hash);
    distinct.hash(&mut distinct_hash);
    assert_eq!(value_hash.finish(), alias_hash.finish());
    assert_ne!(value_hash.finish(), distinct_hash.finish());
    assert_eq!(value.repr(), "Deprecated");
    assert_eq!(format!("{value:?}"), "Deprecated");
    assert_eq!(value.to_string(), "Deprecated");
}

#[test]
fn dlpack_device_codes_are_exact_and_unknown_values_fail() {
    let expected = [
        (1, DLDeviceType::kDLCPU),
        (2, DLDeviceType::kDLCUDA),
        (3, DLDeviceType::kDLCUDAHost),
        (10, DLDeviceType::kDLROCM),
        (11, DLDeviceType::kDLROCMHost),
        (20, DLDeviceType::kDLTPUHost),
        (14, DLDeviceType::kDLOneAPI),
    ];
    for (code, device) in expected {
        assert_eq!(DLDeviceType::try_from(code).unwrap(), device);
        assert_eq!(device as i32, code);
    }
    assert_eq!(
        DLDeviceType::try_from(BigInt::from(99))
            .unwrap_err()
            .value(),
        &BigInt::from(99)
    );
    let huge = BigInt::from(1_u8) << 200;
    let error = DLDeviceType::try_from(&huge).unwrap_err();
    assert_eq!(error.value(), &huge);
    assert_eq!(
        error.to_string(),
        format!("{huge} is not a valid DLDeviceType")
    );
    let negative_huge: BigInt = -(BigInt::from(1_u8) << 200usize);
    assert_eq!(
        DLDeviceType::try_from(&negative_huge).unwrap_err().value(),
        &negative_huge
    );
}

#[test]
fn typing_contract_batch_keeps_protocol_metadata_source_shaped() {
    let dtype = DTypeLike::name("float32");
    assert!(matches!(dtype, DTypeLike::Name(name) if name == "float32"));
    let shape: Shape = vec![ShapeDim::from("batch"), ShapeDim::from(4_i64)];
    assert_eq!(shape[0], ShapeDim::Symbolic("batch".to_owned()));
    assert_eq!(shape[1], ShapeDim::Integer(BigInt::from(4_i64)));
}
