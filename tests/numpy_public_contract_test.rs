use std::any::Any;

use jax::{
    _src::{core::CoreIrError, dtypes::DType, ndarray_host::NdArrayValue},
    numpy,
};

#[test]
fn public_numpy_facade_reexports_source_modules_and_contracts() {
    assert!(numpy::has_numpy_module("fft"));
    assert!(numpy::has_numpy_module("linalg"));
    assert!(!numpy::has_numpy_module("scipy"));

    let values = numpy::lax_numpy::array(vec![1.0, 2.0]);
    let zeros = numpy::lax_numpy::zeros(&[2], DType::Float32).unwrap();
    let sum = numpy::add(&values, &zeros).unwrap();
    assert_eq!(numpy::shape(&sum).unwrap(), vec![2]);

    assert_eq!(numpy::polyval(&[2.0, 1.0], 3.0), 7.0);
    let window = numpy::blackman(3).unwrap();
    let host = (&*window as &dyn Any)
        .downcast_ref::<NdArrayValue>()
        .expect("expected NdArrayValue");
    assert_eq!(host.shape(), &[3]);
    assert_eq!(numpy::UfuncInfo::new("add", 2, 1, None).nargs(), 2);
}

#[test]
fn public_numpy_linalg_inventory_matches_source() {
    assert!(numpy::linalg::has_linalg_export("matmul"));
    assert!(numpy::linalg::has_linalg_export("vector_norm"));
    assert!(numpy::linalg::has_linalg_export("tensorinv"));
    assert!(!numpy::linalg::has_linalg_export("not_an_export"));
}

#[test]
fn unsupported_numpy_native_names_remain_explicit() {
    assert!(matches!(
        numpy::native_boundary("array_repr"),
        CoreIrError::UnsupportedProvider {
            operation: "array_repr"
        }
    ));
    assert!(matches!(
        numpy::linalg::native_boundary("eig"),
        CoreIrError::UnsupportedProvider { operation: "eig" }
    ));
}
