use jax::_src::array::PjrtElement;
use jax::_src::core::CoreIrValue;
use jax::_src::dtypes::DType;
use jax::_src::flatten_util::ravel_list;
use jax::_src::numpy::lax_numpy;
use jax::Array;
use ndarray::{ArrayD, ArrayViewD, IxDyn};

fn put<T: PjrtElement>(dims: &[usize], data: &[T]) -> CoreIrValue {
    let view = ArrayViewD::from_shape(IxDyn(dims), data).expect("fixture shape");
    lax_numpy::asarray(view).expect("upload fixture")
}

fn host<T: PjrtElement>(value: &CoreIrValue) -> ArrayD<T> {
    Array::from_core(value.clone())
        .expect("concrete operand")
        .to_host::<T>()
        .expect("typed readback")
}

fn shape(value: &CoreIrValue) -> Vec<usize> {
    lax_numpy::shape(value).expect("shape metadata")
}

fn dtype(value: &CoreIrValue) -> DType {
    Array::from_core(value.clone())
        .expect("concrete operand")
        .dtype()
}

#[test]
fn ravel_and_unravel_empty_and_same_dtype_leaves() {
    let (empty, unravel_empty) = ravel_list(&[]).unwrap();
    assert_eq!(shape(&empty), vec![0]);
    assert_eq!(dtype(&empty), DType::Float32);
    assert!(unravel_empty.unravel(&empty).unwrap().is_empty());

    let a = put(&[2, 2], &[1.0_f32, 2.0, 3.0, 4.0]);
    let b = put(&[2], &[5.0_f32, 6.0]);
    let (flat, unravel) = ravel_list(&[a.clone(), b.clone()]).unwrap();
    assert_eq!(shape(&flat), vec![6]);
    assert_eq!(dtype(&flat), DType::Float32);
    let back = unravel.unravel(&flat).unwrap();
    assert_eq!(back.len(), 2);
    assert_eq!(shape(&back[0]), vec![2, 2]);
    assert_eq!(host::<f32>(&back[0]), host::<f32>(&a));
    assert_eq!(host::<f32>(&back[1]), host::<f32>(&b));
}

#[test]
fn ravel_promotes_mixed_dtypes_and_checks_unravel_dtype() {
    let a = put(&[2], &[1_i32, 2]);
    let b = put(&[1], &[3.5_f64]);
    let (flat, unravel) = ravel_list(&[a.clone(), b.clone()]).unwrap();
    assert_eq!(shape(&flat), vec![3]);
    assert_eq!(dtype(&flat), DType::Float64);

    let wrong = put(&[3], &[1.0_f32, 2.0, 3.5]);
    assert!(unravel.unravel(&wrong).is_err());

    let back = unravel.unravel(&flat).unwrap();
    assert_eq!(dtype(&back[0]), DType::Int32);
    assert_eq!(host::<i32>(&back[0]), host::<i32>(&a));
    assert_eq!(dtype(&back[1]), DType::Float64);
    assert_eq!(host::<f64>(&back[1]), host::<f64>(&b));
}

#[test]
fn ravel_and_unravel_single_leaf_keeps_its_shape() {
    let a = put(&[2, 2], &[1.0_f32, 2.0, 3.0, 4.0]);
    let (flat, unravel) = ravel_list(std::slice::from_ref(&a)).unwrap();
    assert_eq!(shape(&flat), vec![4]);
    let back = unravel.unravel(&flat).unwrap();
    assert_eq!(back.len(), 1);
    assert_eq!(shape(&back[0]), vec![2, 2]);
    assert_eq!(host::<f32>(&back[0]), host::<f32>(&a));
}

#[test]
fn unravel_rejects_flat_operand_of_the_wrong_length() {
    let a = put(&[2], &[1.0_f32, 2.0]);
    let b = put(&[2], &[3.0_f32, 4.0]);
    let (_flat, unravel) = ravel_list(&[a, b]).unwrap();
    let short = put(&[3], &[1.0_f32, 2.0, 3.0]);
    assert!(unravel.unravel(&short).is_err());
}
