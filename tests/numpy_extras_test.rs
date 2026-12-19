use jax::_src::dtypes::DType;
use jax::_src::numpy::einsum::einsum;
use jax::_src::numpy::index_tricks::{c_concat, r_concat, slice_range};
use jax::_src::numpy::scalar_types;

#[test]
fn numpy_extras_einsum_index_tricks_and_scalars() {
    let (shape, data) = einsum(
        "ij,jk->ik",
        &[
            (&[2, 2], &[1.0, 2.0, 3.0, 4.0]),
            (&[2, 2], &[5.0, 6.0, 7.0, 8.0]),
        ],
    )
    .unwrap();
    assert_eq!(shape, vec![2, 2]);
    assert_eq!(data, vec![19.0, 22.0, 43.0, 50.0]);

    let (tr_shape, tr_data) = einsum("ii->", &[(&[2, 2], &[3.0, 1.0, 2.0, 7.0])]).unwrap();
    assert_eq!(tr_shape, Vec::<usize>::new());
    assert_eq!(tr_data, vec![10.0]);

    assert_eq!(r_concat(&[&[1.0, 2.0], &[3.0]]), vec![1.0, 2.0, 3.0]);
    let (c, r, cols) = c_concat(&[&[1.0, 2.0], &[10.0, 20.0]]).unwrap();
    assert_eq!((r, cols, c), (2, 2, vec![1.0, 10.0, 2.0, 20.0]));
    assert!(c_concat(&[&[1.0, 2.0], &[10.0]]).is_err());
    assert_eq!(slice_range(0.0, 3.0, 1.0).unwrap(), vec![0.0, 1.0, 2.0]);
    assert!(slice_range(0.0, 3.0, 0.0).is_err());

    assert_eq!(scalar_types::FLOAT32, DType::Float32);
    assert_eq!(scalar_types::BFLOAT16, DType::Bfloat16);
    assert_eq!(scalar_types::COMPLEX128, DType::Complex128);
}
