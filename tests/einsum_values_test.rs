use jax::numpy::{array, einsum_arrays};

#[test]
fn einsum_values_covers_contraction_diagonal_and_free_drop() {
    let a = array([[1.0_f32, 2.0], [3.0, 4.0]]);
    let b = array([[5.0_f32, 6.0], [7.0, 8.0]]);

    let mat = einsum_arrays("ij,jk->ik", &[&a, &b]);
    assert_eq!(mat.shape(), &[2, 2]);
    assert_eq!(mat.as_f32_vec().unwrap(), vec![19.0, 22.0, 43.0, 50.0]);

    let dropped = einsum_arrays("ij,jk->k", &[&a, &b]);
    assert_eq!(dropped.shape(), &[2]);
    assert_eq!(dropped.as_f32_vec().unwrap(), vec![62.0, 72.0]);

    let tr = einsum_arrays("ii->", &[&a]);
    assert_eq!(tr.as_f32_vec().unwrap(), vec![5.0]);

    let diag = einsum_arrays("ii->i", &[&a]);
    assert_eq!(diag.shape(), &[2]);
    assert_eq!(diag.as_f32_vec().unwrap(), vec![1.0, 4.0]);

    let t = einsum_arrays("ij->ji", &[&a]);
    assert_eq!(t.as_f32_vec().unwrap(), vec![1.0, 3.0, 2.0, 4.0]);
}
