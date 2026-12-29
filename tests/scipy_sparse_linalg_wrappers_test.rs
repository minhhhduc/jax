use jax::_src::core::{CoreIrError, CoreIrValue};
use jax::numpy as jnp;
use jax::scipy::sparse::linalg::{
    bicgstab, bicgstab_with_options, cg, cg_with_options, gmres, gmres_with_options,
    IterativeSolveOptions,
};

#[test]
fn sparse_linalg_array_api_and_core_compat() {
    let a_spd = jnp::array([[4.0f32, 1.0], [1.0, 3.0]]);
    let b_spd = jnp::array([1.0f32, 2.0]);
    let (x_cg, info_cg): (jax::Array, Option<jax::Array>) =
        cg(&a_spd, &b_spd, 1e-6, 0.0, None);
    assert!(info_cg.is_none());
    assert_eq!(x_cg.shape(), vec![2]);

    let opts = IterativeSolveOptions::default();
    let (x_cg_opt, info_cg_opt) = cg_with_options(&a_spd, &b_spd, opts);
    assert!(info_cg_opt.is_none());
    assert_eq!(x_cg_opt.shape(), vec![2]);

    let a_ns = jnp::array([[3.0f32, 2.0], [0.0, 1.0]]);
    let b_ns = jnp::array([7.0f32, 2.0]);
    let (x_bi, info_bi) = bicgstab(&a_ns, &b_ns, 1e-6, 0.0, None);
    assert!(info_bi.is_none());
    assert_eq!(x_bi.shape(), vec![2]);

    let (x_bi_opt, info_bi_opt) = bicgstab_with_options(&a_ns, &b_ns, opts);
    assert!(info_bi_opt.is_none());
    assert_eq!(x_bi_opt.shape(), vec![2]);

    let (x_gm, info_gm) = gmres(&a_ns, &b_ns, 1e-6, 0.0, Some(2), None);
    assert!(info_gm.is_none());
    assert_eq!(x_gm.shape(), vec![2]);

    let (x_gm_opt, info_gm_opt) = gmres_with_options(&a_ns, &b_ns, opts);
    assert!(info_gm_opt.is_none());
    assert_eq!(x_gm_opt.shape(), vec![2]);

    // Higher-ranked fn-pointer backwards compatibility for &CoreIrValue.
    let _f_cg: for<'a, 'b> fn(
        &'a CoreIrValue,
        &'b CoreIrValue,
        f64,
        f64,
        Option<usize>,
    ) -> Result<(CoreIrValue, Option<CoreIrValue>), CoreIrError> = cg;
    let _f_bi: for<'a, 'b> fn(
        &'a CoreIrValue,
        &'b CoreIrValue,
        IterativeSolveOptions,
    ) -> Result<(CoreIrValue, Option<CoreIrValue>), CoreIrError> = bicgstab_with_options;
    let _f_gm: for<'a, 'b> fn(
        &'a CoreIrValue,
        &'b CoreIrValue,
        f64,
        f64,
        Option<usize>,
        Option<usize>,
    ) -> Result<(CoreIrValue, Option<CoreIrValue>), CoreIrError> = gmres;
}
