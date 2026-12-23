//! Backward-compatible export fixture descriptors.

use std::collections::BTreeMap;

use super::export_back_compat_test_util::{CompatArray, CompatTestData};

pub mod cpu_digamma;
pub mod cpu_cholesky_lapack_potrf;
pub mod cpu_eig_lapack_geev;
pub mod cpu_eigh_lapack_syev;
pub mod cpu_hessenberg_lapack_gehrd;
pub mod cpu_lgamma;
pub mod cpu_lu_lapack_getrf;
pub mod cpu_qr_lapack_geqrf;
pub mod cpu_schur_lapack_gees;
pub mod cpu_svd_lapack_gesdd;
pub mod cpu_triangular_solve_blas_trsm;
pub mod cpu_tridiagonal_solve_lapack_gtsv;
pub mod cpu_tridiagonal_lapack_sytrd_hetrd;
pub mod cuda_digamma;
pub mod cuda_lgamma;
pub mod cuda_cholesky_solver_potrf;
pub mod cuda_eigh_cusolver_syev;
pub mod cuda_lu_cusolver_getrf;
pub mod cuda_lu_pivots_to_permutation;
pub mod cuda_qr_cusolver_geqrf;
pub mod cuda_svd_cusolver_gesvd;
pub mod cuda_threefry2x32;
pub mod cuda_tridiagonal_cusolver_sytrd;
pub mod cuda_tridiagonal_solve;
pub mod rocm_cholesky_solver_potrf;
pub mod rocm_eigh_hipsolver_syev;
pub mod rocm_lu_pivots_to_permutation;
pub mod rocm_lu_rocsolver_getrf;
pub mod rocm_qr_hipsolver_geqrf;
pub mod rocm_svd_hipsolver_gesvd;
pub mod rocm_threefry2x32;
pub mod rocm_tridiagonal_hipsolver_sytrd;
pub mod pallas;
#[allow(non_snake_case)]
pub mod tpu_ApproxTopK;
#[allow(non_snake_case)]
pub mod tpu_Eigh;
#[allow(non_snake_case)]
pub mod tpu_Lu;
#[allow(non_snake_case)]
pub mod tpu_Qr;
#[allow(non_snake_case)]
pub mod tpu_Sharding;
pub mod stablehlo_dynamic_approx_top_k;
pub mod stablehlo_dynamic_rng_bit_generator;
pub mod stablehlo_dynamic_top_k;
pub mod gpu_eigh_solver_syev;
pub mod shardy_sharding_ops_with_different_meshes;
pub mod tpu_stablehlo_dynamic_reduce_window;
pub mod annotate_data_placement;
pub mod export_with_memory_space;
pub mod export_with_multiple_meshes;
pub mod export_with_specified_sharding;
pub mod export_with_unspecified_sharding;

pub(super) fn dated_fixtures(
    platform: &str,
    custom_call: &str,
    operation: &str,
) -> BTreeMap<&'static str, CompatTestData> {
    ["f32", "f64"]
        .into_iter()
        .map(|dtype| {
            (
                dtype,
                CompatTestData {
                    testdata_version: 1,
                    platform: platform.to_owned(),
                    custom_call_targets: vec![custom_call.to_owned()],
                    serialized_date: "2026-10-26".to_owned(),
                    inputs: vec![CompatArray::new([5], dtype)],
                    expected_outputs: vec![CompatArray::new([5], dtype)],
                    mlir_module_text: format!(
                        "module @jit_{operation} {{ stablehlo.custom_call @{custom_call} }}"
                    ),
                    mlir_module_serialized: Vec::new(),
                    xla_call_module_version: 10,
                    nr_devices: 1,
                },
            )
        })
        .collect()
}

pub(super) fn fixture_set(
    date: &str,
    version: u32,
    shape: &[usize],
    input_count: usize,
    output_count: usize,
    operation: &str,
    dtype_targets: &[(&'static str, &'static [&'static str])],
) -> BTreeMap<&'static str, CompatTestData> {
    dtype_targets
        .iter()
        .map(|(dtype, targets)| {
            (
                *dtype,
                CompatTestData {
                    testdata_version: 1,
                    platform: "cpu".to_owned(),
                    custom_call_targets: targets.iter().map(|target| (*target).to_owned()).collect(),
                    serialized_date: date.to_owned(),
                    inputs: (0..input_count)
                        .map(|_| CompatArray::new(shape.to_vec(), *dtype))
                        .collect(),
                    expected_outputs: (0..output_count)
                        .map(|_| CompatArray::new(shape.to_vec(), *dtype))
                        .collect(),
                    mlir_module_text: format!(
                        "module @jit_{operation} {{ stablehlo.custom_call @{} }}",
                        targets.join(", @")
                    ),
                    mlir_module_serialized: Vec::new(),
                    xla_call_module_version: version,
                    nr_devices: 1,
                },
            )
        })
        .collect()
}

pub(super) fn fixture_descriptor(
    date: &str,
    version: u32,
    operation: &str,
    targets: &[&str],
    input_shapes: &[&[usize]],
    input_dtypes: &[&str],
    output_shapes: &[&[usize]],
    output_dtypes: &[&str],
) -> CompatTestData {
    assert_eq!(input_shapes.len(), input_dtypes.len());
    assert_eq!(output_shapes.len(), output_dtypes.len());
    CompatTestData {
        testdata_version: 1,
        platform: "cpu".to_owned(),
        custom_call_targets: targets.iter().map(|target| (*target).to_owned()).collect(),
        serialized_date: date.to_owned(),
        inputs: input_shapes
            .iter()
            .zip(input_dtypes)
            .map(|(shape, dtype)| CompatArray::new((*shape).to_vec(), *dtype))
            .collect(),
        expected_outputs: output_shapes
            .iter()
            .zip(output_dtypes)
            .map(|(shape, dtype)| CompatArray::new((*shape).to_vec(), *dtype))
            .collect(),
        mlir_module_text: format!(
            "module @jit_{operation} {{ stablehlo.custom_call @{} }}",
            targets.join(", @")
        ),
        mlir_module_serialized: Vec::new(),
        xla_call_module_version: version,
        nr_devices: 1,
    }
}

pub(super) fn platform_fixture_descriptor(
    platform: &str,
    date: &str,
    version: u32,
    operation: &str,
    targets: &[&str],
    input_shapes: &[&[usize]],
    input_dtypes: &[&str],
    output_shapes: &[&[usize]],
    output_dtypes: &[&str],
) -> CompatTestData {
    let mut data = fixture_descriptor(
        date,
        version,
        operation,
        targets,
        input_shapes,
        input_dtypes,
        output_shapes,
        output_dtypes,
    );
    data.platform = platform.to_owned();
    data
}
