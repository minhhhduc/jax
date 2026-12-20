use std::sync::Arc;

use jax::_src::xla_transform::{
    PipelineStage, clear_hlo_module_transformation, normalize_platforms,
    register_hlo_module_transformation, run_hlo_module_transformations,
};

#[test]
fn registers_runs_in_order_and_clears_transforms() {
    assert_eq!(normalize_platforms(None), vec!["cpu"]);
    assert_eq!(
        normalize_platforms(Some(&["cpu", "cpu", "tpu"])),
        vec!["cpu", "tpu"]
    );

    let pass_name_1 = "test_pass_1_pr100";
    let pass_name_2 = "test_pass_2_pr100";
    register_hlo_module_transformation(
        Arc::new(|bytes: &[u8]| {
            let mut out = bytes.to_vec();
            out.push(1);
            Some(out)
        }),
        pass_name_1,
        PipelineStage::PreScheduler,
        Some(&["cpu"]),
    );
    register_hlo_module_transformation(
        Arc::new(|bytes: &[u8]| {
            let mut out = bytes.to_vec();
            out.push(2);
            Some(out)
        }),
        pass_name_2,
        PipelineStage::PreScheduler,
        Some(&["cpu"]),
    );

    let result = run_hlo_module_transformations(vec![0], PipelineStage::PreScheduler, "cpu");
    assert_eq!(result, vec![0, 1, 2]);

    assert!(clear_hlo_module_transformation(
        pass_name_1,
        PipelineStage::PreScheduler,
        Some(&["cpu"])
    ));
    assert!(!clear_hlo_module_transformation(
        pass_name_1,
        PipelineStage::PreScheduler,
        Some(&["cpu"])
    ));
    assert!(clear_hlo_module_transformation(
        pass_name_2,
        PipelineStage::PreScheduler,
        Some(&["cpu"])
    ));
}

#[test]
fn public_xla_facade_reexports_pipeline_contract() {
    assert_eq!(
        jax::extend::xla::normalize_platforms(None),
        vec!["cpu"]
    );
    let name = "public_xla_facade_pr415";
    jax::extend::xla::register_hlo_module_transformation(
        Arc::new(|bytes: &[u8]| Some(bytes.to_vec())),
        name,
        jax::extend::xla::PipelineStage::PreScheduler,
        Some(&["cpu"]),
    );
    assert!(jax::extend::xla::clear_hlo_module_transformation(
        name,
        jax::extend::xla::PipelineStage::PreScheduler,
        Some(&["cpu"]),
    ));
}
