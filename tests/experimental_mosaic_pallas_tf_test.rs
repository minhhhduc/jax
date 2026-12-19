use jax::experimental::jax2tf::ConvertOptions;
use jax::experimental::mosaic::MosaicConfig;
use jax::experimental::pallas::BlockSpec;

#[test]
fn experimental_jax2tf_mosaic_pallas_work() {
    let tf = ConvertOptions::default();
    assert!(!tf.enable_xla);
    let m = MosaicConfig::default();
    assert!(m.target_arch.is_none());
    let bs = BlockSpec {
        block_shape: vec![Some(16), None],
    };
    assert_eq!(bs.block_shape.len(), 2);
}
