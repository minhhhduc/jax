use jax::_src::cudnn::fused_attention_stablehlo::{FusedAttentionConfig, MaskType};
use jax::_src::image::scale::resize_linear_1d;
use jax::_src::ops::scatter::scatter_add_1d;
use jax::_src::ops::special::logsumexp;
use jax::_src::thunky::thunky::ThunkOptions;

#[test]
fn src_subpackages_work() {
    let cfg = FusedAttentionConfig {
        scale: 0.125,
        mask_type: MaskType::Causal,
        is_causal_from_bottom_right: false,
    };
    assert_eq!(cfg.mask_type, MaskType::Causal);

    let resized = resize_linear_1d(&[0.0, 10.0], 4);
    assert_eq!(resized.len(), 4);
    assert!((resized[0] - 0.0).abs() < 1e-12);
    assert!((resized[3] - 10.0).abs() < 1e-12);

    let scattered = scatter_add_1d(&[1.0, 2.0, 3.0], &[0, 2, 0], &[4.0, 5.0, 1.0]).unwrap();
    assert_eq!(scattered, vec![6.0, 2.0, 8.0]);

    let lse = logsumexp(&[1000.0, 1000.0]);
    assert!((lse - (1000.0 + 2.0_f64.ln())).abs() < 1e-12);
    assert!(logsumexp(&[]).is_infinite());

    assert!(!ThunkOptions::default().eager);
}
