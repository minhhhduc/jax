use jax::_src::blocked_sampler::{block_bounds, num_blocks};
use jax::_src::buffer_callback::BufferCallbackOptions;
use jax::_src::callback::{CallbackKind, CallbackSpec};
use jax::_src::checkify::{CheckifyError, ErrorCategory};
use jax::_src::custom_batching::CustomVmapOptions;
use jax::_src::custom_partitioning::CustomPartitioningOptions;

#[test]
fn transforms_helpers_behave_as_expected() {
    assert_eq!(num_blocks(10, 4), 3);
    assert_eq!(num_blocks(10, 0), 0);
    assert_eq!(block_bounds(2, 4, 10), (8, 10));

    let bc = BufferCallbackOptions::default();
    assert!(!bc.command_buffer_compatible);

    let pure = CallbackSpec::pure(None);
    assert_eq!(pure.kind, CallbackKind::Pure);
    let io = CallbackSpec::io(true, Some("expand_dims".into()));
    assert!(io.ordered);

    assert!(CheckifyError::ok().throw().is_ok());
    let err = CheckifyError::fail(1, ErrorCategory::Div, "div by zero");
    assert_eq!(err.throw().unwrap_err(), "div by zero");

    let cv = CustomVmapOptions::new("my_vmap", vec![0]);
    assert_eq!(cv.nondiff_argnums, vec![0]);

    let cp = CustomPartitioningOptions::new("my_part", vec![1]);
    assert_eq!(cp.static_argnums, vec![1]);
}
