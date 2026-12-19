//! Port of core cases from `jax/tests/pmap_test.py`.
use jax::_src::pmap::PmapOptions;

#[test]
fn pmap_default_axes() {
    let opts = PmapOptions::default();
    assert_eq!(opts.in_axes, Some(0));
    assert_eq!(opts.out_axes, Some(0));
}
