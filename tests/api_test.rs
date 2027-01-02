#[path = "common/numeric.rs"]
mod numeric;
use numeric::run;
use jax::{Array, block_until_ready, device_get};

#[test]
fn device_get_after_block_until_ready() {
    run("device_get", |x, _| {
        let arr = Array::from_core(x.clone()).unwrap();
        block_until_ready(&arr).unwrap();
        let host = device_get::<f32>(&arr).unwrap();
        jax::numpy::asarray(host).unwrap()
    });
}
