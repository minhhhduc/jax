#[path = "common/numeric.rs"]
mod numeric;
use jax::_src::{
    abstract_arrays::dtype_config,
    numpy::{indexing as ix, lax_numpy::stack},
};
use numeric::{operand, run_group};
use serde_json::from_value;

#[test]
fn coordinates() {
    let mode = if dtype_config().enable_x64 {
        "x64"
    } else {
        "x32"
    };
    run_group(&format!("nonzero_{mode}_"), |x, s| {
        let columns = ix::nonzero(
            x,
            from_value(s["size"].clone()).unwrap(),
            s["fill_value"].as_i64(),
        )?;
        stack(&columns, from_value(s["axis"].clone()).unwrap())
    });
    run_group(&format!("argwhere_{mode}_"), |x, _| ix::argwhere(x));
}

#[test]
fn differences_and_reordering() {
    run_group("diff_", |x, s| {
        let extra = |key: &str| s["inputs"].get(key).map(|_| operand(s, key));
        ix::diff(
            x,
            from_value(s["n"].clone()).unwrap(),
            from_value(s["axis"].clone()).unwrap(),
            extra("prepend").as_ref(),
            extra("append").as_ref(),
        )
    });
    let axes = |s: &serde_json::Value| from_value::<Option<Vec<isize>>>(s["axis"].clone()).unwrap();
    run_group("roll_", |x, s| {
        let shifts: Vec<_> = from_value(s["shift"].clone()).unwrap();
        ix::roll(x, &shifts, axes(s).as_deref())
    });
    run_group("flip_", |x, s| ix::flip(x, axes(s).as_deref()));
}
