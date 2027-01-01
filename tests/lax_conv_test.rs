#[path = "common/numeric.rs"]
mod numeric;
use jax::_src::lax::lax::conv_general_dilated;
use numeric::{dims, operand, run_group};

#[test]
fn conv_general_dilated_matches_jax() {
    run_group("lax_conv_", |x, s| {
        let [lhs, rhs, out]: [String; 3] =
            serde_json::from_value(s["dimension_numbers"].clone()).unwrap();
        let padding: Vec<_> = serde_json::from_value(s["padding"].clone()).unwrap();
        conv_general_dilated(
            x,
            &operand(s, "y"),
            &lhs,
            &rhs,
            &out,
            &dims(s, "window_strides"),
            &padding,
            &dims(s, "lhs_dilation"),
            &dims(s, "rhs_dilation"),
            s["feature_group_count"].as_u64().unwrap() as usize,
        )
    });
}
