#[path = "common/numeric.rs"]
mod numeric;
use jax::_src::lax::lax::{GatherDimensionNumbers, gather};
use numeric::{dims, index_mode, operand, run_group};

#[test]
fn gather_matches_jax() {
    run_group("lax_gather_", |x, s| {
        let numbers = GatherDimensionNumbers {
            offset_dims: dims(s, "offset_dims"),
            collapsed_slice_dims: dims(s, "collapsed_slice_dims"),
            start_index_map: dims(s, "start_index_map"),
            operand_batching_dims: dims(s, "operand_batching_dims"),
            start_indices_batching_dims: dims(s, "start_indices_batching_dims"),
        };
        gather(
            x,
            &operand(s, "indices"),
            numbers,
            &dims(s, "slice_sizes"),
            index_mode(s),
        )
    });
}
