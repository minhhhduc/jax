#[path = "common/numeric.rs"]
mod numeric;
use jax::_src::lax::lax::{ScatterDimensionNumbers, scatter, scatter_add, scatter_mul};
use numeric::{dims, index_mode, operand, run_group};

#[test]
fn scatter_matches_jax() {
    run_group("lax_scatter_", |x, s| {
        let numbers = ScatterDimensionNumbers {
            update_window_dims: dims(s, "update_window_dims"),
            inserted_window_dims: dims(s, "inserted_window_dims"),
            scatter_dims_to_operand_dims: dims(s, "scatter_dims_to_operand_dims"),
            operand_batching_dims: dims(s, "operand_batching_dims"),
            scatter_indices_batching_dims: dims(s, "scatter_indices_batching_dims"),
        };
        let op = match s["op"].as_str().unwrap() {
            "scatter_add" => scatter_add,
            "scatter_mul" => scatter_mul,
            "scatter" => scatter,
            op => panic!("unexpected op {op}"),
        };
        op(
            x,
            &operand(s, "indices"),
            &operand(s, "updates"),
            &numbers,
            index_mode(s),
        )
    });
}
