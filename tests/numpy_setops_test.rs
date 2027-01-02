//! Set-constructor dtype preservation from JAX 0.12.1.
#[path = "common/numeric.rs"]
mod numeric;
use jax::_src::numpy::setops as set;
use numeric::{case, check_result, mode, names, operand};

#[test]
fn setops_contract_preserves_common_dtype() {
    let prefix = format!("setops_{}_", mode());
    for name in names(&prefix) {
        let s = case(name);
        let (x, y) = (operand(s, "x"), operand(s, "y"));
        let out = match s["op"].as_str().unwrap() {
            "union1d" => set::union1d(&x, &y),
            "intersect1d" => set::intersect1d(&x, &y),
            "setdiff1d" => set::setdiff1d(&x, &y),
            "setxor1d" => set::setxor1d(&x, &y),
            other => panic!("{name}: unexpected set op {other}"),
        }
        .unwrap();
        check_result(name, out);
    }
}
