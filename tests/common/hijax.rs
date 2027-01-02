#[path = "numeric.rs"]
mod numeric;
use jax::_src::{
    dtypes::DType,
    numpy::hijax::{EinsumContract, EinsumOptimize, NonzeroContract, SearchSortedContract},
};
use numeric::{case, check, input, operand};
use serde_json::{Value, json};

pub fn contracts(prefix: &str) {
    let get = |key: &str| case(&format!("{prefix}{key}"));
    let s = get("search");
    let (x, q) = (operand(s, "x"), operand(s, "query"));
    let search = |opts: &Value| {
        SearchSortedContract::new(
            &x,
            &q,
            opts["side"].as_str().unwrap(),
            s["dimension"].as_i64().unwrap() as isize,
            s["batch_dims"].as_i64().unwrap() as isize,
            s["method"].as_str().unwrap(),
            DType::Int32,
        )
    };
    assert_eq!(json!(search(s).unwrap().out_shape), s["output"]["shape"]);
    let bad = get("bad_side");
    numeric::check_error(bad, search(bad).unwrap_err());

    let s = get("nonzero");
    let (x, fill) = (operand(s, "x"), operand(s, "fill"));
    let nz = |opts: &Value, fills: &[_]| {
        let axes: Option<Vec<isize>> = serde_json::from_value(opts["axes"].clone()).unwrap();
        NonzeroContract::new(
            &x,
            s["size"].as_i64().unwrap() as isize,
            axes.as_deref(),
            fills,
            DType::Int32,
        )
    };
    let result = nz(s, &[&fill, &fill]).unwrap();
    assert_eq!(json!(result.axes), s["normalized"]);
    assert_eq!(json!(result.out_shape), s["output"]["shape"]);
    if prefix.is_empty() {
        let bad = case("duplicate_axes");
        numeric::check_error(bad, nz(bad, &[]).unwrap_err());
    }

    let s = get("einsum");
    let (a, b) = (input(s, "x"), input(s, "y"));
    let eq = EinsumContract::new(
        s["subscripts"].as_str().unwrap(),
        &[a.shape(), b.shape()],
        EinsumOptimize::Auto,
        None,
        None,
    )
    .unwrap();
    assert_eq!(eq.subscripts, s["normalized"]);
    let (shape, values) = eq
        .execute_f64(&[&a, &b].map(|x| (x.shape(), x.as_slice().unwrap())))
        .unwrap();
    check(s, &values, &shape);
}
