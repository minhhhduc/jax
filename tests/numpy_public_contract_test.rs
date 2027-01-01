#[path = "common/numeric.rs"]
mod numeric;
use jax::{
    _src::{core::CoreIrError, dtypes::DType},
    numpy,
};
use numeric::{case, check, check_result, input, run_result};

#[test]
fn public_numpy_facade_reexports_source_modules_and_contracts() {
    assert!(numpy::has_numpy_module("fft"));
    assert!(numpy::has_numpy_module("linalg"));
    assert!(!numpy::has_numpy_module("scipy"));

    run_result("add_zeros", |x, s| {
        let zeros = numpy::lax_numpy::zeros(&numpy::shape(x)?, DType::Float32)?;
        let y = numpy::add(x, &zeros)?;
        assert_eq!(serde_json::json!(numpy::shape(&y)?), s["output"]["shape"]);
        Ok(y)
    });
    let s = case("polyval");
    let y = numpy::polyval(
        input(s, "x").as_slice().unwrap(),
        s["point"].as_f64().unwrap(),
    );
    check(s, &[y], &[]);
    let name = if jax::_src::abstract_arrays::dtype_config().enable_x64 {
        "blackman_x64"
    } else {
        "blackman_x32"
    };
    check_result(
        name,
        numpy::blackman(case(name)["length"].as_u64().unwrap() as _).unwrap(),
    );
    let add = case("add_zeros");
    let info = numpy::UfuncInfo::new(
        "add",
        add["nin"].as_u64().unwrap() as _,
        add["nout"].as_u64().unwrap() as _,
        None,
    );
    assert_eq!(serde_json::json!(info.nargs()), add["nargs"]);
}

#[test]
fn public_numpy_linalg_inventory_matches_source() {
    assert!(numpy::linalg::has_linalg_export("matmul"));
    assert!(numpy::linalg::has_linalg_export("vector_norm"));
    assert!(numpy::linalg::has_linalg_export("tensorinv"));
    assert!(!numpy::linalg::has_linalg_export("not_an_export"));
}

#[test]
fn unsupported_numpy_native_names_remain_explicit() {
    assert!(matches!(
        numpy::native_boundary("array_repr"),
        CoreIrError::UnsupportedProvider {
            operation: "array_repr"
        }
    ));
    assert!(matches!(
        numpy::linalg::native_boundary("eig"),
        CoreIrError::UnsupportedProvider { operation: "eig" }
    ));
}
