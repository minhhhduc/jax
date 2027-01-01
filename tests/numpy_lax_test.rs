//! Eager `jax.numpy` elementwise and shape operations over PJRT arrays.

use jax::Array;
use jax::_src::array::PjrtElement;
use jax::_src::core::{CoreIrValue, SourceErrorClass};
use jax::_src::dtypes::DType;
use jax::numpy::lax_numpy as jnp;
use ndarray::{ArrayD, IxDyn};

#[path = "common/jax_goldens.rs"]
mod jax_goldens;

fn put<T: PjrtElement>(shape: &[usize], data: Vec<T>) -> CoreIrValue {
    jnp::asarray(ArrayD::from_shape_vec(IxDyn(shape), data).unwrap()).unwrap()
}

fn arr(shape: &[usize], data: Vec<f32>) -> CoreIrValue {
    put(shape, data)
}

fn array_of(value: &CoreIrValue) -> Array {
    Array::from_core(value.clone()).expect("expected JAX Array")
}

fn i32_data(value: &CoreIrValue) -> Vec<i32> {
    to_vec::<i32>(value)
}

fn f32_data(value: &CoreIrValue) -> Vec<f32> {
    to_vec::<f32>(value)
}

fn bool_data(value: &CoreIrValue) -> Vec<bool> {
    to_vec::<bool>(value)
}

fn to_vec<T: PjrtElement>(value: &CoreIrValue) -> Vec<T> {
    array_of(value)
        .to_host::<T>()
        .expect("expected matching dtype")
        .iter()
        .copied()
        .collect()
}

#[test]
fn reduction_axis_contract_rejects_duplicates_and_out_of_range() {
    use jax::_src::numpy::reductions;

    let matrix = arr(&[2, 3], vec![1.0; 6]);
    assert!(reductions::sum(&matrix, Some(&[0, -2]), false).is_err());
    assert!(reductions::var(&matrix, Some(&[0, 3]), 0.0, false).is_err());
    assert_eq!(
        f32_data(&reductions::sum(&matrix, Some(&[-1]), false).unwrap()),
        vec![3.0, 3.0]
    );
}

#[test]
fn tensor_contraction_contract_validates_axes_and_dimensions() {
    use jax::_src::numpy::tensor_contractions::{
        validate_matmul_shapes, validate_tensordot_axes,
    };

    validate_tensordot_axes(&[2, 3], &[3, 4], &[1], &[0]).unwrap();
    assert!(validate_tensordot_axes(&[2, 3], &[4, 2], &[1], &[0]).is_err());
    assert!(validate_tensordot_axes(&[2, 3], &[3, 4], &[2], &[0]).is_err());
    assert!(validate_tensordot_axes(&[2, 2], &[2, 2], &[0, 0], &[0, 1]).is_err());
    validate_matmul_shapes(&[2, 3], &[3, 4]).unwrap();
    assert!(validate_matmul_shapes(&[2, 3], &[4, 2]).is_err());
}

fn close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (a, e) in actual.iter().zip(expected.iter()) {
        assert!((a - e).abs() < jax_goldens::tolerance(), "{actual:?} != {expected:?}");
    }
}

#[test]
fn elementwise_ufuncs_match_reference_values() {
    // Expectations live in `tests/fixtures/jax_goldens_v1.json`, generated from
    // pinned Python JAX 0.12.1 (`Py -> native`): output values/shapes/dtypes,
    // raise class/message, top-level jaxpr primitives and sum-gradients for
    // add, subtract, multiply, true_divide, maximum, minimum, negative, abs,
    // square, positive, sin, log, sqrt and floor.
    jax_goldens::run_fixture();
}

fn operand(spec: &serde_json::Value, i: &str) -> CoreIrValue {
    let x = &spec["inputs"][i];
    if x["dtype"] == "float32" {
        return jnp::asarray(float_input(x, i)).unwrap();
    }
    let shape: Vec<usize> = serde_json::from_value(x["shape"].clone()).unwrap();
    if x["dtype"] == "uint8" {
        return put::<u8>(&shape, serde_json::from_value(x["values"].clone()).unwrap());
    }
    if x["dtype"] == "int32" {
        return put::<i32>(&shape, serde_json::from_value(x["values"].clone()).unwrap());
    }
    panic!("unsupported input {x}")
}

fn float_input(x: &serde_json::Value, i: &str) -> ArrayD<f32> {
    assert_eq!(x["dtype"], "float32");
    let shape: Vec<usize> = serde_json::from_value(x["shape"].clone()).unwrap();
    ArrayD::from_shape_vec(
        IxDyn(&shape),
        x["values"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| jax_goldens::parse_value(value, i))
            .collect(),
    )
    .unwrap()
}

fn verify(spec: &serde_json::Value, name: &str, value: CoreIrValue) {
    verify_output(spec, &spec["output"][name], name, value);
}

fn verify_output(
    spec: &serde_json::Value,
    out: &serde_json::Value,
    name: &str,
    value: CoreIrValue,
) {
    assert_eq!(
        serde_json::json!(array_of(&value).shape()),
        out["shape"],
        "{name}"
    );
    match out["dtype"].as_str().unwrap() {
        "uint8" => assert_eq!(
            serde_json::json!(to_vec::<u8>(&value)),
            out["values"],
            "{name}"
        ),
        "int32" => assert_eq!(serde_json::json!(i32_data(&value)), out["values"], "{name}"),
        "bool" => assert_eq!(
            serde_json::json!(bool_data(&value)),
            out["values"],
            "{name}"
        ),
        "float32" | "float64" => {
            let actual = if out["dtype"] == "float32" {
                f32_data(&value).into_iter().map(f64::from).collect()
            } else {
                to_vec::<f64>(&value)
            };
            let expected = out["values"].as_array().unwrap();
            assert_eq!(actual.len(), expected.len());
            for (x, y) in actual.iter().zip(expected) {
                let y = if out["dtype"] == "float32" {
                    f64::from(jax_goldens::parse_value(y, name))
                } else {
                    y.as_f64().unwrap()
                };
                if y.is_nan() {
                    assert!(x.is_nan(), "{name}: {x} != NaN");
                } else if let Some(tol) = spec["atol"].as_f64().filter(|_| y.is_finite()) {
                    let bound = tol + out["rtol"].as_f64().unwrap_or_default() * y.abs();
                    assert!((x - y).abs() < bound, "{name}: {x} != {y}");
                } else {
                    assert_eq!(*x, y, "{name}");
                }
            }
        }
        dt => panic!("unsupported output {dt}"),
    }
}

fn check_factors(call: &serde_json::Value, spec: &serde_json::Value, result: &[CoreIrValue]) {
    use ndarray::{Array2, Ix2};
    let op = call["op"].as_str().unwrap();
    let limit = |key: &str| call["limits"][key].as_f64().unwrap();
    let input = |key: &str| {
        float_input(&spec["inputs"][key], key)
            .into_dimensionality::<Ix2>()
            .unwrap()
    };
    let matrix = |x| {
        array_of(x)
            .to_host::<f32>()
            .unwrap()
            .into_dimensionality::<Ix2>()
            .unwrap()
    };
    let check = |label: &str, delta: Array2<f32>, bound: f64| {
        let norm = delta
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            .sqrt();
        assert!(norm < bound, "{op} {label}: {norm} >= {bound}");
    };
    let eye = input("eye");
    let reconstructed = match (op, result) {
        ("linalg.qr", [q, r]) => {
            let q = matrix(q);
            check("Q.T Q", q.t().dot(&q) - &eye, limit("orthogonality"));
            q.dot(&matrix(r))
        }
        ("linalg.svd", [u, s, vt]) => {
            let (u, vt) = (matrix(u), matrix(vt));
            for (label, x) in [("U", &u), ("Vt", &vt)] {
                let gram = x.t().dot(x);
                for (&v, &target) in gram.iter().zip(&eye) {
                    let error = f64::from((v - target).abs());
                    let bound = limit("unitary") + limit("unitary") * f64::from(target.abs());
                    assert!(
                        error <= bound,
                        "{op} {label} orthogonality: {error} > {bound}"
                    );
                }
            }
            (u * ndarray::Array1::from(f32_data(s))).dot(&vt)
        }
        _ => panic!("unexpected factors for {op}"),
    };
    check(
        "reconstruction",
        reconstructed - input("spd"),
        limit("residual"),
    );
}

fn run_group(group: &str) {
    let root = jax_goldens::load_fixture();
    let extra = root["randomized"].as_array().unwrap();
    assert!(!extra.is_empty());
    for dataset in std::iter::once(&root["numeric"]).chain(extra) {
        let spec = &dataset[group];
        let calls = spec["calls"].as_array().unwrap();
        assert!(!calls.is_empty());
        for call in calls {
            let op = call["op"].as_str().unwrap();
            if op == "array" {
                let [name] = call["args"].as_array().unwrap().as_slice() else {
                    panic!("{call}")
                };
                let key = name.as_str().unwrap();
                let x = float_input(&spec["inputs"][key], key);
                verify_output(spec, &call["output"], op, jnp::array(x.view()).unwrap());
                continue;
            }
            let args: Vec<_> = call["args"]
                .as_array()
                .unwrap()
                .iter()
                .map(|k| operand(spec, k.as_str().unwrap()))
                .collect();
            let opts = &call["options"];
            let axis = opts["axis"].as_i64().map(|a| a as isize);
            let dtype = match opts["dtype"].as_str() {
                Some("float64") => Some(DType::Float64),
                Some("float32") => Some(DType::Float32),
                Some("int32") => Some(DType::Int32),
                None => None,
                other => panic!("unsupported dtype {other:?}"),
            };
            macro_rules! option {
                ($key:literal) => {
                    serde_json::from_value(opts[$key].clone()).unwrap()
                };
            }
            use jax::_src::numpy::{lax_numpy as np, reductions as red, ufuncs as uf};
            use jax::_src::numpy::{linalg as la, tensor_contractions as tc};
            macro_rules! dispatch {
                ($($module:ident { $($name:ident),+ $(,)? })+) => {
                    match op {
                        $($(stringify!($name) => $module::$name,)+)+
                        _ => panic!("unsupported call {call}"),
                    }
                };
            }
            let output_r = match (op, args.as_slice()) {
                ("linalg.qr", [x]) => {
                    la::qr(x, opts["mode"].as_str().unwrap()).map(|(q, r)| vec![q.unwrap(), r])
                }
                ("linalg.svd", [x]) => la::svd(x, option!("full_matrices"), option!("compute_uv"))
                    .map(|(u, s, vt)| vec![u.unwrap(), s, vt.unwrap()]),
                ("linalg.eigh", [x]) => la::eigh(x).map(|(w, v)| vec![w, v.unwrap()]),
                ("linalg.slogdet", [x]) => la::slogdet(x).map(|(s, l)| vec![s, l]),
                ("broadcast_shapes", []) => {
                    let shapes: Vec<Vec<usize>> = option!("shapes");
                    let refs: Vec<_> = shapes.iter().map(Vec::as_slice).collect();
                    match jnp::broadcast_shapes(&refs) {
                        Ok(shape) => {
                            assert_eq!(serde_json::json!(shape), call["metadata"]);
                            continue;
                        }
                        Err(e) => Err(e),
                    }
                }
                ("shape" | "ndim" | "size" | "isscalar", [x]) => {
                    let value = match op {
                        "isscalar" => serde_json::json!(np::isscalar(x).unwrap()),
                        "shape" => serde_json::json!(jnp::shape(x).unwrap()),
                        "ndim" => serde_json::json!(jnp::ndim(x).unwrap()),
                        _ => serde_json::json!(jnp::size(x, axis).unwrap()),
                    };
                    assert_eq!(value, call["metadata"], "{op}");
                    continue;
                }
                ("diag_indices_from", [x]) => np::diag_indices_from(x),
                ("triu_indices_from", [x]) => {
                    np::triu_indices_from(x, option!("k")).map(|(r, c)| vec![r, c])
                }
                ("tril_indices_from", [x]) => {
                    np::tril_indices_from(x, option!("k")).map(|(r, c)| vec![r, c])
                }
                ("vsplit", [x]) => jnp::vsplit(x, option!("indices_or_sections")),
                ("hsplit", [x]) => jnp::hsplit(x, option!("indices_or_sections")),
                ("dsplit", [x]) => jnp::dsplit(x, option!("indices_or_sections")),
                ("split", [x]) => jnp::split(x, option!("indices_or_sections"), option!("axis")),
                ("modf", [x]) => np::modf(x).map(|(f, i)| vec![f, i]),
                ("frexp", [x]) => np::frexp(x).map(|(m, e)| vec![m, e]),
                ("ix_", xs) => np::ix_(xs),
                ("packbits", [x]) => {
                    let order = opts["bitorder"].as_str().unwrap();
                    np::packbits(x, order)
                        .and_then(|p| np::unpackbits(&p, order).map(|u| vec![p, u]))
                }
                ("divmod", [x, y]) => uf::divmod(x, y).map(|(q, r)| vec![q, r]),
                ("broadcast_arrays", xs) => np::broadcast_arrays(xs),
                ("array_split", [x]) => {
                    np::array_split(x, option!("indices_or_sections"), option!("axis"))
                }
                ("unstack", [x]) => np::unstack(x, option!("axis")),
                ("diag_indices", []) => np::diag_indices(option!("n"), option!("ndim")),
                ("triu_indices", []) => {
                    np::triu_indices(option!("n"), option!("k"), None).map(|(r, c)| vec![r, c])
                }
                ("tril_indices", []) => {
                    np::tril_indices(option!("n"), option!("k"), None).map(|(r, c)| vec![r, c])
                }
                key => match key {
                    ("linalg.cholesky", [x]) => la::cholesky(x),
                    ("linalg.eigvalsh", [x]) => la::eigvalsh(x),
                    ("linalg.trace", [x]) => la::trace(x),
                    ("linalg.diagonal", [x]) => la::diagonal(x, option!("offset")),
                    ("linalg.matrix_transpose", [x]) => la::matrix_transpose(x),
                    ("linalg.cross", [x, y]) => la::cross(x, y),
                    ("linalg.outer", [x, y]) => la::outer(x, y),
                    ("linalg.vecdot", [x, y]) => la::vecdot(x, y),
                    ("vecdot", [x, y]) => tc::vecdot(x, y),
                    ("tensordot", [x, y]) => {
                        let (a, b): (Vec<_>, Vec<_>) = option!("axes");
                        tc::tensordot(x, y, &a, &b)
                    }
                    ("indices", []) => np::indices(
                        &serde_json::from_value::<Vec<_>>(opts["dimensions"].clone()).unwrap(),
                    ),
                    ("compress", [mask, x]) => np::compress(mask, x, axis),
                    ("trim_zeros", [x]) => np::trim_zeros(x, opts["trim"].as_str().unwrap()),
                    ("count_nonzero", [x]) => red::count_nonzero(x, None, false),
                    ("trunc", [x]) => {
                        verify_output(spec, &call["output"], "fix", jnp::fix(x).unwrap());
                        jnp::trunc(x)
                    }
                    ("rollaxis", [x]) => jnp::rollaxis(x, option!("axis"), option!("start")),
                    ("ptp", [x]) => jnp::ptp(x, None, false),
                    ("average", [x]) => jnp::average(x, None, None, false),
                    ("average", [x, w]) => jnp::average(x, None, Some(w), false),
                    ("isclose", [x, y]) => jnp::isclose(x, y, option!("rtol"), option!("atol")),
                    ("allclose", [x, y]) => jnp::allclose(x, y, option!("rtol"), option!("atol")),
                    ("nan_to_num", [x]) => {
                        jnp::nan_to_num(x, option!("nan"), option!("posinf"), option!("neginf"))
                    }
                    ("zeros_like", [x]) => jnp::zeros_like(x, dtype),
                    ("ones_like", [x]) => jnp::ones_like(x, dtype),
                    ("full_like", [x]) => {
                        jnp::full_like(x, jax_goldens::parse_value(&opts["fill_value"], op))
                    }
                    ("geomspace", []) => jnp::geomspace(
                        option!("start"),
                        option!("stop"),
                        option!("num"),
                        option!("endpoint"),
                        dtype.unwrap(),
                    ),
                    ("identity", []) => jnp::identity(option!("n"), dtype.unwrap()),
                    ("empty_like", [x]) => jnp::empty_like(x, dtype),
                    ("diagflat", [x]) => jnp::diagflat(x, option!("k")),
                    ("tri", []) => {
                        jnp::tri(option!("N"), option!("M"), option!("k"), dtype.unwrap())
                    }
                    ("column_stack", xs) => jnp::column_stack(xs),
                    ("dstack", xs) => jnp::dstack(xs),
                    ("append", [x, y]) => jnp::append(x, y, axis),
                    ("rot90", [x]) => jnp::rot90(x, option!("k"), option!("axes")),
                    ("zeros" | "ones" | "full" | "empty", []) => {
                        let shape: Vec<usize> = option!("shape");
                        match op {
                            "zeros" => jnp::zeros(&shape, dtype.unwrap()),
                            "empty" => jnp::empty(&shape, dtype.unwrap()),
                            "ones" => jnp::ones(&shape, dtype.unwrap()),
                            _ => {
                                jnp::full(&shape, jax_goldens::parse_value(&opts["fill_value"], op))
                            }
                        }
                    }
                    ("arange", []) => jnp::arange(
                        jax_goldens::parse_value(&opts["start"], op),
                        jax_goldens::parse_value(&opts["stop"], op),
                        jax_goldens::parse_value(&opts["step"], op),
                    ),
                    ("linspace", []) => jnp::linspace(
                        option!("start"),
                        option!("stop"),
                        option!("num"),
                        option!("endpoint"),
                        dtype.unwrap(),
                    ),
                    ("logspace", []) => jnp::logspace(
                        option!("start"),
                        option!("stop"),
                        option!("num"),
                        option!("base"),
                        option!("endpoint"),
                        dtype.unwrap(),
                    ),
                    ("where", [a, b, x, y]) => {
                        jnp::greater(a, b).and_then(|cond| jnp::where_(&cond, x, y))
                    }
                    ("clip", [x, lo, hi]) => jnp::clip(x, Some(lo), Some(hi)),
                    ("clip", [x, bound]) => match opts["side"].as_str().unwrap() {
                        "min" => jnp::clip(x, Some(bound), None),
                        "max" => jnp::clip(x, None, Some(bound)),
                        side => panic!("unknown clip bound {side}"),
                    },
                    ("clip", [x]) => jnp::clip(x, None, None),
                    ("histogram_bin_edges", [x]) => {
                        np::histogram_bin_edges(x, option!("bins"), option!("range"))
                    }
                    ("resize", [x]) => np::resize(
                        x,
                        &serde_json::from_value::<Vec<_>>(opts["new_shape"].clone()).unwrap(),
                    ),
                    ("vander", [x]) => np::vander(x, option!("N"), option!("increasing")),
                    ("delete", [x]) => np::delete(
                        x,
                        &serde_json::from_value::<Vec<_>>(opts["obj"].clone()).unwrap(),
                    ),
                    ("insert", [x, v]) => np::insert(x, option!("obj"), v),
                    ("choose", [x, rest @ ..]) => np::choose(x, rest),
                    ("partition", [x]) => {
                        jax::_src::numpy::sorting::partition(x, option!("kth"), option!("axis"))
                    }
                    ("argpartition", [x]) => {
                        jax::_src::numpy::sorting::argpartition(x, option!("kth"), option!("axis"))
                    }
                    ("round", [x]) => np::round(x, option!("decimals")),
                    ("around", [x]) => np::around(x, option!("decimals")),
                    ("angle", [x]) => np::angle(x, option!("deg")),
                    ("trapezoid", [x]) => np::trapezoid(x, None, option!("dx")),
                    ("digitize", [x, b]) => np::digitize(x, b, option!("right")),
                    ("interp", [x, b, y]) => np::interp(x, b, y, option!("left"), option!("right")),
                    ("unwrap", [x]) => np::unwrap(x, None, option!("period")),
                    ("nansum", [x]) => red::nansum(x, None, false),
                    ("nanprod", [x]) => red::nanprod(x, None, false),
                    ("nanmin", [x]) => red::nanmin(x, None, false),
                    ("nanmax", [x]) => red::nanmax(x, None, false),
                    ("nanmean", [x]) => red::nanmean(x, None, false),
                    ("nanvar", [x]) => red::nanvar(x, None, option!("ddof"), false),
                    ("nanstd", [x]) => red::nanstd(x, None, option!("ddof"), false),
                    ("nancumsum", [x]) => red::nancumsum(x, axis),
                    ("nancumprod", [x]) => red::nancumprod(x, axis),
                    ("triu", [x]) => jnp::triu(x, option!("k")),
                    ("tril", [x]) => jnp::tril(x, option!("k")),
                    ("diag", [x]) => jnp::diag(x, option!("k")),
                    ("argmax", [x]) => jnp::argmax(x, axis, DType::Int32),
                    ("argmin", [x]) => jnp::argmin(x, axis, DType::Int32),
                    ("hstack", xs) => jnp::hstack(xs),
                    ("vstack", [x, y]) if group == "templates" => {
                        use jax::numpy::NumpyOperand;
                        jax::numpy::vstack(&[&array_of(x), &array_of(y)]).core_value()
                    }
                    ("vstack", xs) => jnp::vstack(xs),
                    ("pad", [x, c]) => jnp::pad(
                        x,
                        &serde_json::from_value::<Vec<_>>(opts["pad_width"].clone()).unwrap(),
                        c,
                    ),
                    ("eye", []) => jnp::eye(option!("N"), dtype.unwrap()),
                    ("cumsum", [x]) => jnp::cumsum(x, axis, dtype),
                    ("cumprod", [x]) => jnp::cumprod(x, axis, dtype),
                    ("repeat", [x]) => jnp::repeat(x, option!("repeats"), axis),
                    ("tile", [x]) => jnp::tile(
                        x,
                        &serde_json::from_value::<Vec<_>>(opts["reps"].clone()).unwrap(),
                    ),
                    ("take", [x]) => jnp::take(
                        x,
                        &serde_json::from_value::<Vec<_>>(opts["indices"].clone()).unwrap(),
                        axis,
                    ),
                    ("swapaxes", [x]) => jnp::swapaxes(x, option!("axis1"), option!("axis2")),
                    ("moveaxis", [x]) => {
                        jnp::moveaxis(x, option!("source"), option!("destination"))
                    }
                    (_, [x]) => (dispatch!(
                        np { isreal, iscomplex, ediff1d, flatnonzero, spacing }
                        jnp { deg2rad, rad2deg, radians, degrees, fabs, absolute, log10, signbit,
                            sinc, flipud, fliplr, trace, atleast_1d, atleast_2d, atleast_3d,
                            matrix_transpose, isnan, isinf, isfinite, ravel }
                        uf { invert, bitwise_not, bitwise_invert, arcsinh, arccosh, arctanh, real,
                            imag, conj, conjugate, rint }
                    ))(x),
                    (_, [x, y]) => (dispatch!(
                        np { extract, nextafter }
                        jnp { hypot, logaddexp2, fmax, fmin, vdot, inner, kron, heaviside,
                            copysign, dot, outer, matmul }
                        uf { bitwise_and, bitwise_or, bitwise_xor, left_shift, right_shift,
                            arctan2, floor_divide, fmod, ldexp, float_power }
                    ))(x, y),
                    _ => panic!("unsupported call {call}"),
                }
                .map(|x| vec![x]),
            };
            if let Some(error) = call.get("error") {
                let actual = output_r.unwrap_err();
                assert_eq!(
                    format!("{:?}", actual.source_class().unwrap()),
                    error["class"],
                    "{call}"
                );
                assert_eq!(actual.to_string(), error["message"], "{call}");
            } else {
                let output_py = call["outputs"]
                    .as_array()
                    .map(Vec::as_slice)
                    .unwrap_or_else(|| std::slice::from_ref(&call["output"]));
                let output_r = output_r.unwrap_or_else(|e| panic!("{op}: {e}"));
                assert_eq!(output_py.len(), output_r.len(), "{op}");
                if matches!(op, "linalg.qr" | "linalg.svd") {
                    check_factors(call, spec, &output_r);
                }
                for (expected, actual) in output_py.iter().zip(output_r) {
                    verify_output(spec, expected, op, actual);
                }
            }
        }
    }
}

#[test]
fn comparisons_and_logical_ops_return_bool_arrays() {
    let s = &jax_goldens::load_fixture()["numeric"]["comparisons"];
    let (x, y) = (operand(s, "left"), operand(s, "right"));
    let left = jnp::greater(&x, &y).unwrap();
    let right = jnp::less(&x, &y).unwrap();
    verify(s, "equal", jnp::equal(&x, &y).unwrap());
    verify(s, "not_equal", jnp::not_equal(&x, &y).unwrap());
    verify(s, "less_equal", jnp::less_equal(&x, &y).unwrap());
    verify(s, "greater_equal", jnp::greater_equal(&x, &y).unwrap());
    verify(s, "logical_not", jnp::logical_not(&left).unwrap());
    verify(s, "logical_or", jnp::logical_or(&left, &right).unwrap());
    verify(s, "logical_and", jnp::logical_and(&left, &right).unwrap());
    verify(s, "greater", left);
    verify(s, "less", right);
}

#[test]
fn shape_operations_preserve_data_layout() {
    let s = &jax_goldens::load_fixture()["numeric"]["layout"];
    let x = operand(s, "matrix");
    let dims = |key: &str| serde_json::from_value::<Vec<isize>>(s[key].clone()).unwrap();
    verify(s, "reshape", jnp::reshape(&x, &dims("target")).unwrap());
    verify(s, "inferred", jnp::reshape(&x, &dims("infer")).unwrap());
    let err = jnp::reshape(&x, &dims("invalid")).unwrap_err();
    let expected = &s["output"]["invalid"];
    assert_eq!(
        format!("{:?}", err.source_class().unwrap()),
        expected["class"]
    );
    assert_eq!(err.to_string(), expected["message"]);
    verify(s, "transpose", jnp::transpose(&x, None).unwrap());
    verify(s, "squeeze", jnp::squeeze(&operand(s, "narrow"), None).unwrap());
    verify(
        s,
        "expand",
        jnp::expand_dims(&operand(s, "vector"), s["expand"].as_i64().unwrap() as isize).unwrap(),
    );
    verify(
        s,
        "broadcast",
        jnp::broadcast_to(&operand(s, "scalar"), array_of(&x).shape()).unwrap(),
    );
    let axis = s["axis"].as_i64().unwrap() as isize;
    verify(
        s,
        "concatenate",
        jnp::concatenate(&[x.clone(), x], axis).unwrap(),
    );
    verify(
        s,
        "stack",
        jnp::stack(&[operand(s, "left"), operand(s, "right")], axis).unwrap(),
    );
}

#[test]
fn astype_and_shape_errors_match_source_diagnostics() {
    let x = arr(&[2], vec![1.5, -2.5]);
    let as_f64 = jnp::astype(&x, DType::Float64).unwrap();
    assert_eq!(array_of(&as_f64).dtype(), DType::Float64);

    let err = jnp::broadcast_to(&arr(&[3], vec![1.0, 2.0, 3.0]), &[2, 2]).unwrap_err();
    assert_eq!(err.source_class(), Some(SourceErrorClass::ValueError));

    let err = jnp::transpose(&x, Some(&[0, 1])).unwrap_err();
    assert_eq!(err.source_class(), Some(SourceErrorClass::ValueError));

    let err = jnp::concatenate(&[], 0).unwrap_err();
    assert_eq!(err.source_class(), Some(SourceErrorClass::ValueError));
}

#[test]
fn reductions_match_host_kernel_values() {
    let s = &jax_goldens::load_fixture()["numeric"]["reductions"];
    let x = operand(s, "x");
    let axis = |k: &str| s[k].as_i64().unwrap() as isize;
    verify(s, "total", jnp::sum(&x, None, false).unwrap());
    verify(
        s,
        "columns",
        jnp::sum(&x, Some(&[axis("columns")]), false).unwrap(),
    );
    verify(
        s,
        "rows",
        jnp::sum(&x, Some(&[axis("rows")]), true).unwrap(),
    );
    verify(s, "prod", jnp::prod(&x, None, false).unwrap());
    let mean = jnp::mean(&x, None, false).unwrap();
    let mask = jnp::greater(&x, &mean).unwrap();
    verify(s, "mean", mean);
    verify(s, "max", jnp::max(&x, None, false).unwrap());
    verify(s, "min", jnp::min(&x, None, false).unwrap());
    verify(s, "any", jnp::any(&mask, None, false).unwrap());
    verify(s, "all", jnp::all(&mask, None, false).unwrap());
}

#[test]
fn creation_helpers_fill_expected_buffers() {
    run_group("creation");
}

#[test]
fn array_creation_arange_rejects_non_finite_contract_inputs() {
    run_group("invalid_ranges");
}

#[test]
fn select_clip_and_isfinite_follow_lax_rules() {
    run_group("selection");
}

#[test]
fn dot_and_matmul_contract_one_and_two_dimension_operands() {
    run_group("products");
}

#[test]
fn pad_and_eye_follow_constant_mode_rules() {
    run_group("padding");
}

#[test]
fn take_ravel_and_axis_moves_preserve_values() {
    run_group("moves");
}

#[test]
fn repeat_and_tile_interleave_values_like_numpy() {
    run_group("replication");
}

#[test]
fn argmax_and_argmin_reduce_with_numpy_tie_and_nan_rules() {
    run_group("extrema");
}

#[test]
fn cumulative_sums_and_products_scan_each_axis() {
    run_group("scans");
}

#[test]
fn atleast_and_stack_helpers_promote_shapes() {
    run_group("ranks");
}

#[test]
fn numpy_namespace_reexports_the_array_api() {
    // `jax.numpy` mirrors `jax/numpy/__init__.py` re-exports.
    let x = arr(&[2], vec![1.0, 2.0]);
    let y = arr(&[2], vec![3.0, 4.0]);
    close(&f32_data(&jax::numpy::add(&x, &y).unwrap()), &[4.0, 6.0]);
    assert_eq!(
        array_of(&jax::numpy::reshape(&x, &[1, 2]).unwrap()).shape(),
        &[1, 2]
    );
    close(
        &f32_data(&jax::numpy::lax_numpy::sum(&y, None, false).unwrap()),
        &[7.0],
    );
}

#[test]
fn linspace_and_logspace_follow_endpoint_rules() {
    run_group("spaces");
    run_group("double_linear");
    run_group("double_log");
}

#[test]
fn diagonal_and_triangle_helpers_match_numpy() {
    run_group("triangles");
}

#[test]
fn isnan_and_isinf_use_host_predicates() {
    run_group("predicates");
}

#[test]
fn clip_supports_single_sided_bounds() {
    run_group("single_bounds");
}

#[test]
fn creation_like_and_geomspace_helpers() {
    run_group("templates");
    run_group("math");
}

#[test]
fn batch_ufuncs_lax_helpers_and_nan_reductions() {
    run_group("helpers");
}

#[test]
fn batch_setops_stats_signal_and_grid() {
    use jax::_src::numpy::{lax_numpy, reductions, setops};

    // setops
    let s1 = arr(&[4], vec![1.0, 2.0, 3.0, 2.0]);
    let s2 = arr(&[3], vec![2.0, 3.0, 4.0]);
    close(&f32_data(&setops::union1d(&s1, &s2).unwrap()), &[1.0, 2.0, 3.0, 4.0]);
    close(&f32_data(&setops::intersect1d(&s1, &s2).unwrap()), &[2.0, 3.0]);
    close(&f32_data(&setops::setdiff1d(&s1, &s2).unwrap()), &[1.0]);
    close(&f32_data(&setops::setxor1d(&s1, &s2).unwrap()), &[1.0, 4.0]);
    let mem = setops::isin(&s1, &s2, false).unwrap();
    assert_eq!(bool_data(&mem), vec![false, true, true, true]);

    // stats reductions
    let st = arr(&[5], vec![1.0, 2.0, 3.0, 4.0, 5.0]);
    close(&f32_data(&reductions::median(&st).unwrap()), &[3.0]);
    close(&f32_data(&reductions::quantile(&st, 0.25, false).unwrap()), &[2.0]);
    close(&f32_data(&reductions::percentile(&st, 75.0, false).unwrap()), &[4.0]);
    let st_nan = arr(&[4], vec![1.0, f32::NAN, 3.0, 5.0]);
    close(&f32_data(&reductions::nanmedian(&st_nan).unwrap()), &[3.0]);

    // signal / linalg / grid / stats helpers
    close(
        &f32_data(&lax_numpy::convolve(&arr(&[3], vec![1.0, 2.0, 3.0]), &arr(&[2], vec![0.0, 1.0]), "full").unwrap()),
        &[0.0, 1.0, 2.0, 3.0],
    );
    close(
        &f32_data(&lax_numpy::correlate(&arr(&[3], vec![1.0, 2.0, 3.0]), &arr(&[3], vec![0.0, 1.0, 0.5]), "valid").unwrap()),
        &[3.5],
    );
    close(
        &f32_data(&lax_numpy::cross(&arr(&[3], vec![1.0, 0.0, 0.0]), &arr(&[3], vec![0.0, 1.0, 0.0])).unwrap()),
        &[0.0, 0.0, 1.0],
    );
    assert_eq!(
        i32_data(&lax_numpy::bincount(&put(&[4], vec![0_i32, 1, 1, 3]), None, 0).unwrap()),
        vec![1, 2, 0, 1]
    );
    let (hist, edges) = lax_numpy::histogram(&arr(&[4], vec![0.0, 0.5, 1.5, 2.0]), 2, Some((0.0, 2.0))).unwrap();
    close(&f32_data(&hist), &[2.0, 2.0]);
    close(&f32_data(&edges), &[0.0, 1.0, 2.0]);
    let rmi = lax_numpy::ravel_multi_index(
        &[arr(&[2], vec![0.0, 1.0]), arr(&[2], vec![2.0, 0.0])],
        &[2, 3],
    )
    .unwrap();
    assert_eq!(i32_data(&rmi), vec![2, 3]);
    let ui = lax_numpy::unravel_index(&rmi, &[2, 3]).unwrap();
    assert_eq!(i32_data(&ui[0]), vec![0, 1]);
    assert_eq!(i32_data(&ui[1]), vec![2, 0]);
    let mg = lax_numpy::meshgrid(
        &[arr(&[2], vec![1.0, 2.0]), arr(&[3], vec![10.0, 20.0, 30.0])],
        "xy",
    )
    .unwrap();
    assert_eq!(array_of(&mg[0]).shape(), &[3, 2]);
    assert_eq!(array_of(&mg[1]).shape(), &[3, 2]);
    assert_eq!(lax_numpy::nanargmax(&arr(&[4], vec![f32::NAN, 1.0, 5.0, 2.0])).unwrap(), 2);
    assert_eq!(lax_numpy::nanargmin(&arr(&[4], vec![f32::NAN, 1.0, 5.0, 2.0])).unwrap(), 1);
    close(&f32_data(&lax_numpy::gradient(&arr(&[3], vec![1.0, 3.0, 7.0]), 1.0).unwrap()), &[2.0, 3.0, 4.0]);
    let cm = arr(&[2, 3], vec![1.0, 2.0, 3.0, 2.0, 4.0, 6.0]);
    let cv = lax_numpy::cov(&cm, 1.0).unwrap();
    close(&f32_data(&cv), &[1.0, 2.0, 2.0, 4.0]);
    let cc = lax_numpy::corrcoef(&cm).unwrap();
    close(&f32_data(&cc), &[1.0, 1.0, 1.0, 1.0]);
}

#[test]
fn batch_linalg_and_tensor_contractions() {
    run_group("linalg");
}

#[test]
fn batch_indices_and_filters() {
    run_group("filters");
}

#[test]
fn bitwise_and_shift_ufuncs() {
    run_group("bitwise");
}

#[test]
fn batch_shape_bits_and_partition() {
    run_group("shape_bits");
}

#[test]
fn batch_indexing_and_polynomial_roots() {
    use jax::_src::numpy::{indexing, polynomial};

    let a = arr(&[4], vec![1.0, 2.0, 3.0, 4.0]);
    // Upstream `jnp.put` only accepts mode=None (""), "clip", or "wrap";
    // "raise" -> NotImplementedError, anything else (including "drop") -> ValueError.
    assert!(matches!(
        indexing::put(&a, &[0, 3], &arr(&[2], vec![9.0, 8.0]), "raise"),
        Err(jax::_src::core::CoreIrError::Source(err))
            if err.class == jax::_src::core::SourceErrorClass::NotImplementedError
    ));
    assert!(matches!(
        indexing::put(&a, &[0], &arr(&[1], vec![9.0]), "bogus"),
        Err(jax::_src::core::CoreIrError::Source(err))
            if err.class == jax::_src::core::SourceErrorClass::ValueError
    ));
    assert!(matches!(
        indexing::put(&a, &[0], &arr(&[1], vec![9.0]), "drop"),
        Err(jax::_src::core::CoreIrError::Source(err))
            if err.class == jax::_src::core::SourceErrorClass::ValueError
    ));
    close(
        &f32_data(&indexing::put(&a, &[0, 3, 99], &arr(&[3], vec![9.0, 8.0, 7.0]), "").unwrap()),
        &[9.0, 2.0, 3.0, 8.0],
    );

    // Mixed complex / real true_divide splits real and imag (no NaN from complex division by inf).
    let c_inf = put(&[], vec![num_complex::Complex32::new(1.0, f32::INFINITY)]);
    let r_two = put(&[], vec![2.0_f32]);
    let c_div = jnp::true_divide(&c_inf, &r_two).unwrap();
    assert_eq!(
        to_vec::<num_complex::Complex32>(&c_div),
        vec![num_complex::Complex32::new(0.5, f32::INFINITY)]
    );

    // remainder / mod_ / divmod / true_divide / linspace int32 / quantile complex regressions
    let i_neg7 = put(&[], vec![-7_i32]);
    let i_3 = put(&[], vec![3_i32]);
    let i_2 = put(&[], vec![2_i32]);
    assert_eq!(i32_data(&jnp::remainder(&i_neg7, &i_3).unwrap()), vec![2]);
    assert_eq!(i32_data(&jnp::mod_(&i_neg7, &i_3).unwrap()), vec![2]);
    let (q_dm, r_dm) = jnp::divmod(&i_neg7, &i_3).unwrap();
    assert_eq!(i32_data(&q_dm), vec![-3]);
    assert_eq!(i32_data(&r_dm), vec![2]);
    close(&f32_data(&jnp::true_divide(&i_3, &i_2).unwrap()), &[1.5]);
    assert_eq!(
        i32_data(&jnp::linspace(-1.0, 0.0, 3, true, DType::Int32).unwrap()),
        vec![-1, -1, 0]
    );
    let c_arr = put(
        &[2],
        vec![
            num_complex::Complex32::new(1.0, 2.0),
            num_complex::Complex32::new(3.0, 4.0),
        ],
    );
    let q_err = jax::_src::numpy::reductions::quantile(&c_arr, 0.5, false).unwrap_err();
    assert!(q_err.to_string().contains("quantile does not support complex input"));
    close(
        &f32_data(&indexing::place(&a, &arr(&[4], vec![0.0, 1.0, 0.0, 1.0]), &arr(&[2], vec![7.0, 6.0])).unwrap()),
        &[1.0, 7.0, 3.0, 6.0],
    );
    let m = arr(&[2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    let idx = put(&[2, 1], vec![1_i32, 0]);
    let vals = arr(&[2, 1], vec![9.0, 8.0]);
    close(
        &f32_data(&indexing::put_along_axis(&m, &idx, &vals, 1).unwrap()),
        &[1.0, 9.0, 8.0, 4.0],
    );

    // (x - 1)(x - 2)(x - 3) = x^3 - 6x^2 + 11x - 6
    let r = polynomial::roots(&[1.0, -6.0, 11.0, -6.0], true);
    assert_eq!(r.len(), 3);
    assert!((r[0].0 - 1.0).abs() < 1e-6 && r[0].1.abs() < 1e-6);
    assert!((r[1].0 - 2.0).abs() < 1e-6 && r[1].1.abs() < 1e-6);
    assert!((r[2].0 - 3.0).abs() < 1e-6 && r[2].1.abs() < 1e-6);
}

#[test]
fn batch_float_decomp_and_ix() {
    run_group("decomposition");
}
