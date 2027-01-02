//! Port checks for `jax/_src/lax/windowed_reductions.py`.

#[path = "common/numeric.rs"]
mod numeric;

use std::sync::{Arc, RwLock};

use jax::_src::api::{JaxCallable, jit, make_jaxpr};
use jax::_src::core::{
    AbstractValueRef, CoreIrError, CoreIrValue, Jaxpr, JaxprParams, ShapedArray,
};
use jax::_src::dtypes::DType;
use jax::_src::lax::convolution::PaddingSpec;
use jax::_src::lax::lax::PaddingType;
use jax::_src::lax::windowed_reductions as wr;
use jax::_src::tree_util::RustTreeTuple;
use num_bigint::BigInt;
use numeric::{case, check_error, check_result, dims, names, operand, run_group, run_result};
use serde_json::{Value, from_value};

fn pads(s: &Value) -> Vec<(isize, isize)> {
    from_value(s["padding"].clone()).unwrap()
}

fn opt_dims(s: &Value, key: &str) -> Option<Vec<usize>> {
    from_value(s[key].clone()).unwrap()
}

fn reduce_computation(s: &Value) -> wr::ReduceComputation {
    match s["computation"].as_str().unwrap() {
        "add" => wr::ReduceComputation::Add,
        "max" => wr::ReduceComputation::Max,
        "min" => wr::ReduceComputation::Min,
        other => panic!("unexpected computation {other}"),
    }
}

fn input_aval(s: &Value, key: &str) -> ShapedArray {
    let input = &s["inputs"][key];
    let shape = dims(input, "shape").into_iter().map(BigInt::from).collect();
    let dtype = match input["dtype"].as_str().unwrap() {
        "float32" => DType::Float32,
        "float64" => DType::Float64,
        "int32" => DType::Int32,
        "bool" => DType::Bool,
        other => panic!("unexpected dtype {other}"),
    };
    ShapedArray::new(shape, dtype, false)
}

fn prim_names(jaxpr: &Jaxpr) -> Vec<String> {
    jaxpr
        .eqns()
        .read()
        .unwrap()
        .iter()
        .map(|eqn| eqn.primitive().name().unwrap())
        .collect()
}

fn run_dispatch(x: &CoreIrValue, s: &Value) -> Result<CoreIrValue, CoreIrError> {
    let strides = opt_dims(s, "window_strides");
    let kind = PaddingType::parse(s["padding"].as_str().unwrap()).unwrap();
    let mut out = wr::reduce_window(
        std::slice::from_ref(x),
        &[operand(s, "init")],
        &reduce_computation(s),
        &dims(s, "window_dimensions"),
        strides.as_deref(),
        &PaddingSpec::Type(kind),
        None,
        None,
    )?;
    assert_eq!(out.len(), 1);
    Ok(out.pop().unwrap())
}

#[test]
fn reduce_window_sum_and_choosers_fold_each_window() {
    run_group("lax_window_op_", |x, s| {
        let base_dilation = opt_dims(s, "base_dilation");
        let window_dilation = opt_dims(s, "window_dilation");
        let op = match s["op"].as_str().unwrap() {
            "sum" => wr::reduce_window_sum,
            "max" => wr::reduce_window_max,
            "min" => wr::reduce_window_min,
            other => panic!("unexpected op {other}"),
        };
        op(
            x,
            &dims(s, "window_dimensions"),
            &dims(s, "window_strides"),
            &pads(s),
            base_dilation.as_deref(),
            window_dilation.as_deref(),
        )
    });
}

#[test]
fn reduce_window_dispatches_monoid_fast_paths() {
    run_group("lax_window_dispatch_", run_dispatch);

    let empty = case("lax_window_empty");
    let kind = PaddingType::parse(empty["padding"].as_str().unwrap()).unwrap();
    let error = wr::reduce_window(
        &[],
        &[],
        &reduce_computation(empty),
        &dims(empty, "window_dimensions"),
        None,
        &PaddingSpec::Type(kind),
        None,
        None,
    )
    .unwrap_err();
    check_error(empty, error);
}

#[test]
fn reduce_window_nonidentity_init_matches_jax() {
    run_group("lax_window_nonidentity_", run_dispatch);
}

#[test]
fn reduce_window_preserves_dynamic_tracing_and_identity_path() {
    for name in names("lax_window_dispatch_") {
        let s = case(name);
        let init = operand(s, "init");
        let strides = opt_dims(s, "window_strides");
        let kind = PaddingType::parse(s["padding"].as_str().unwrap()).unwrap();
        let wdims = dims(s, "window_dimensions");
        let comp = reduce_computation(s);
        let jaxpr = make_jaxpr(
            |args| {
                wr::reduce_window(
                    std::slice::from_ref(&args[0]),
                    std::slice::from_ref(&init),
                    &comp,
                    &wdims,
                    strides.as_deref(),
                    &PaddingSpec::Type(kind),
                    None,
                    None,
                )
            },
            &[input_aval(s, "x")],
        )
        .unwrap();
        let expected: Vec<String> = from_value(s["primitives"].clone()).unwrap();
        assert_eq!(prim_names(&jaxpr), expected, "{name}");
    }

    for name in names("lax_window_nonidentity_") {
        let s = case(name);
        if s.get("error").is_some() {
            continue;
        }
        let strides = opt_dims(s, "window_strides");
        let kind = PaddingType::parse(s["padding"].as_str().unwrap()).unwrap();
        let wdims = dims(s, "window_dimensions");
        let comp = reduce_computation(s);
        let run_traced = |args: &[CoreIrValue]| {
            wr::reduce_window(
                std::slice::from_ref(&args[0]),
                std::slice::from_ref(&args[1]),
                &comp,
                &wdims,
                strides.as_deref(),
                &PaddingSpec::Type(kind),
                None,
                None,
            )
        };
        let jaxpr = make_jaxpr(&run_traced, &[input_aval(s, "x"), input_aval(s, "init")]).unwrap();
        let expected: Vec<String> = from_value(s["primitives"].clone()).unwrap();
        assert_eq!(prim_names(&jaxpr), expected, "{name}");

        let mut out = jit(run_traced)
            .call_values(&[operand(s, "x"), operand(s, "init")])
            .unwrap();
        assert_eq!(out.len(), 1);
        check_result(name, out.pop().unwrap());
    }
}

#[test]
fn reduce_window_shape_tuple_and_common_rule_check_geometry() {
    for name in names("lax_window_shape_") {
        let s = case(name);
        let base_dilation = opt_dims(s, "base_dilation");
        let window_dilation = opt_dims(s, "window_dilation");
        let actual = wr::reduce_window_shape_tuple(
            &dims(s, "operand_shape"),
            &dims(s, "window_dimensions"),
            &dims(s, "window_strides"),
            &pads(s),
            base_dilation.as_deref(),
            window_dilation.as_deref(),
        )
        .unwrap();
        assert_eq!(actual, dims(&s["output"], "values"), "{name}");
    }
    for name in names("lax_window_rule_") {
        let s = case(name);
        let error = wr::common_reduce_window_shape_rule(
            &dims(s, "operand_shape"),
            &dims(s, "window_dimensions"),
            &dims(s, "window_strides"),
            &pads(s),
            &dims(s, "base_dilation"),
            &dims(s, "window_dilation"),
        )
        .unwrap_err();
        check_error(s, error);
    }
}

#[test]
fn windowed_reduction_abstract_rules_check_dtypes() {
    let s = case("lax_window_abstract_bool");
    let aval = AbstractValueRef::new(ShapedArray::new(
        dims(&s["inputs"]["x"], "shape")
            .into_iter()
            .map(BigInt::from)
            .collect(),
        DType::Bool,
        false,
    ));
    let int_tuple = |values: &[usize]| -> CoreIrValue {
        Arc::new(RustTreeTuple(
            values
                .iter()
                .map(|&v| Arc::new(BigInt::from(v)) as CoreIrValue)
                .collect(),
        ))
    };
    let params: JaxprParams = Arc::new(RwLock::new(
        [
            (
                "window_dimensions".to_owned(),
                int_tuple(&dims(s, "window_dimensions")),
            ),
            (
                "window_strides".to_owned(),
                int_tuple(&dims(s, "window_strides")),
            ),
        ]
        .into_iter()
        .collect(),
    ));
    let error = wr::reduce_window_sum_p()
        .as_primitive()
        .expect("concrete primitive")
        .abstract_eval(&[Arc::new(aval) as CoreIrValue], &params)
        .unwrap_err();
    check_error(s, error);

    run_result("lax_window_abstract_bool", |x, s| {
        wr::reduce_window_sum(
            x,
            &dims(s, "window_dimensions"),
            &dims(s, "window_strides"),
            &pads(s),
            None,
            None,
        )
    });
}
