#[path = "absmax.rs"]
mod absmax;
use jax::{_src::core::CoreIrValue, Array};
use ndarray::{ArrayD, IxDyn};
use num_complex::Complex32;
use serde_json::Value;

fn float(x: &Value) -> f32 {
    match x {
        Value::Null => f32::NAN,
        Value::String(s) if s == "inf" => f32::INFINITY,
        Value::String(s) if s == "-inf" => f32::NEG_INFINITY,
        other => other.as_f64().unwrap() as f32,
    }
}

fn complex(x: &Value) -> Complex32 {
    let [re, im] = x.as_array().unwrap().as_slice() else {
        panic!("invalid complex pair")
    };
    Complex32::new(float(re), float(im))
}

pub fn decode(v: &Value) -> CoreIrValue {
    let shape: Vec<usize> = serde_json::from_value(v["shape"].clone()).unwrap();
    let data = v["data"].as_array().unwrap();
    macro_rules! put {
        ($values:expr) => {
            jax::numpy::lax_numpy::asarray(ArrayD::from_shape_vec(IxDyn(&shape), $values).unwrap())
                .unwrap()
        };
    }
    match v["dtype"].as_str().unwrap() {
        "f32" => put!(data.iter().map(float).collect()),
        "f64" => put!(serde_json::from_value::<Vec<f64>>(v["data"].clone()).unwrap()),
        "u32" => put!(serde_json::from_value::<Vec<u32>>(v["data"].clone()).unwrap()),
        "c64" => put!(data.iter().map(complex).collect()),
        "i32" => put!(serde_json::from_value::<Vec<i32>>(v["data"].clone()).unwrap()),
        "bool" => put!(serde_json::from_value::<Vec<bool>>(v["data"].clone()).unwrap()),
        other => panic!("unexpected dtype: {other}"),
    }
}

pub fn check_host_eq(actual: &Array, expected: &Value, tol: f32) -> Result<(), String> {
    let data = expected["data"].as_array().unwrap();
    if serde_json::json!(actual.shape()) != expected["shape"] {
        return Err(format!(
            "shape {:?} != {}",
            actual.shape(),
            expected["shape"]
        ));
    }
    macro_rules! read {
        ($t:ty) => {{
            let host = actual.to_host::<$t>().map_err(|e| e.to_string())?;
            if host.len() != data.len() {
                return Err("fixture length mismatch".into());
            }
            host
        }};
    }
    let same = |a: f32, b: f32| a == b || (a.is_nan() && b.is_nan());
    let compare = |i: usize, a: Complex32, b: Complex32| {
        if same(a.re, b.re) && same(a.im, b.im) {
            Ok((f64::default(), f64::INFINITY))
        } else if a.is_finite() && b.is_finite() {
            Ok(((a - b).norm().into(), (tol + tol * b.norm()).into()))
        } else {
            Err(format!("[{i}] {a} != {b}"))
        }
    };
    macro_rules! exact {
        ($t:ty) => {
            read!($t)
                .iter()
                .zip(data)
                .enumerate()
                .try_for_each(|(i, (a, b))| {
                    if serde_json::json!(a) == *b {
                        Ok(())
                    } else {
                        Err(format!("[{i}] {a} != {b}"))
                    }
                })
        };
    }
    match expected["dtype"].as_str().unwrap() {
        "bool" => exact!(bool),
        "i32" => exact!(i32),
        "u32" => exact!(u32),
        "f32" => absmax::check(
            read!(f32).iter().zip(data).map(|(&a, b)| (a.into(), float(b).into())),
            Some(tol.into()), Some(tol.into()),
        ),
        "c64" => absmax::check_errors(read!(Complex32).iter().zip(data).enumerate()
            .map(|(i, (&a, b))| compare(i, a, complex(b)))),
        other => Err(format!("unexpected dtype {other}")),
    }
}
