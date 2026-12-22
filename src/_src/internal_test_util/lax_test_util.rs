//! Contract metadata and batching helpers from `lax_test_util.py`.

#[derive(Clone, Debug, PartialEq)]
pub enum ScalarValue {
    Int(i64),
    Float(f64),
    Bool(bool),
}

#[derive(Clone, Debug, PartialEq)]
pub struct OpRecord {
    pub op: &'static str,
    pub nargs: usize,
    pub dtypes: Vec<&'static str>,
    pub rng_factory: &'static str,
    pub tol: Option<f64>,
}

pub fn op_record(
    op: &'static str,
    nargs: usize,
    dtypes: impl Into<Vec<&'static str>>,
    rng_factory: &'static str,
    tol: Option<f64>,
) -> OpRecord {
    OpRecord {
        op,
        nargs,
        dtypes: dtypes.into(),
        rng_factory,
        tol,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ReducerOpRecord {
    pub op: &'static str,
    pub reference_op: &'static str,
    pub init_val: ScalarValue,
    pub dtypes: Vec<&'static str>,
    pub primitive: &'static str,
}

#[derive(Clone, Debug, PartialEq)]
pub struct NamedReducerOpRecord {
    pub op: &'static str,
    pub reference_op: &'static str,
    pub dtypes: Vec<&'static str>,
}

pub const FLOAT_DTYPES: &[&str] = &["float16", "float32", "float64", "bfloat16"];
pub const COMPLEX_ELEM_DTYPES: &[&str] = FLOAT_DTYPES;
pub const COMPLEX_DTYPES: &[&str] = &["complex64", "complex128"];
pub const INEXACT_DTYPES: &[&str] = &[
    "float16",
    "float32",
    "float64",
    "bfloat16",
    "complex64",
    "complex128",
];
pub const INT_DTYPES: &[&str] = &["int8", "int16", "int32", "int64"];
pub const UINT_DTYPES: &[&str] = &["uint8", "uint16", "uint32", "uint64"];
pub const BOOL_DTYPES: &[&str] = &["bool"];
pub const DEFAULT_DTYPES: &[&str] = &[
    "float16",
    "float32",
    "float64",
    "bfloat16",
    "int8",
    "int16",
    "int32",
    "int64",
];
pub const NUMBER_DTYPES: &[&str] = &[
    "float16",
    "float32",
    "float64",
    "bfloat16",
    "complex64",
    "complex128",
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
];
pub const ALL_DTYPES: &[&str] = &[
    "float16",
    "float32",
    "float64",
    "bfloat16",
    "complex64",
    "complex128",
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "bool",
];

#[allow(non_upper_case_globals)]
pub const float_dtypes: &[&str] = FLOAT_DTYPES;
#[allow(non_upper_case_globals)]
pub const complex_elem_dtypes: &[&str] = COMPLEX_ELEM_DTYPES;
#[allow(non_upper_case_globals)]
pub const complex_dtypes: &[&str] = COMPLEX_DTYPES;
#[allow(non_upper_case_globals)]
pub const inexact_dtypes: &[&str] = INEXACT_DTYPES;
#[allow(non_upper_case_globals)]
pub const int_dtypes: &[&str] = INT_DTYPES;
#[allow(non_upper_case_globals)]
pub const uint_dtypes: &[&str] = UINT_DTYPES;
#[allow(non_upper_case_globals)]
pub const bool_dtypes: &[&str] = BOOL_DTYPES;
#[allow(non_upper_case_globals)]
pub const default_dtypes: &[&str] = DEFAULT_DTYPES;
#[allow(non_upper_case_globals)]
pub const number_dtypes: &[&str] = NUMBER_DTYPES;
#[allow(non_upper_case_globals)]
pub const all_dtypes: &[&str] = ALL_DTYPES;

pub const PYTHON_SCALAR_TYPES: &[&str] = &["bool", "int", "float", "complex"];
pub const COMPATIBLE_SHAPES: &[&[&[usize]]] = &[
    &[&[3]],
    &[&[3, 4], &[3, 1], &[1, 4]],
    &[&[2, 3, 4], &[2, 1, 4]],
];

#[allow(non_upper_case_globals)]
pub const python_scalar_types: &[&str] = PYTHON_SCALAR_TYPES;
#[allow(non_upper_case_globals)]
pub const compatible_shapes: &[&[&[usize]]] = COMPATIBLE_SHAPES;

pub fn lax_reduce_ops() -> Vec<ReducerOpRecord> {
    vec![
        ReducerOpRecord { op: "add", reference_op: "add", init_val: ScalarValue::Int(0), dtypes: DEFAULT_DTYPES.to_vec(), primitive: "reduce_sum_p" },
        ReducerOpRecord { op: "mul", reference_op: "multiply", init_val: ScalarValue::Int(1), dtypes: DEFAULT_DTYPES.to_vec(), primitive: "reduce_prod_p" },
        ReducerOpRecord { op: "max", reference_op: "maximum", init_val: ScalarValue::Int(0), dtypes: [UINT_DTYPES, BOOL_DTYPES].concat(), primitive: "reduce_max_p" },
        ReducerOpRecord { op: "max", reference_op: "maximum", init_val: ScalarValue::Float(f64::NEG_INFINITY), dtypes: FLOAT_DTYPES.to_vec(), primitive: "reduce_max_p" },
        ReducerOpRecord { op: "max", reference_op: "maximum", init_val: ScalarValue::Int(i32::MIN as i64), dtypes: vec!["int32"], primitive: "reduce_max_p" },
        ReducerOpRecord { op: "max", reference_op: "maximum", init_val: ScalarValue::Int(i64::MIN), dtypes: vec!["int64"], primitive: "reduce_max_p" },
        ReducerOpRecord { op: "min", reference_op: "minimum", init_val: ScalarValue::Float(f64::INFINITY), dtypes: FLOAT_DTYPES.to_vec(), primitive: "reduce_min_p" },
        ReducerOpRecord { op: "min", reference_op: "minimum", init_val: ScalarValue::Int(i32::MAX as i64), dtypes: vec!["int32"], primitive: "reduce_min_p" },
        ReducerOpRecord { op: "min", reference_op: "minimum", init_val: ScalarValue::Int(i64::MAX), dtypes: vec!["int64"], primitive: "reduce_min_p" },
        ReducerOpRecord { op: "min", reference_op: "minimum", init_val: ScalarValue::Int(u32::MAX as i64), dtypes: vec!["uint32"], primitive: "reduce_min_p" },
        ReducerOpRecord { op: "min", reference_op: "minimum", init_val: ScalarValue::Int(u64::MAX as i64), dtypes: vec!["uint64"], primitive: "reduce_min_p" },
        ReducerOpRecord { op: "bitwise_and", reference_op: "bitwise_and", init_val: ScalarValue::Int(-1), dtypes: [INT_DTYPES, UINT_DTYPES, BOOL_DTYPES].concat(), primitive: "reduce_and_p" },
        ReducerOpRecord { op: "bitwise_or", reference_op: "bitwise_or", init_val: ScalarValue::Int(0), dtypes: [INT_DTYPES, UINT_DTYPES, BOOL_DTYPES].concat(), primitive: "reduce_or_p" },
        ReducerOpRecord { op: "bitwise_xor", reference_op: "bitwise_xor", init_val: ScalarValue::Int(0), dtypes: [INT_DTYPES, UINT_DTYPES, BOOL_DTYPES].concat(), primitive: "reduce_xor_p" },
    ]
}

pub fn lax_named_reduce_ops() -> Vec<NamedReducerOpRecord> {
    vec![
        NamedReducerOpRecord { op: "reduce_sum", reference_op: "sum", dtypes: NUMBER_DTYPES.to_vec() },
        NamedReducerOpRecord { op: "reduce_prod", reference_op: "prod", dtypes: NUMBER_DTYPES.to_vec() },
        NamedReducerOpRecord { op: "reduce_max", reference_op: "max", dtypes: ALL_DTYPES.to_vec() },
        NamedReducerOpRecord { op: "reduce_min", reference_op: "min", dtypes: ALL_DTYPES.to_vec() },
        NamedReducerOpRecord { op: "reduce_and", reference_op: "bitwise_and.reduce", dtypes: [BOOL_DTYPES, INT_DTYPES, UINT_DTYPES].concat() },
        NamedReducerOpRecord { op: "reduce_or", reference_op: "bitwise_or.reduce", dtypes: [BOOL_DTYPES, INT_DTYPES, UINT_DTYPES].concat() },
        NamedReducerOpRecord { op: "reduce_xor", reference_op: "bitwise_xor.reduce", dtypes: [BOOL_DTYPES, INT_DTYPES, UINT_DTYPES].concat() },
    ]
}

pub fn lax_out_dtype_ops() -> Vec<OpRecord> {
    vec![op_record("mul", 2, [DEFAULT_DTYPES, COMPLEX_DTYPES].concat(), "rand_small", None)]
}

const LAX_OP_SPECS: &[(&str, usize, &str)] = &[
    ("neg", 1, "rand_small"), ("sign", 1, "rand_small"), ("floor", 1, "rand_small"),
    ("ceil", 1, "rand_small"), ("round", 1, "rand_default"), ("nextafter", 2, "rand_default"),
    ("is_finite", 1, "rand_small"), ("exp", 1, "rand_small"), ("exp2", 1, "rand_small"),
    ("exp2m1", 1, "rand_small"), ("expm1", 1, "rand_small"), ("log", 1, "rand_positive"),
    ("log2", 1, "rand_positive"), ("log2p1", 1, "rand_positive"), ("log1p", 1, "rand_positive"),
    ("tanh", 1, "rand_small"), ("logistic", 1, "rand_default"), ("sin", 1, "rand_default"),
    ("sinpi", 1, "rand_default"), ("cos", 1, "rand_default"), ("cospi", 1, "rand_default"),
    ("atan2", 2, "rand_default"), ("atan2pi", 2, "rand_default"), ("sqrt", 1, "rand_positive"),
    ("sqrt", 1, "rand_default"), ("rsqrt", 1, "rand_positive"), ("rsqrt", 1, "rand_default"),
    ("cbrt", 1, "rand_default"), ("square", 1, "rand_default"), ("reciprocal", 1, "rand_positive"),
    ("tan", 1, "rand_default"), ("tanpi", 1, "rand_default"), ("asin", 1, "rand_small"),
    ("acos", 1, "rand_small"), ("acospi", 1, "rand_small"), ("atan", 1, "rand_small"),
    ("atanpi", 1, "rand_small"), ("asinpi", 1, "rand_small"), ("asinh", 1, "rand_default"),
    ("acosh", 1, "rand_positive"), ("atanh", 1, "rand_small"), ("sinh", 1, "rand_default"),
    ("cosh", 1, "rand_default"), ("lgamma", 1, "rand_positive"), ("digamma", 1, "rand_positive"),
    ("betainc", 3, "rand_uniform"), ("igamma", 2, "rand_positive"), ("igammac", 2, "rand_positive"),
    ("erf", 1, "rand_small"), ("erfc", 1, "rand_small"), ("erf_inv", 1, "rand_small"),
    ("bessel_i0e", 1, "rand_default"), ("bessel_i1e", 1, "rand_default"), ("real", 1, "rand_default"),
    ("imag", 1, "rand_default"), ("complex", 2, "rand_default"), ("conj", 1, "rand_default"),
    ("abs", 1, "rand_default"), ("pow", 2, "rand_positive"), ("bitwise_and", 2, "rand_small"),
    ("bitwise_not", 1, "rand_small"), ("bitwise_or", 2, "rand_small"), ("bitwise_xor", 2, "rand_small"),
    ("population_count", 1, "rand_int"), ("clz", 1, "rand_int"), ("add", 2, "rand_small"),
    ("sub", 2, "rand_small"), ("mul", 2, "rand_small"), ("mulhi", 2, "rand_fullrange"),
    ("fma", 3, "rand_default"), ("fmuladd", 3, "rand_default"), ("div", 2, "rand_nonzero"),
    ("rem", 2, "rand_nonzero"), ("max", 2, "rand_small"), ("min", 2, "rand_small"),
    ("eq", 2, "rand_some_equal"), ("ne", 2, "rand_small"), ("ge", 2, "rand_small"),
    ("gt", 2, "rand_small"), ("le", 2, "rand_small"), ("lt", 2, "rand_small"),
];

pub fn lax_ops() -> Vec<OpRecord> {
    LAX_OP_SPECS
        .iter()
        .map(|(op, nargs, rng)| op_record(op, *nargs, ALL_DTYPES.to_vec(), rng, None))
        .collect()
}

pub fn backend_supports_fma(dtype: &str) -> bool {
    matches!(dtype, "float32" | "float64")
}

pub fn all_bdims(shapes: &[&[usize]]) -> Vec<Vec<Option<usize>>> {
    let mut result = vec![Vec::new()];
    for shape in shapes {
        let choices = std::iter::once(None).chain((0..=shape.len()).map(Some));
        result = result
            .into_iter()
            .flat_map(|prefix| {
                choices.clone().map(move |choice| {
                    let mut next = prefix.clone();
                    next.push(choice);
                    next
                })
            })
            .collect();
    }
    result
        .into_iter()
        .filter(|dims| dims.iter().any(Option::is_some))
        .collect()
}

pub fn add_bdim(bdim_size: usize, bdim: Option<usize>, shape: &[usize]) -> Vec<usize> {
    let mut shape = shape.to_vec();
    if let Some(bdim) = bdim {
        shape.insert(bdim, bdim_size);
    }
    shape
}

pub fn slice_at<T: Clone>(values: &[T], bdim: Option<usize>, index: usize) -> Vec<T> {
    match bdim {
        None => values.to_vec(),
        Some(_) => values.get(index).cloned().into_iter().collect(),
    }
}

pub fn args_slice_at<T: Clone>(args: &[Vec<T>], bdims: &[Option<usize>], index: usize) -> Vec<Vec<T>> {
    args.iter()
        .zip(bdims)
        .map(|(values, bdim)| slice_at(values, *bdim, index))
        .collect()
}
