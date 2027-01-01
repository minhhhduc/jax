//! Recorded from JAX f89b64d60e with jaxlib 0.12.1 on CPU, x64 disabled.
//! JAX 0.12.1 _src/nn/functions.py and _src/random/core.py.
use jax::_src::core::{CoreIrError, CoreIrValue, SourceErrorClass};
use jax::_src::dtypes::DType::*;
use jax::Array;
use jax::{nn, random};
fn array<T: jax::_src::array::PjrtElement>(shape: &[usize], data: Vec<T>) -> CoreIrValue {
    jax::_src::numpy::lax_numpy::asarray(
        ndarray::ArrayD::from_shape_vec(ndarray::IxDyn(shape), data).unwrap(),
    )
    .unwrap()
}
fn floats(v: &[f32]) -> CoreIrValue {
    array(&[v.len()], v.to_vec())
}
fn key() -> CoreIrValue {
    array::<u32>(&[2], vec![0, 0])
}

#[test]
fn glu_empty_last_axis() {
    let out = nn::glu(&array::<f32>(&[2, 0], vec![])).unwrap();
    assert_eq!(
        Array::from_core(out)
            .unwrap()
            .to_host::<f32>()
            .unwrap()
            .shape(),
        &[2, 0]
    );
}
#[test]
fn glu_odd_axis() {
    let e = nn::glu(&floats(&[0.])).unwrap_err();
    assert_eq!(
        (e.class, e.message.as_str()),
        (
            SourceErrorClass::AssertionError,
            "axis size must be divisible by 2"
        )
    );
}
#[test]
fn glu_scalar() {
    assert_eq!(
        nn::glu(&array::<f32>(&[], vec![1.])).unwrap_err().class,
        SourceErrorClass::IndexError
    );
}
#[test]
fn one_hot_empty_classes() {
    let x = array::<i32>(&[2, 1], vec![-1, 1]);
    assert_eq!(
        Array::from_core(nn::one_hot(&x, 0).unwrap())
            .unwrap()
            .to_host::<f32>()
            .unwrap()
            .shape(),
        &[2, 1, 0]
    );
}
#[test]
fn one_hot_outside_class_range() {
    let x = array::<i32>(&[4], vec![-1, 0, 1, 2]);
    assert_eq!(
        Array::from_core(nn::one_hot(&x, 2).unwrap())
            .unwrap()
            .to_host::<f32>()
            .unwrap()
            .as_slice()
            .unwrap(),
        vec![0., 0., 1., 0., 0., 1., 0., 0.]
    );
}

macro_rules! normalized {
    ($op:ident,$name:ident,$value:expr,$expected:expr) => {
        #[test]
        fn $name() {
            let x = floats(&[$value; 2]);
            let y = Array::from_core(nn::$op(&x).unwrap())
                .unwrap()
                .to_host::<f32>()
                .unwrap();
            let v = &y;
            let want: f32 = $expected;
            assert!(
                v.len() == 2
                    && v.iter().all(|a| if want.is_nan() {
                        a.is_nan()
                    } else {
                        (*a - want).abs() < 1e-6
                    }),
                "{v:?}"
            );
        }
    };
}
normalized!(
    log_softmax,
    log_negative_infinity,
    f32::NEG_INFINITY,
    f32::NAN
);
normalized!(softmax, negative_infinity, f32::NEG_INFINITY, f32::NAN);
normalized!(log_softmax, log_positive_infinity, f32::INFINITY, f32::NAN);
normalized!(softmax, positive_infinity, f32::INFINITY, f32::NAN);
normalized!(log_softmax, log_large_offset, 1e30, -0.6931472);
normalized!(softmax, large_offset, 1e30, 0.5);

#[test]
fn empty_logmeanexp() {
    let y = Array::from_core(nn::logmeanexp(&floats(&[])).unwrap())
        .unwrap()
        .to_host::<f32>()
        .unwrap();
    assert!(y.len() == 1 && y.first().unwrap().is_nan());
}
#[test]
fn standardize_last_axis() {
    let x = array::<f32>(&[2, 2], vec![1., 3., 6., 6.]);
    let y = Array::from_core(nn::standardize(&x, 3.).unwrap())
        .unwrap()
        .to_host::<f32>()
        .unwrap();
    assert_eq!(y.as_slice().unwrap(), vec![-0.5, 0.5, 0., 0.]);
}

#[track_caller]
fn value_error(result: Result<CoreIrValue, CoreIrError>, expected: &str) {
    let err = result.unwrap_err();
    let CoreIrError::Source(e) = err else {
        panic!("expected ValueError({expected:?}), got {err:?}")
    };
    assert_eq!(
        (e.class, e.message.as_str()),
        (SourceErrorClass::ValueError, expected)
    );
}
macro_rules! dtype_check {
 ($name:ident,$op:ident $(,$arg:expr)*) => {
 #[test] fn $name(){
 value_error(random::core::$op(&key(),$($arg,)* &[1],Int32),concat!("dtype argument to `",stringify!($op),"` must be a float dtype, got int32"));
 }
 }
}
dtype_check!(uniform_dtype, uniform, 0., 1.);
dtype_check!(laplace_dtype, laplace);
dtype_check!(logistic_dtype, logistic);
dtype_check!(exponential_dtype, exponential);
dtype_check!(cauchy_dtype, cauchy);
dtype_check!(maxwell_dtype, maxwell);
dtype_check!(beta_dtype, beta, 2., 3.);
dtype_check!(gamma_dtype, gamma, &floats(&[2.]));
dtype_check!(dirichlet_dtype, dirichlet, &floats(&[2., 3.]));
#[test]
fn normal_dtype() {
    value_error(
        random::core::normal(&key(), &[1], Int32),
        "dtype argument to `normal` must be a float or complex dtype, got int32",
    );
}
#[test]
fn truncated_normal_bad_mode_before_dtype() {
    value_error(
        random::core::truncated_normal(&key(), -1., 1., &[2], Int32, "other"),
        "Must provide valid mode for truncated_normal, got: other",
    );
}
#[test]
fn high_mode_truncated_normal() {
    let y = random::core::truncated_normal(&key(), -1., 1., &[8], Float32, "high").unwrap();
    let out = Array::from_core(y).unwrap().to_host::<f32>().unwrap();
    let v = &out;
    assert_eq!(out.shape(), [8]);
    let expected = [
        -0.8618597,
        -0.94128853,
        0.6033195,
        0.9151938,
        -0.1198837,
        0.28711334,
        0.5585531,
        -0.3301493,
    ];
    for (got, want) in v.iter().zip(expected) {
        assert!((got - want).abs() < 2e-6, "expected {want}, got {got}");
    }
}
#[test]
fn gumbel_mode() {
    value_error(
        random::core::gumbel(&key(), &[2], Float32, "other"),
        "Must provide valid mode for gumbel got: other",
    );
}
#[test]
fn choice_empty_preserves_population_dtype() {
    let y = random::core::choice(&key(), Some(&floats(&[])), 0, &[0], false, None, "low").unwrap();
    assert_eq!(
        Array::from_core(y)
            .unwrap()
            .to_host::<f32>()
            .unwrap()
            .as_slice()
            .unwrap(),
        Vec::<f32>::new()
    );
}
#[test]
fn choice_empty_preserves_population_tail() {
    let x = array::<i32>(&[3, 2], vec![1; 6]);
    let y = random::core::choice(&key(), Some(&x), 3, &[2, 0], true, None, "low").unwrap();
    assert_eq!(
        Array::from_core(y)
            .unwrap()
            .to_host::<i32>()
            .unwrap()
            .shape(),
        &[2, 0, 2]
    );
}
#[test]
fn split_batched_raw_key() {
    let k = array::<u32>(&[1, 2], vec![0, 0]);
    value_error(
        random::split(&k, &[2]),
        "split accepts a single key, but was given a key array of shape (1, 2) != (). Use jax.vmap for batching.",
    );
}
#[test]
fn fold_in_batched_raw_key() {
    let k = array::<u32>(&[2, 2], vec![0; 4]);
    value_error(
        random::fold_in(&k, 0),
        "fold_in accepts a single key, but was given a key array of shape (2, 2) != (). Use jax.vmap for batching.",
    );
}

// Raw Threefry key [0, 0], shape (16,). Each dtype was sampled directly in JAX.
macro_rules! narrow {
    ($name:ident,$dtype:ident,$storage:ident,$min:expr,$max:expr,$expected:expr) => {
        #[test]
        fn $name() {
            let result = random::core::randint(&key(), $min, $max, &[16], $dtype).unwrap();
            let out = Array::from_core(result)
                .unwrap()
                .to_host::<$storage>()
                .unwrap();
            assert_eq!(out.shape(), [16]);
            assert_eq!(out.as_slice().unwrap(), $expected);
        }
    };
}
narrow!(
    int8_sampling,
    Int8,
    i8,
    -120,
    111,
    vec![
        -35, 78, 5, -104, 47, 18, 21, -43, -75, 57, 10, -27, -23, 45, 26, -8
    ]
);
narrow!(
    uint8_sampling,
    Uint8,
    u8,
    0,
    256,
    vec![
        101, 80, 200, 61, 3, 211, 144, 31, 117, 59, 100, 10, 88, 67, 219, 99
    ]
);
narrow!(
    int16_sampling,
    Int16,
    i16,
    -1000,
    1000,
    vec![
        -211, -1000, -288, 373, -229, 347, -168, -377, 813, -797, 396, 514, 320, -421, 979, -165
    ]
);
narrow!(
    uint16_sampling,
    Uint16,
    u16,
    1,
    65536,
    vec![
        50375, 46006, 34998, 51089, 7197, 33358, 59518, 15564, 31174, 31879, 50462, 39625, 36851,
        5905, 60600, 4736
    ]
);

mod scaled {
    use super::*;
    fn call(shapes: [&[usize]; 4]) -> Result<CoreIrValue, CoreIrError> {
        let [a, b, sa, sb] = shapes.map(|s| array::<f32>(s, vec![1.; s.iter().product()]));
        nn::scaled_matmul(&a, &b, &sa, &sb, None)
    }
    const VALID: [&[usize]; 4] = [&[1, 2, 32], &[1, 3, 32], &[1, 2, 1], &[1, 3, 1]];
    #[test]
    fn valid_scaled_matmul_cpu_result() {
        let out = Array::from_core(call(VALID).unwrap())
            .unwrap()
            .to_host::<f32>()
            .unwrap();
        assert_eq!(out.shape(), [1, 2, 3]);
        assert_eq!(out.as_slice().unwrap(), vec![32.; 6]);
    }
    macro_rules! reject {
        ($name:ident,$index:expr,$shape:expr,$msg:literal) => {
            #[test]
            fn $name() {
                let mut shapes = VALID;
                shapes[$index] = $shape;
                value_error(call(shapes), $msg);
            }
        };
    }
    reject!(
        lhs_rank,
        0,
        &[1, 2],
        "scaled_matmul requires all inputs to be 3-dimensional arrays"
    );
    reject!(
        rhs_rank,
        1,
        &[1, 2],
        "scaled_matmul requires all inputs to be 3-dimensional arrays"
    );
    reject!(
        lhs_scale_rank,
        2,
        &[1, 2],
        "scaled_matmul requires all inputs to be 3-dimensional arrays"
    );
    reject!(
        rhs_scale_rank,
        3,
        &[1, 2],
        "scaled_matmul requires all inputs to be 3-dimensional arrays"
    );
    reject!(
        input_batch,
        1,
        &[2, 3, 32],
        "scaled_matmul requires inputs a and b to have matching batch (B) and contract (K) dimensions, but got shapes (1, 2, 32) and (2, 3, 32)"
    );
    reject!(
        input_contract,
        1,
        &[1, 3, 64],
        "scaled_matmul requires inputs a and b to have matching batch (B) and contract (K) dimensions, but got shapes (1, 2, 32) and (1, 3, 64)"
    );
    reject!(
        scale_batch,
        3,
        &[2, 3, 1],
        "scaled_matmul requires scales to have matching batch (B) and contract (K) dimensions, but got shapes (1, 2, 1) and (2, 3, 1)"
    );
    reject!(
        scale_contract,
        3,
        &[1, 3, 2],
        "scaled_matmul requires scales to have matching batch (B) and contract (K) dimensions, but got shapes (1, 2, 1) and (1, 3, 2)"
    );
    reject!(
        scale_rows,
        2,
        &[1, 4, 1],
        "scaled_matmul requires scales to match non-contract dimensions of inputs, but got shapes a: (1, 2, 32), b: (1, 3, 32), a_scales: (1, 4, 1), b_scales: (1, 3, 1)"
    );
    reject!(
        scale_cols,
        3,
        &[1, 4, 1],
        "scaled_matmul requires scales to match non-contract dimensions of inputs, but got shapes a: (1, 2, 32), b: (1, 3, 32), a_scales: (1, 2, 1), b_scales: (1, 4, 1)"
    );
    #[test]
    fn no_configs_uses_regular_dot_general() {
        let a = array::<f32>(&[1, 2], vec![1., 2.]);
        let b = array::<f32>(&[2, 1], vec![3., 4.]);
        let dims = nn::DotDimensionNumbers::new([1], [0], [], []);
        let out = nn::scaled_dot_general(&a, &b, dims, None, None, None).unwrap();
        let h = Array::from_core(out).unwrap().to_host::<f32>().unwrap();
        assert_eq!(h.shape(), &[1, 1]);
        assert_eq!(h.as_slice().unwrap(), vec![11.]);
    }
}

#[test]
fn declared_nn_defaults_match_runtime() {
    // Use the Python implementation defaults where the type stub uses ellipses.
    let expected = [
        "gelu(x, approximate=True)",
        "log_softmax(x, axis=-1, where=None)",
        "softmax(x, axis=-1, where=None)",
    ];
    let absent: Vec<_> = expected
        .into_iter()
        .filter(|s| !nn::NN_PUBLIC_SIGNATURES.contains(s))
        .collect();
    assert!(absent.is_empty(), "{absent:?}");
}
