//! End-user facade checks with Python-free numerical expectations.
use jax::numpy as jnp;

fn close(value: &jax::Array, expected: &[f32]) {
    let actual = value.as_f32_vec().unwrap();
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(expected) {
        assert!((actual - expected).abs() < 1e-5, "{actual} != {expected}");
    }
}

fn live_cpu_available() -> bool {
    if std::env::var_os("PJRT_CPU_PLUGIN_PATH").is_some() {
        true
    } else {
        eprintln!("live CPU check skipped: PJRT_CPU_PLUGIN_PATH is unset");
        false
    }
}

#[test]
fn arrays_operators_metadata_and_errors() {
    let a = jnp::array([1.0, 2.0, 3.0, 4.0]);
    let b = jnp::array(vec![10.0_f32, 20.0, 30.0, 40.0]);
    assert_eq!(a.shape(), &[4]);
    assert_eq!(a.dtype(), jax::dtypes::DType::Float32);
    a.block_until_ready().unwrap();
    assert_eq!(a.to_host::<f32>().unwrap().shape(), a.shape());
    assert!(format!("{a}").contains("Array"));
    assert!(format!("{a:?}").contains("shape"));

    macro_rules! ownership {
        ($operator:tt, $expected:expr) => {
            close(&(&a $operator &b), $expected);
            close(&(a.clone() $operator &b), $expected);
            close(&(&a $operator b.clone()), $expected);
            close(&(a.clone() $operator b.clone()), $expected);
        };
    }
    ownership!(+, &[11.0, 22.0, 33.0, 44.0]);
    ownership!(-, &[-9.0, -18.0, -27.0, -36.0]);
    ownership!(*, &[10.0, 40.0, 90.0, 160.0]);
    ownership!(/, &[0.1, 0.1, 0.1, 0.1]);
    close(&(-&a), &[-1.0, -2.0, -3.0, -4.0]);
    close(&(-a.clone()), &[-1.0, -2.0, -3.0, -4.0]);
    close(&a.try_add(&b).unwrap(), &[11.0, 22.0, 33.0, 44.0]);
    close(&a.try_sub(&a).unwrap(), &[0.0; 4]);
    close(&a.try_mul(a.clone()).unwrap(), &[1.0, 4.0, 9.0, 16.0]);
    close(&a.try_div(&a).unwrap(), &[1.0; 4]);
    close(&a.try_neg().unwrap(), &[-1.0, -2.0, -3.0, -4.0]);

    macro_rules! scalars {
        ($($scalar:expr),+) => {$({
            let scalar = $scalar;
            close(&(&a + scalar), &[3.0, 4.0, 5.0, 6.0]);
            close(&(a.clone() + scalar), &[3.0, 4.0, 5.0, 6.0]);
            close(&(scalar + &a), &[3.0, 4.0, 5.0, 6.0]);
            close(&(scalar + a.clone()), &[3.0, 4.0, 5.0, 6.0]);
            close(&(&a - scalar), &[-1.0, 0.0, 1.0, 2.0]);
            close(&(scalar - &a), &[1.0, 0.0, -1.0, -2.0]);
            close(&(a.clone() - scalar), &[-1.0, 0.0, 1.0, 2.0]);
            close(&(scalar - a.clone()), &[1.0, 0.0, -1.0, -2.0]);
            close(&(&a * scalar), &[2.0, 4.0, 6.0, 8.0]);
            close(&(scalar * &a), &[2.0, 4.0, 6.0, 8.0]);
            close(&(a.clone() * scalar), &[2.0, 4.0, 6.0, 8.0]);
            close(&(scalar * a.clone()), &[2.0, 4.0, 6.0, 8.0]);
            close(&(&a / scalar), &[0.5, 1.0, 1.5, 2.0]);
            close(&(scalar / &a), &[2.0, 1.0, 2.0 / 3.0, 0.5]);
            close(&(a.clone() / scalar), &[0.5, 1.0, 1.5, 2.0]);
            close(&(scalar / a.clone()), &[2.0, 1.0, 2.0 / 3.0, 0.5]);
        })+};
    }
    scalars!(2.0_f32, 2.0_f64, 2_i32, 2_i64);

    let bad = jnp::array([1.0_f32, 2.0, 3.0]);
    let message = a.try_add(&bad).unwrap_err().to_string();
    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| &a + &bad))
        .expect_err("shape mismatch must panic");
    let panic_message = panic
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| panic.downcast_ref::<&str>().copied())
        .unwrap();
    assert_eq!(panic_message, message);
    assert!(jnp::try_reshape(&a, &[3]).is_err());
}

#[test]
fn numpy_construction_borrowing_and_math() {
    let values = [1.0_f32, 2.0, 3.0, 4.0];
    close(&jnp::array(&values[..]), &values);
    close(&jnp::array(values.to_vec()), &values);
    let matrix = jnp::array([[1.0, 2.0], [3.0, 4.0]]);
    assert_eq!(matrix.shape(), &[2, 2]);
    let rows = [[1.0_f32, 2.0], [3.0, 4.0]];
    close(&jnp::array(&rows[..]), &values);
    close(
        &jnp::array(vec![vec![1.0_f32, 2.0], vec![3.0, 4.0]]),
        &values,
    );
    let ragged = jnp::try_array(vec![vec![1.0_f32], vec![2.0, 3.0]]).unwrap_err();
    assert!(ragged.to_string().contains("inhomogeneous shape"));
    close(&jnp::reshape(&matrix, &[4]), &values);
    close(&jnp::transpose(matrix.clone(), None), &[1.0, 3.0, 2.0, 4.0]);
    close(&jnp::zeros(&[2], jax::dtypes::DType::Float32), &[0.0, 0.0]);
    close(&jnp::ones(&[2], jax::dtypes::DType::Float32), &[1.0, 1.0]);
    close(&jnp::arange(0.0, 4.0, 1.0), &[0.0, 1.0, 2.0, 3.0]);
    close(
        &jnp::linspace(0.0, 1.0, 3, true, jax::dtypes::DType::Float32),
        &[0.0, 0.5, 1.0],
    );
    let x = jnp::array([1.0, 2.0]);
    let y = jnp::array([3.0, 4.0]);
    close(&jnp::add(&x, &y), &[4.0, 6.0]);
    close(&jnp::subtract(&y, &x), &[2.0, 2.0]);
    close(&jnp::multiply(&x, &y), &[3.0, 8.0]);
    close(&jnp::divide(&y, &x), &[3.0, 2.0]);
    close(&jnp::dot(&x, &y), &[11.0]);
    close(
        &jnp::matmul(&matrix, matrix.clone()),
        &[7.0, 10.0, 15.0, 22.0],
    );
    close(&jnp::sum(&x * &x), &[5.0]);
    close(&jnp::mean(x.clone()), &[1.5]);
    close(&jnp::log(jnp::exp(&x)), &[1.0, 2.0]);
    close(&jnp::sin(jnp::array([0.0_f32])), &[0.0]);
    close(&jnp::cos(jnp::array([0.0_f32])), &[1.0]);
    close(&jnp::sqrt(&x * &x), &[1.0, 2.0]);
    close(&jnp::sqrt(jnp::array([1_i32, 4])), &[1.0, 2.0]);
    close(
        &jnp::exp(jnp::array([0_i32, 1])),
        &[1.0, std::f32::consts::E],
    );
    close(&jnp::abs(-&x), &[1.0, 2.0]);
    close(&jnp::maximum(&x, &y), &[3.0, 4.0]);
    close(&jnp::minimum(&x, &y), &[1.0, 2.0]);
    close(&jnp::where_(jnp::array([true, false]), &x, &y), &[1.0, 4.0]);
    close(
        &jnp::where_(jnp::array([1_i32, 0]), &x, jnp::array(4_i32)),
        &[1.0, 4.0],
    );
    assert!(jnp::try_arange(0.0, 1.0, 0.0).is_err());
}

#[test]
fn promotion_and_integer_reductions_follow_python_defaults() {
    let count = jnp::sum(jnp::array([true, false, true]));
    assert_eq!(count.dtype(), jax::dtypes::DType::Int32);
    close(&(count + 0.0_f32), &[2.0]);
    let integers = jnp::array([3_i32, 5]);
    let divisor = jnp::array([2_i32, 2]);
    let quotient = jnp::divide(&integers, &divisor);
    assert_eq!(quotient.dtype(), jax::dtypes::DType::Float32);
    close(&quotient, &[1.5, 2.5]);
    close(&(&integers / &divisor), &[1.5, 2.5]);
    close(&integers.try_div(&divisor).unwrap(), &[1.5, 2.5]);
    let floats = jnp::array([0.5_f32, 1.5]);
    let mixed = jnp::add(&floats, &integers);
    assert_eq!(mixed.dtype(), jax::dtypes::DType::Float32);
    close(&mixed, &[3.5, 6.5]);
    close(&(&floats + &integers), &[3.5, 6.5]);
    let large_mean = jnp::mean(jnp::array([i32::MAX, i32::MAX]));
    assert_eq!(large_mean.dtype(), jax::dtypes::DType::Float32);
    close(&large_mean, &[2147483648.0]);
}

macro_rules! check_arity {
    (($($arg:ident),+), $body:expr, $value:expr, $mapped:expr) => {{
        fn raw($($arg: &jax::Array),+) -> jax::Array { $body }
        #[jax::grad]
        fn attr_grad($($arg: &jax::Array),+) -> jax::Array { $body }
        #[jax::value_and_grad]
        fn attr_value_grad($($arg: &jax::Array),+) -> jax::Array { $body }
        #[jax::vmap]
        fn attr_vmap($($arg: &jax::Array),+) -> jax::Array { $body }
        #[jax::remat]
        fn attr_remat($($arg: &jax::Array),+) -> jax::Array { $body }
        #[jax::checkpoint]
        fn attr_checkpoint($($arg: &jax::Array),+) -> jax::Array { $body }
        #[jax::jit]
        fn attr_jit($($arg: &jax::Array),+) -> jax::Array { $body }
        {
            let x = jnp::array([1.0, 2.0]);
            $(let $arg = &x;)+
            close(&jax::grad(raw)($($arg),+), &[2.0, 4.0]);
            close(&jax::macros::grad!(raw)($($arg),+), &[2.0, 4.0]);
            close(&attr_grad($($arg),+), &[2.0, 4.0]);
            for pair in [jax::value_and_grad(raw)($($arg),+),
                         jax::macros::value_and_grad!(raw)($($arg),+),
                         attr_value_grad($($arg),+)] {
                close(&pair.0, &[$value]);
                close(&pair.1, &[2.0, 4.0]);
            }
            close(&jax::remat(raw)($($arg),+), &[$value]);
            close(&jax::macros::remat!(raw)($($arg),+), &[$value]);
            close(&attr_remat($($arg),+), &[$value]);
            close(&jax::checkpoint(raw)($($arg),+), &[$value]);
            close(&jax::macros::checkpoint!(raw)($($arg),+), &[$value]);
            close(&attr_checkpoint($($arg),+), &[$value]);
            if live_cpu_available() {
                for output in [jax::jit(raw)($($arg),+),
                               jax::macros::jit!(raw)($($arg),+),
                               attr_jit($($arg),+)] {
                    assert!(output.is_on_device());
                    output.block_until_ready().unwrap();
                    close(&output, &[$value]);
                }
            }
        }
        {
            let batch = jnp::array([[1.0, 2.0], [3.0, 4.0]]);
            $(let $arg = &batch;)+
            close(&jax::vmap(raw)($($arg),+), $mapped);
            close(&jax::macros::vmap!(raw)($($arg),+), $mapped);
            close(&attr_vmap($($arg),+), $mapped);
        }
    }};
}

#[test]
fn all_transform_forms_accept_one_to_four_arguments() {
    check_arity!((a), jnp::sum(a * a), 5.0, &[5.0, 25.0]);
    check_arity!((a, b), jnp::sum(a * a + b), 8.0, &[8.0, 32.0]);
    check_arity!((a, b, c), jnp::sum(a * a + b + c), 11.0, &[11.0, 39.0]);
    check_arity!(
        (a, b, c, d),
        jnp::sum(a * a + b + c + d),
        14.0,
        &[14.0, 46.0]
    );
}

#[jax::jit]
fn polynomial(a: &jax::Array, b: &jax::Array) -> jax::Array {
    (a + b) * a + 2.0
}

#[jax::jit]
#[jax::vmap]
#[jax::grad]
fn batch_grad(x: &jax::Array) -> jax::Array {
    jnp::sum(x * x)
}

#[jax::jit]
#[jax::value_and_grad]
fn compiled_value_grad(x: &jax::Array) -> jax::Array {
    jnp::sum(x * x)
}

#[test]
fn typed_closures_and_nested_transforms() {
    let x = jnp::array([1.0, 2.0]);
    let g = jax::grad(|x: &jax::Array| jnp::sum(x * x));
    close(&g(&x), &[2.0, 4.0]);
    close(
        &jax::grad(jax::grad(|x: &jax::Array| jnp::sum(x * x)))(&jnp::array(3.0_f32)),
        &[2.0],
    );
    close(
        &jax::grad(jax::checkpoint(|x: &jax::Array| jnp::sum(x * x)))(&x),
        &[2.0, 4.0],
    );
    let batch = jnp::array([[1.0, 2.0], [3.0, 4.0]]);
    close(
        &jax::vmap(jax::grad(|x: &jax::Array| jnp::sum(x * x)))(&batch),
        &[2.0, 4.0, 6.0, 8.0],
    );
    let reshaped_grad = jax::grad(jax::remat(|x: &jax::Array| {
        let flat = jnp::reshape(x, &[-1]);
        jnp::sum(&flat * &flat)
    }))(&batch);
    assert_eq!(reshaped_grad.shape(), &[2, 2]);
    close(&reshaped_grad, &[2.0, 4.0, 6.0, 8.0]);
    let error = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        jax::grad(|x: &jax::Array| x * x)(&x)
    }));
    assert!(error.is_err(), "grad must reject a non-scalar output");
}

#[test]
fn live_pjrt_cpu_and_stacked_decorators() {
    if !live_cpu_available() {
        return;
    }
    let a = jnp::array([1.0, 2.0, 3.0, 4.0]);
    let b = jnp::array([10.0, 20.0, 30.0, 40.0]);
    let placed = jax::device_put_default(a.to_host::<f32>().unwrap().view()).unwrap();
    assert!(placed.is_on_device());
    close(&placed, &[1.0, 2.0, 3.0, 4.0]);
    close(&polynomial(&placed, &b), &[13.0, 46.0, 101.0, 178.0]);
    let y = polynomial(&a, &b);
    assert!(y.is_on_device());
    close(&y, &[13.0, 46.0, 101.0, 178.0]);
    let batch = jnp::array([[1.0, 2.0], [3.0, 4.0]]);
    let composed = jax::jit(jax::vmap(jax::grad(|x: &jax::Array| jnp::sum(x * x))));
    let macro_composed =
        jax::macros::jit!(jax::macros::vmap!(jax::macros::grad!(|x: &jax::Array| {
            jnp::sum(x * x)
        })));
    for output in [composed(&batch), macro_composed(&batch), batch_grad(&batch)] {
        assert!(output.is_on_device());
        close(&output, &[2.0, 4.0, 6.0, 8.0]);
    }
    let (value, gradient) = compiled_value_grad(&a);
    assert!(value.is_on_device() && gradient.is_on_device());
    close(&value, &[30.0]);
    close(&gradient, &[2.0, 4.0, 6.0, 8.0]);
    let trace_count = std::rc::Rc::new(std::cell::Cell::new(0));
    let counter = trace_count.clone();
    let squared = jax::jit(move |x: &jax::Array| {
        counter.set(counter.get() + 1);
        x * x
    });
    let flattened = jax::jit(|x: &jax::Array| jnp::reshape(x, &[-1]))(&batch);
    assert!(flattened.is_on_device());
    assert_eq!(flattened.shape(), &[4]);
    close(&flattened, &[1.0, 2.0, 3.0, 4.0]);
    for _ in 0..2 {
        let output = squared(&a);
        assert!(output.is_on_device());
        close(&output, &[1.0, 4.0, 9.0, 16.0]);
        assert_eq!(
            trace_count.get(),
            1,
            "same shape and dtype reuse the executable"
        );
    }
    let shorter = squared(&jnp::array([2.0, 3.0]));
    assert!(shorter.is_on_device());
    close(&shorter, &[4.0, 9.0]);
    assert_eq!(trace_count.get(), 2, "a new shape needs another executable");
    let integers = squared(&jnp::array([1_i32, 2, 3, 4]));
    assert!(integers.is_on_device());
    assert_eq!(integers.dtype(), jax::dtypes::DType::Int32);
    assert_eq!(trace_count.get(), 3, "a new dtype needs another executable");
    jax::clear_caches();
    let again = squared(&a);
    assert!(again.is_on_device());
    close(&again, &[1.0, 4.0, 9.0, 16.0]);
    assert_eq!(
        trace_count.get(),
        4,
        "clear_caches invalidates compiled executables"
    );
    let cloned = again.clone();
    drop(again);
    close(&cloned, &[1.0, 4.0, 9.0, 16.0]);
    close(&polynomial(&a, &b), &[13.0, 46.0, 101.0, 178.0]);
}
