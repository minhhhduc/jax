use jax::_src::custom_derivatives::{custom_jvp, custom_vjp};

#[test]
fn custom_jvp_invokes_primal_and_registered_jvp_rule() {
    let f = custom_jvp(|x: f64| x * x)
        .with_nondiff_argnums(vec![])
        .defjvp(|x: f64, t: f64| (x * x, 2.0 * x * t));
    assert!(f.has_jvp());
    assert_eq!(f.call(3.0), 9.0);
    assert_eq!(f.call_jvp(3.0, 2.0).unwrap(), (9.0, 12.0));
}

#[test]
fn custom_derivative_registration_normalizes_options() {
    let jvp = custom_jvp(|x: f64| x)
        .with_nondiff_argnums(vec![3, 1, 3])
        .defjvp_with_symbolic_zeros(|x: f64, t: f64| (x, t), true);
    assert_eq!(jvp.nondiff_argnums(), &[1, 3]);
    assert!(jvp.symbolic_zeros());

    let vjp = custom_vjp(|x: f64| x).defvjp_with_symbolic_zeros(
        |x: f64| (x, x),
        |x: f64, g: f64| x + g,
        true,
    );
    assert!(vjp.symbolic_zeros());
}

#[test]
fn custom_vjp_invokes_primal_fwd_and_bwd_rules() {
    let f = custom_vjp(|x: f64| x * x * x).defvjp(
        |x: f64| (x * x * x, x),
        |x: f64, g: f64| 3.0 * x * x * g,
    );
    assert!(f.has_vjp());
    assert_eq!(f.call(2.0), 8.0);
    let (y, res) = f.call_fwd(2.0).unwrap();
    assert_eq!(y, 8.0);
    assert_eq!(f.call_bwd(res, 5.0).unwrap(), 60.0);
}
