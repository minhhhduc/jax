use jax::_src::autodidax2_part1::{
    add, add_dual, build_jaxpr, derivative, eval_jaxpr, foo, foo_dual, jvp,
    mul_dual, nth_order_derivative, Autodidax2Error, DualNumber, ErrorKind, Value,
};

fn float(value: f64) -> Value {
    Value::Float(value)
}

#[test]
fn evaluation_and_dual_number_rules_match_the_tutorial() {
    assert_eq!(foo(float(2.0)).unwrap(), float(10.0));
    assert_eq!(
        add_dual(DualNumber { primal: 2.0, tangent: 1.0 }, DualNumber { primal: 3.0, tangent: 4.0 }),
        DualNumber { primal: 5.0, tangent: 5.0 }
    );
    assert_eq!(
        mul_dual(DualNumber { primal: 2.0, tangent: 1.0 }, DualNumber { primal: 5.0, tangent: 4.0 }),
        DualNumber { primal: 10.0, tangent: 13.0 }
    );
    assert_eq!(foo_dual(DualNumber { primal: 2.0, tangent: 1.0 }), DualNumber { primal: 10.0, tangent: 7.0 });
}

#[test]
fn jvp_and_higher_order_derivatives_preserve_interpreter_nesting() {
    assert_eq!(jvp(foo, float(2.0), float(1.0)).unwrap(), (float(10.0), float(7.0)));
    assert_eq!(nth_order_derivative(0, foo, float(2.0)).unwrap(), float(10.0));
    assert_eq!(nth_order_derivative(1, foo, float(2.0)).unwrap(), float(7.0));
    assert_eq!(nth_order_derivative(2, foo, float(2.0)).unwrap(), float(2.0));
    assert_eq!(nth_order_derivative(3, foo, float(2.0)).unwrap(), float(0.0));

    fn perturbation_confusion(value: Value) -> Result<Value, Autodidax2Error> {
        let constant_derivative = derivative(|_| Ok(value.clone()), float(0.0))?;
        jax::_src::autodidax2_part1::mul(value, constant_derivative)
    }
    assert_eq!(derivative(perturbation_confusion, float(0.0)).unwrap(), float(0.0));
}

#[test]
fn staging_builds_an_untyped_jaxpr_and_round_trips_through_the_interpreter() {
    let jaxpr = build_jaxpr(|args| foo(args[0].clone()), 1).unwrap();
    assert_eq!(jaxpr.parameters, vec!["v_1"]);
    assert_eq!(jaxpr.equations.len(), 2);
    assert_eq!(jaxpr.equations[0].var, "v_2");
    assert_eq!(jaxpr.equations[1].var, "v_3");
    assert_eq!(eval_jaxpr(&jaxpr, &[float(2.0)]).unwrap(), float(10.0));
    assert!(jaxpr.to_string().contains("v_3 = Op.mul"));
}

#[test]
fn interpreter_contracts_return_source_shaped_errors() {
    let error = add(float(1.0), Value::Var("x".to_owned())).unwrap_err();
    assert_eq!(error.kind, ErrorKind::TypeError);
    let jaxpr = build_jaxpr(|args| foo(args[0].clone()), 1).unwrap();
    let error = eval_jaxpr(&jaxpr, &[]).unwrap_err();
    assert_eq!(error.kind, ErrorKind::ArityError);
}
