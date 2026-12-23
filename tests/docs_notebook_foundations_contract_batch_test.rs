#[path = "../docs/array_refs.rs"]
mod array_refs_notebook;
#[path = "../docs/autodidax2_part1.rs"]
mod autodidax2_notebook;
#[path = "../docs/parallel.rs"]
mod parallel_notebook;

use jax::_src::core::SourceErrorClass;
use jax::_src::dtypes::DType;
use jax::_src::mesh::AxisType;
use num_bigint::BigInt;

#[test]
fn autodidax_notebook_reuses_interpreters_and_staging_contracts() {
    assert_eq!(autodidax2_notebook::PRIMITIVES, ["add", "mul"]);
    assert_eq!(autodidax2_notebook::Op::Add.name(), "add");
    assert_eq!(autodidax2_notebook::add(autodidax2_notebook::Value::Float(1.0), autodidax2_notebook::Value::Float(2.0)).unwrap(), autodidax2_notebook::Value::Float(3.0));
    assert_eq!(autodidax2_notebook::foo(autodidax2_notebook::Value::Float(2.0)).unwrap(), autodidax2_notebook::Value::Float(10.0));
    assert_eq!(autodidax2_notebook::add_dual(autodidax2_notebook::DualNumber { primal: 1.0, tangent: 2.0 }, autodidax2_notebook::DualNumber { primal: 3.0, tangent: 4.0 }), autodidax2_notebook::DualNumber { primal: 4.0, tangent: 6.0 });
    assert_eq!(autodidax2_notebook::mul_dual(autodidax2_notebook::DualNumber { primal: 2.0, tangent: 1.0 }, autodidax2_notebook::DualNumber { primal: 5.0, tangent: 4.0 }), autodidax2_notebook::DualNumber { primal: 10.0, tangent: 13.0 });
    assert_eq!(autodidax2_notebook::foo_dual(autodidax2_notebook::DualNumber { primal: 2.0, tangent: 1.0 }), autodidax2_notebook::DualNumber { primal: 10.0, tangent: 7.0 });
    assert_eq!(autodidax2_notebook::jvp(autodidax2_notebook::foo, autodidax2_notebook::Value::Float(2.0), autodidax2_notebook::Value::Float(1.0)).unwrap(), (autodidax2_notebook::Value::Float(10.0), autodidax2_notebook::Value::Float(7.0)));
    assert_eq!(autodidax2_notebook::derivative(autodidax2_notebook::foo, autodidax2_notebook::Value::Float(2.0)).unwrap(), autodidax2_notebook::Value::Float(7.0));
    assert_eq!(autodidax2_notebook::nth_order_derivative(2, autodidax2_notebook::foo, autodidax2_notebook::Value::Float(2.0)).unwrap(), autodidax2_notebook::Value::Float(2.0));
    let jaxpr = autodidax2_notebook::build_jaxpr(|args| autodidax2_notebook::foo(args[0].clone()), 1).unwrap();
    assert_eq!(autodidax2_notebook::eval_jaxpr(&jaxpr, &[autodidax2_notebook::Value::Float(2.0)]).unwrap(), autodidax2_notebook::Value::Float(10.0));
    assert_eq!(autodidax2_notebook::add(autodidax2_notebook::Value::Float(1.0), autodidax2_notebook::Value::Var("x".into())).unwrap_err().kind, autodidax2_notebook::ErrorKind::TypeError);
    fn identity(value: autodidax2_notebook::Value) -> Result<autodidax2_notebook::Value, autodidax2_notebook::Autodidax2Error> { Ok(value) }
    assert_eq!(autodidax2_notebook::derivative(identity, autodidax2_notebook::Value::Float(0.0)).unwrap(), autodidax2_notebook::Value::Float(1.0));
    assert_eq!(autodidax2_notebook::SAMPLE_TANGENT, 1.0);
    assert_eq!(autodidax2_notebook::CONSTANT_OFFSET, 3.0);
    assert_eq!(autodidax2_notebook::notebook_contract().staging_and_evaluation, true);
}

#[test]
fn array_refs_notebook_preserves_lifecycle_restrictions_and_gradient_binding() {
    let reference = array_refs_notebook::new_ref(0_i32).unwrap();
    array_refs_notebook::set(&reference, None, 2).unwrap();
    assert_eq!(array_refs_notebook::swap(&reference, None, 3).unwrap(), 2);
    array_refs_notebook::addupdate(&reference, None, 2).unwrap();
    assert_eq!(array_refs_notebook::get(&reference, None).unwrap(), 5);
    assert_eq!(array_refs_notebook::freeze(&reference).unwrap(), 5);
    assert_eq!(array_refs_notebook::get(&reference, None).unwrap_err().source_class(), Some(SourceErrorClass::ValueError));
    let released = array_refs_notebook::new_ref(1_i32).unwrap();
    array_refs_notebook::free_ref(&released).unwrap();
    assert!(array_refs_notebook::get(&released, None).is_err());
    let indexed = array_refs_notebook::normalize_indexer(None, &[BigInt::from(3)]).unwrap();
    assert_eq!(indexed.indices().len(), 1);
    let duplicate = array_refs_notebook::RefCallContract { duplicate_args: Some((0, 1)), ..Default::default() };
    assert!(array_refs_notebook::validate_ref_call(&duplicate).is_err());
    assert_eq!(array_refs_notebook::notebook_contract().numpy_style_indexing, true);
    assert_eq!(
        array_refs_notebook::validate_gradient_binding(true, Some(array_refs_notebook::GradientBinding::Ref), true).unwrap(),
        array_refs_notebook::GradientBinding::Ref
    );
    assert!(array_refs_notebook::validate_gradient_binding(true, None, false).is_err());
    assert_eq!(array_refs_notebook::NUM_LAYERS, 3);
}

#[test]
fn parallel_notebook_preserves_mesh_axis_types_and_transition_guards() {
    assert_eq!(parallel_notebook::CPU_DEVICE_COUNT, 8);
    let explicit = parallel_notebook::explicit_mesh().unwrap();
    assert_eq!(explicit.axis_names(), &["X".to_owned(), "Y".to_owned()]);
    assert_eq!(explicit.axis_types(), &[AxisType::Explicit, AxisType::Explicit]);
    assert_eq!(explicit.axis_sizes(), &[4.into(), 2.into()]);
    let auto = parallel_notebook::auto_mesh().unwrap();
    assert_eq!(auto.axis_types(), &[AxisType::Auto, AxisType::Auto]);
    let single = parallel_notebook::single_axis_explicit_mesh().unwrap();
    assert_eq!(single.axis_names(), &["A".to_owned()]);
    assert_eq!(single.axis_sizes(), &[8.into()]);
    assert_eq!(parallel_notebook::auto_axes(&auto, Some(&["X"]), true).unwrap().unwrap().axis_types(), &[AxisType::Auto, AxisType::Auto]);
    let switched = parallel_notebook::explicit_axes(&auto, Some(&["X"]), true, false).unwrap();
    assert_eq!(switched.axis_types(), &[AxisType::Explicit, AxisType::Auto]);
    parallel_notebook::validate_context_mesh_match(&explicit, &explicit).unwrap();
    assert_eq!(parallel_notebook::SINGLE_AXIS_MESH_SHAPE, [8]);
    assert_eq!(parallel_notebook::SINGLE_AXIS_MESH_NAME, "A");
    assert_eq!(parallel_notebook::REDUCTION_MARKER, "all-reduce(");
}

#[test]
fn notebook_contracts_keep_source_dtype_and_scalar_boundaries() {
    assert_eq!(jax::_src::dtypes::DType::Float32, DType::Float32);
    assert_eq!(autodidax2_notebook::SAMPLE_INPUT, 2.0);
    assert_eq!(array_refs_notebook::MICRO_BATCH_COUNT * array_refs_notebook::MICRO_BATCH_SIZE, 35);
    assert_eq!(array_refs_notebook::INITIAL_VECTOR_SHAPE, [3]);
}
