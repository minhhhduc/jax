use jax::example_libraries::optimizers::{
    Schedule, adam_default, adagrad_default, make_schedule, rmsprop_default,
    rmsprop_momentum_default, sm3_default,
};
use jax::example_libraries::stax::{
    DEFAULT_BATCH_NORM_AXIS, DEFAULT_PADDING, AvgPoolWithSpec, BatchNorm,
    ConvolutionDescriptor, Dropout, MaxPoolWithSpec, batch_norm_default,
    convolution_descriptor, convolution_transpose_descriptor, dropout_default,
    fan_in_concat_default, shape_dependent_with,
};

#[test]
fn optimizer_contracts_keep_source_defaults_and_schedule_inputs() {
    let schedule = Schedule::from_fn(|step| step as f64 * 0.25);
    assert_eq!(make_schedule(schedule.clone()).unwrap().at(4), 1.0);

    for (optimizer, name, slots) in [
        (adagrad_default(0.1).unwrap(), "adagrad", 2),
        (rmsprop_default(0.1).unwrap(), "rmsprop", 1),
        (rmsprop_momentum_default(0.1).unwrap(), "rmsprop_momentum", 2),
        (adam_default(0.1).unwrap(), "adam", 2),
        (sm3_default(0.1).unwrap(), "sm3", 2),
    ] {
        assert_eq!(optimizer.name(), name);
        assert_eq!(optimizer.slot_count_for_contract(), slots);
        assert_eq!(optimizer.schedule_for_contract().at(0), 0.1);
    }
}

#[test]
fn stax_contracts_preserve_defaults_descriptors_and_validation() {
    let conv = convolution_descriptor(("NHWC", "HWIO", "NHWC"), 4, &[3, 3], None, None)
        .unwrap();
    assert_eq!(conv.strides, vec![1, 1]);
    assert_eq!(conv.padding, DEFAULT_PADDING);
    assert!(!conv.transposed);
    assert!(convolution_transpose_descriptor(
        ("NHC", "HIO", "NHC"),
        4,
        &[3],
        None,
        None
    )
    .unwrap()
    .transposed);

    assert_eq!(batch_norm_default(true, true).unwrap().name, "BatchNorm");
    assert_eq!(DEFAULT_BATCH_NORM_AXIS, &[0, 1, 2]);
    assert!(BatchNorm(&[], 1e-5, true, true).is_err());
    assert_eq!(dropout_default(0.5).unwrap().name, "Dropout");
    assert_eq!(Dropout(0.5, "eval").unwrap().name, "Dropout");
    assert_eq!(Dropout(0.0, "train").unwrap().name, "Dropout");
    assert_eq!(fan_in_concat_default().name, "FanInConcat");
    assert_eq!(MaxPoolWithSpec(&[2, 2], None, "VALID", "NHWC").unwrap().name, "MaxPool");
    assert_eq!(AvgPoolWithSpec(&[2, 2], None, "VALID", "NCHW").unwrap().name, "AvgPool");
    assert!(MaxPoolWithSpec(&[2], None, "VALID", "HW").is_err());
    assert!(shape_dependent_with(|_| jax::example_libraries::stax::Relu).shape_dependent);

    let descriptor = ConvolutionDescriptor::new(
        ("NHWC", "HWIO", "NHWC"),
        4,
        &[3, 3],
        Some(&[2, 1]),
        "SAME",
        false,
    )
    .unwrap();
    assert_eq!(descriptor.strides, vec![2, 1]);
}
