use std::collections::BTreeMap;

use jax::_src::dtypes::DType;
use jax::_src::training_cookbook::{
    adam_update, get_dataset, get_dataset_on_device, init_adam_state, init_param_state,
    init_train_state, model_apply, train_loop, train_step, ArraySpec, Config, ErrorKind,
    RecordWriter, ShardingSpec, ode,
};

fn no_sharding() -> ShardingSpec {
    ShardingSpec::new(std::iter::empty::<Option<&str>>())
}

#[test]
fn config_and_parameter_tree_preserve_source_defaults_and_shapes() {
    let config = Config::default();
    assert_eq!(config.mesh_axis_names, vec!["fsdp"]);
    assert_eq!(config.mesh_shape, vec![8]);
    assert_eq!(config.seq_length, 128);
    assert_eq!(config.vocab_size, 256);
    config.validate().unwrap();

    let params = init_param_state(&config).unwrap();
    assert_eq!(params.len(), 21);
    assert_eq!(params.get("embedding").unwrap().shape, vec![256, 512]);
    assert_eq!(params.get("layers.0.attention.qkv").unwrap().shape, vec![3, 512, 8, 128]);
    let (flattened, keys) = params.tree_flatten_with_keys();
    assert_eq!(flattened.len(), keys.len());
    assert!(keys.windows(2).all(|pair| pair[0] <= pair[1]));
}

#[test]
fn model_and_train_step_keep_frontend_shapes_without_eager_gpu_math() {
    let config = Config::default();
    let params = init_param_state(&config).unwrap();
    let tokens = ArraySpec::new(vec![2, 128], DType::Uint8, config.act_ids.clone());
    let logits = model_apply(&config, &params, &tokens).unwrap();
    assert_eq!(logits.shape, vec![2, 128, 256]);
    assert_eq!(logits.dtype, DType::Bfloat16);

    let mut state = init_train_state(&config).unwrap();
    let batch = BTreeMap::from([
        ("observed_ids".to_owned(), tokens.clone()),
        ("target_ids".to_owned(), tokens),
    ]);
    let metrics = train_step(&config, &mut state, &batch).unwrap();
    assert_eq!(metrics["train_loss"].shape, Vec::<usize>::new());
    assert!(state.opt.values().all(|state| state.update_count == 1));
}

#[test]
fn adam_state_dataset_device_mapping_and_train_plan_preserve_contracts() {
    let config = Config::default();
    let param = ArraySpec::new(vec![4, 5], DType::Bfloat16, no_sharding());
    let mut adam = init_adam_state(&param);
    let mut param_mut = param.clone();
    adam_update(&config, &mut param_mut, &param, &mut adam).unwrap();
    assert_eq!(adam.update_count, 1);
    let bad = ArraySpec::new(vec![4, 6], DType::Bfloat16, no_sharding());
    assert_eq!(adam_update(&config, &mut param_mut, &bad, &mut adam).unwrap_err().kind, ErrorKind::ValueError);

    let mut dataset = get_dataset(&config, ode).unwrap();
    let batch = dataset.next().unwrap();
    assert_eq!(batch.observed_ids.len(), config.host_batch_size * config.seq_length);
    assert_eq!(batch.target_ids[0], batch.observed_ids[1]);
    let mut device = get_dataset_on_device(&config).unwrap();
    assert_eq!(device.next().unwrap().sharding.axes, vec![Some("fsdp".to_owned())]);
    assert_eq!(train_loop(&config).unwrap().batch_shape, vec![16, 128]);
}

#[test]
fn record_writer_returns_previous_metrics_and_validates_missing_model_inputs() {
    let mut writer = RecordWriter::default();
    assert!(writer.record(BTreeMap::from([("step".to_owned(), "0".to_owned())])).is_none());
    assert_eq!(writer.record(BTreeMap::from([("step".to_owned(), "1".to_owned())])).unwrap()["step"], "0");

    let config = Config::default();
    let tokens = ArraySpec::new(vec![1, 128], DType::Uint8, config.act_ids.clone());
    let mut params = init_param_state(&config).unwrap();
    params.get_mut("embedding").unwrap();
    params = jax::_src::training_cookbook::dot_dict::new();
    assert_eq!(model_apply(&config, &params, &tokens).unwrap_err().kind, ErrorKind::KeyError);
}
