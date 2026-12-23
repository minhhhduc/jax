//! Frontend contracts from `jax/docs/the-training-cookbook.py`.
//!
//! The model's attention/einsum/GELU and optimizer numerics remain provider
//! operations. This module keeps configuration, tree/state shapes, validation,
//! dataset batches, and training descriptors.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use super::dtypes::DType;

#[allow(non_upper_case_globals)]
pub const ode: &str = "We are the music makers\n    And we are the dreamers of dreams\nWandering by lone sea-breakers\n    And sitting by desolate streams;\nWorld-losers and world-forsakers\n    On whom the pale moon gleams\nYet we are the movers and shaker\n    Of the world for ever, it seems\n";

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ShardingSpec {
    pub axes: Vec<Option<String>>,
}

impl ShardingSpec {
    pub fn new<I, S>(axes: I) -> Self
    where
        I: IntoIterator<Item = Option<S>>,
        S: Into<String>,
    {
        Self { axes: axes.into_iter().map(|axis| axis.map(Into::into)).collect() }
    }

    pub fn axis_names(&self) -> BTreeSet<String> {
        self.axes.iter().filter_map(|axis| axis.clone()).collect()
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MeshContract {
    pub shape: Vec<usize>,
    pub axis_names: Vec<String>,
    pub explicit: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ArraySpec {
    pub shape: Vec<usize>,
    pub dtype: DType,
    pub sharding: ShardingSpec,
}

impl ArraySpec {
    pub fn new(shape: impl Into<Vec<usize>>, dtype: DType, sharding: ShardingSpec) -> Self {
        Self { shape: shape.into(), dtype, sharding }
    }

    pub fn scalar(dtype: DType) -> Self {
        Self::new(Vec::<usize>::new(), dtype, ShardingSpec::new(std::iter::empty::<Option<&str>>()))
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub mesh_axis_names: Vec<String>,
    pub mesh_shape: Vec<usize>,
    pub seq_length: usize,
    pub num_train_steps: usize,
    pub host_batch_size: usize,
    pub learning_rate: f64,
    pub beta_1: f64,
    pub beta_2: f64,
    pub eps: f64,
    pub eps_root: f64,
    pub param_seed: u64,
    pub num_layers: usize,
    pub embed_dim: usize,
    pub mlp_dim: usize,
    pub vocab_size: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub dtype: DType,
    pub embed: ShardingSpec,
    pub pos_embed: ShardingSpec,
    pub att_qkv: ShardingSpec,
    pub att_out: ShardingSpec,
    pub mlp_in: ShardingSpec,
    pub mlp_out: ShardingSpec,
    pub in_kernel: ShardingSpec,
    pub in_bias: ShardingSpec,
    pub out_kernel: ShardingSpec,
    pub out_bias: ShardingSpec,
    pub act_ids: ShardingSpec,
    pub act_seq: ShardingSpec,
    pub act_att: ShardingSpec,
    pub act_hidden: ShardingSpec,
    pub mesh: MeshContract,
}

fn spec(axes: impl IntoIterator<Item = Option<&'static str>>) -> ShardingSpec {
    ShardingSpec::new(axes)
}

impl Default for Config {
    fn default() -> Self {
        let mesh_axis_names = vec!["fsdp".to_owned()];
        let mesh_shape = vec![8];
        Self {
            mesh: MeshContract { shape: mesh_shape.clone(), axis_names: mesh_axis_names.clone(), explicit: true },
            mesh_axis_names,
            mesh_shape,
            seq_length: 128,
            num_train_steps: 10usize.pow(6),
            host_batch_size: 16,
            learning_rate: 1e-4,
            beta_1: 0.9,
            beta_2: 0.999,
            eps: 1e-8,
            eps_root: 0.0,
            param_seed: 12738,
            num_layers: 4,
            embed_dim: 512,
            mlp_dim: 512 * 4,
            vocab_size: 2usize.pow(8),
            num_heads: 8,
            head_dim: 128,
            dtype: DType::Bfloat16,
            embed: spec([None, None]),
            pos_embed: spec([None, None]),
            att_qkv: spec([None, Some("fsdp"), None, None]),
            att_out: spec([Some("fsdp"), None, None]),
            mlp_in: spec([Some("fsdp"), None]),
            mlp_out: spec([None, Some("fsdp")]),
            in_kernel: spec([None, None]),
            in_bias: spec([None]),
            out_kernel: spec([Some("fsdp"), None]),
            out_bias: spec([None]),
            act_ids: spec([Some("fsdp")]),
            act_seq: spec([Some("fsdp"), None, None]),
            act_att: spec([Some("fsdp"), None, None, None]),
            act_hidden: spec([Some("fsdp"), None, None]),
        }
    }
}

impl Config {
    pub fn validate(&self) -> Result<(), TrainingError> {
        if self.mesh_shape.is_empty() || self.mesh_shape.len() != self.mesh_axis_names.len() {
            return Err(TrainingError::value("mesh shape and axis names must have equal nonzero rank"));
        }
        if self.mesh_shape.iter().any(|size| *size == 0)
            || self.mesh_axis_names.iter().collect::<BTreeSet<_>>().len() != self.mesh_axis_names.len()
        {
            return Err(TrainingError::value("mesh dimensions must be positive with unique names"));
        }
        if self.seq_length == 0
            || self.host_batch_size == 0
            || self.num_layers == 0
            || self.embed_dim == 0
            || self.mlp_dim == 0
            || self.vocab_size == 0
            || self.num_heads == 0
            || self.head_dim == 0
        {
            return Err(TrainingError::value("training dimensions must be positive"));
        }
        if !(0.0..1.0).contains(&self.beta_1) || !(0.0..1.0).contains(&self.beta_2) {
            return Err(TrainingError::value("Adam beta values must be in [0, 1)"));
        }
        Ok(())
    }

    pub fn mesh(&self) -> &MeshContract {
        &self.mesh
    }
}

#[allow(non_camel_case_types)]
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct dot_dict {
    leaves: BTreeMap<String, ArraySpec>,
    pub update_count: usize,
}

impl dot_dict {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, key: impl Into<String>, value: ArraySpec) -> Option<ArraySpec> {
        self.leaves.insert(key.into(), value)
    }

    pub fn get(&self, key: &str) -> Option<&ArraySpec> {
        self.leaves.get(key)
    }

    pub fn get_mut(&mut self, key: &str) -> Option<&mut ArraySpec> {
        self.leaves.get_mut(key)
    }

    pub fn contains_key(&self, key: &str) -> bool {
        self.leaves.contains_key(key)
    }

    pub fn len(&self) -> usize {
        self.leaves.len()
    }

    pub fn is_empty(&self) -> bool {
        self.leaves.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = (&String, &ArraySpec)> {
        self.leaves.iter()
    }

    pub fn tree_flatten_with_keys(&self) -> (Vec<(String, ArraySpec)>, Vec<String>) {
        let keys = self.leaves.keys().cloned().collect::<Vec<_>>();
        let values = keys
            .iter()
            .filter_map(|key| self.leaves.get(key).cloned().map(|value| (key.clone(), value)))
            .collect();
        (values, keys)
    }

    pub fn tree_unflatten(keys: &[String], values: &[ArraySpec]) -> Result<Self, TrainingError> {
        if keys.len() != values.len() {
            return Err(TrainingError::value("dot_dict keys and values must have equal length"));
        }
        let mut result = Self::new();
        for (key, value) in keys.iter().zip(values) {
            result.insert(key.clone(), value.clone());
        }
        Ok(result)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ErrorKind {
    TypeError,
    ValueError,
    KeyError,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TrainingError {
    pub kind: ErrorKind,
    pub message: String,
}

impl TrainingError {
    fn value(message: impl Into<String>) -> Self {
        Self { kind: ErrorKind::ValueError, message: message.into() }
    }

    fn key(message: impl Into<String>) -> Self {
        Self { kind: ErrorKind::KeyError, message: message.into() }
    }
}

impl fmt::Display for TrainingError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for TrainingError {}

fn parameter(params: &mut dot_dict, name: impl Into<String>, shape: impl Into<Vec<usize>>, config: &Config, sharding: ShardingSpec) {
    params.insert(name, ArraySpec::new(shape, config.dtype, sharding));
}

pub fn init_param_state(config: &Config) -> Result<dot_dict, TrainingError> {
    config.validate()?;
    let mut params = dot_dict::new();
    parameter(&mut params, "pos_embed", [config.seq_length, config.embed_dim], config, config.pos_embed.clone());
    parameter(&mut params, "embedding", [config.vocab_size, config.embed_dim], config, config.embed.clone());
    parameter(&mut params, "linear_in.kernel", [1, config.embed_dim], config, config.in_kernel.clone());
    parameter(&mut params, "linear_in.bias", [config.embed_dim], config, config.in_bias.clone());
    parameter(&mut params, "linear_out.kernel", [config.embed_dim, config.vocab_size], config, config.out_kernel.clone());
    for layer in 0..config.num_layers {
        parameter(&mut params, format!("layers.{layer}.attention.qkv"), [3, config.embed_dim, config.num_heads, config.head_dim], config, config.att_qkv.clone());
        parameter(&mut params, format!("layers.{layer}.attention.out"), [config.num_heads, config.head_dim, config.embed_dim], config, config.att_out.clone());
        parameter(&mut params, format!("layers.{layer}.mlp.in_kernel"), [config.embed_dim, config.mlp_dim], config, config.mlp_in.clone());
        parameter(&mut params, format!("layers.{layer}.mlp.out_kernel"), [config.mlp_dim, config.embed_dim], config, config.mlp_out.clone());
    }
    Ok(params)
}

pub fn model_apply(config: &Config, params: &dot_dict, tokens: &ArraySpec) -> Result<ArraySpec, TrainingError> {
    config.validate()?;
    if tokens.shape.len() != 2 || tokens.shape[1] != config.seq_length {
        return Err(TrainingError::value("tokens must have shape [batch, config.seq_length]"));
    }
    if !matches!(tokens.dtype, DType::Uint8 | DType::Int32 | DType::Int64) {
        return Err(TrainingError { kind: ErrorKind::TypeError, message: "tokens must use an integer dtype".to_owned() });
    }
    for key in ["embedding", "pos_embed", "linear_out.kernel"] {
        if !params.contains_key(key) {
            return Err(TrainingError::key(format!("missing parameter: {key}")));
        }
    }
    for layer in 0..config.num_layers {
        for suffix in ["attention.qkv", "attention.out", "mlp.in_kernel", "mlp.out_kernel"] {
            let key = format!("layers.{layer}.{suffix}");
            if !params.contains_key(&key) {
                return Err(TrainingError::key(format!("missing parameter: {key}")));
            }
        }
    }
    Ok(ArraySpec::new(
        [tokens.shape[0], tokens.shape[1], config.vocab_size],
        config.dtype,
        config.act_seq.clone(),
    ))
}

pub fn init_adam_state(param: &ArraySpec) -> dot_dict {
    let mut state = dot_dict::new();
    state.insert("mu", ArraySpec::new(param.shape.clone(), param.dtype, param.sharding.clone()));
    state.insert("nu", ArraySpec::new(param.shape.clone(), param.dtype, param.sharding.clone()));
    state.insert("count", ArraySpec::scalar(DType::Int32));
    state
}

pub fn adam_update(
    config: &Config,
    param: &mut ArraySpec,
    grad: &ArraySpec,
    adam_state: &mut dot_dict,
) -> Result<(), TrainingError> {
    config.validate()?;
    if param.shape != grad.shape || param.dtype != grad.dtype {
        return Err(TrainingError::value("Adam gradient shape and dtype must match parameter"));
    }
    for key in ["mu", "nu", "count"] {
        if !adam_state.contains_key(key) {
            return Err(TrainingError::key(format!("missing Adam state: {key}")));
        }
    }
    adam_state.update_count = adam_state.update_count.saturating_add(1);
    Ok(())
}

#[derive(Clone, Debug, PartialEq)]
pub struct TrainState {
    pub params: dot_dict,
    pub opt: BTreeMap<String, dot_dict>,
}

pub fn init_train_state(config: &Config) -> Result<TrainState, TrainingError> {
    let params = init_param_state(config)?;
    let opt = params.iter().map(|(key, param)| (key.clone(), init_adam_state(param))).collect();
    Ok(TrainState { params, opt })
}

pub fn train_step(
    config: &Config,
    train_state: &mut TrainState,
    batch: &BTreeMap<String, ArraySpec>,
) -> Result<BTreeMap<String, ArraySpec>, TrainingError> {
    let observed = batch.get("observed_ids").ok_or_else(|| TrainingError::key("missing batch key: observed_ids"))?;
    let target = batch.get("target_ids").ok_or_else(|| TrainingError::key("missing batch key: target_ids"))?;
    if observed.shape != target.shape {
        return Err(TrainingError::value("observed_ids and target_ids must have equal shapes"));
    }
    let _logits = model_apply(config, &train_state.params, observed)?;
    let updates = train_state
        .params
        .iter()
        .map(|(key, param)| (key.clone(), param.clone()))
        .collect::<Vec<_>>();
    for (key, grad) in updates {
        let state = train_state.opt.get_mut(&key).ok_or_else(|| TrainingError::key(format!("missing optimizer state: {key}")))?;
        let param = train_state.params.get_mut(&key).expect("parameter was iterated");
        adam_update(config, param, &grad, state)?;
    }
    let mut metrics = BTreeMap::new();
    metrics.insert("train_loss".to_owned(), ArraySpec::scalar(DType::Float32));
    Ok(metrics)
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct RecordWriter {
    prev_metrics: Option<BTreeMap<String, String>>,
}

impl RecordWriter {
    pub fn record(&mut self, current: BTreeMap<String, String>) -> Option<BTreeMap<String, String>> {
        std::mem::replace(&mut self.prev_metrics, Some(current))
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DatasetBatch {
    pub observed_ids: Vec<u8>,
    pub target_ids: Vec<u8>,
    pub batch_size: usize,
    pub seq_length: usize,
}

#[derive(Clone, Debug)]
pub struct Dataset {
    batch: DatasetBatch,
}

impl Iterator for Dataset {
    type Item = DatasetBatch;

    fn next(&mut self) -> Option<Self::Item> {
        Some(self.batch.clone())
    }
}

pub fn get_dataset(config: &Config, single_batch: &str) -> Result<Dataset, TrainingError> {
    config.validate()?;
    if !single_batch.is_ascii() {
        return Err(TrainingError { kind: ErrorKind::TypeError, message: "single_batch must be ASCII".to_owned() });
    }
    let bytes = single_batch.as_bytes();
    if bytes.len() < config.seq_length + 1 {
        return Err(TrainingError::value("single_batch must contain seq_length + 1 bytes"));
    }
    let observed = bytes[..config.seq_length].to_vec();
    let target = bytes[1..=config.seq_length].to_vec();
    Ok(Dataset {
        batch: DatasetBatch {
            observed_ids: observed.repeat(config.host_batch_size),
            target_ids: target.repeat(config.host_batch_size),
            batch_size: config.host_batch_size,
            seq_length: config.seq_length,
        },
    })
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DeviceBatch {
    pub batch: DatasetBatch,
    pub sharding: ShardingSpec,
}

#[derive(Clone, Debug)]
pub struct DeviceDataset {
    dataset: Dataset,
    sharding: ShardingSpec,
}

impl Iterator for DeviceDataset {
    type Item = DeviceBatch;

    fn next(&mut self) -> Option<Self::Item> {
        self.dataset.next().map(|batch| DeviceBatch { batch, sharding: self.sharding.clone() })
    }
}

pub fn get_dataset_on_device(config: &Config) -> Result<DeviceDataset, TrainingError> {
    Ok(DeviceDataset { dataset: get_dataset(config, ode)?, sharding: ShardingSpec::new(config.mesh_axis_names.iter().map(|axis| Some(axis.clone()))) })
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TrainingPlan {
    pub num_train_steps: usize,
    pub mesh: MeshContract,
    pub batch_shape: Vec<usize>,
}

pub fn train_loop(config: &Config) -> Result<TrainingPlan, TrainingError> {
    config.validate()?;
    Ok(TrainingPlan {
        num_train_steps: config.num_train_steps,
        mesh: config.mesh.clone(),
        batch_shape: vec![config.host_batch_size, config.seq_length],
    })
}
