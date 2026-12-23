//! Front-end contracts for `jax/example_libraries/optimizers.py`.

use std::fmt;
use std::sync::Arc;

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

fn source_error(class: SourceErrorClass, message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(class, message))
}

fn type_error(message: impl Into<String>) -> CoreIrError {
    source_error(SourceErrorClass::TypeError, message)
}

/// A Rust representation of a source `Schedule` callable.
#[derive(Clone)]
pub struct Schedule(Arc<dyn Fn(usize) -> f64 + Send + Sync>);

impl Schedule {
    /// Build a schedule from the source callable contract.
    pub fn from_fn<F>(schedule: F) -> Self
    where
        F: Fn(usize) -> f64 + Send + Sync + 'static,
    {
        Self(Arc::new(schedule))
    }

    pub fn at(&self, step: usize) -> f64 {
        (self.0)(step)
    }
}

impl fmt::Debug for Schedule {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("Schedule(..)")
    }
}

/// Scalar-or-callable input accepted by `make_schedule` and optimizer builders.
#[derive(Clone, Debug)]
pub enum ScheduleInput {
    Scalar(f64),
    Schedule(Schedule),
}

impl From<f64> for ScheduleInput {
    fn from(value: f64) -> Self {
        Self::Scalar(value)
    }
}

impl From<Schedule> for ScheduleInput {
    fn from(value: Schedule) -> Self {
        Self::Schedule(value)
    }
}

/// The flattened state used by the Rust equivalent of the source optimizer decorator.
#[derive(Clone, Debug, PartialEq)]
pub struct PackedLeafState {
    pub params: Vec<f64>,
    pub slots: Vec<Vec<f64>>,
}

/// A source-compatible optimizer state for a sequence of parameter leaves.
#[derive(Clone, Debug, PartialEq)]
pub struct OptimizerState {
    pub packed_state: Vec<PackedLeafState>,
    pub tree_def: Vec<usize>,
    pub subtree_defs: Vec<Vec<usize>>,
}

/// Marks the boundary between an outer parameter tree and an inner optimizer state.
#[derive(Clone, Debug, PartialEq)]
pub struct JoinPoint {
    pub subtree: PackedLeafState,
}

#[derive(Clone, Copy, Debug)]
enum OptimizerKind {
    Sgd,
    Momentum { mass: f64 },
    Nesterov { mass: f64 },
    Adagrad { momentum: f64 },
    RmsProp { gamma: f64, eps: f64 },
    RmsPropMomentum { gamma: f64, eps: f64, momentum: f64 },
    Adam { b1: f64, b2: f64, eps: f64 },
    Adamax { b1: f64, b2: f64, eps: f64 },
    Sm3 { momentum: f64 },
}

/// The Rust equivalent of the source `(init_fn, update_fn, params_fn)` triple.
#[derive(Clone, Debug)]
pub struct Optimizer {
    kind: OptimizerKind,
    schedule: Schedule,
}

impl Optimizer {
    fn new(kind: OptimizerKind, schedule: Schedule) -> Self {
        Self { kind, schedule }
    }

    fn slot_count(&self) -> usize {
        match self.kind {
            OptimizerKind::Sgd => 0,
            OptimizerKind::Momentum { .. } | OptimizerKind::Nesterov { .. } => 1,
            OptimizerKind::Adagrad { .. }
            | OptimizerKind::RmsPropMomentum { .. }
            | OptimizerKind::Adam { .. }
            | OptimizerKind::Adamax { .. }
            | OptimizerKind::Sm3 { .. } => 2,
            OptimizerKind::RmsProp { .. } => 1,
        }
    }

    pub fn name(&self) -> &'static str {
        match self.kind {
            OptimizerKind::Sgd => "sgd",
            OptimizerKind::Momentum { .. } => "momentum",
            OptimizerKind::Nesterov { .. } => "nesterov",
            OptimizerKind::Adagrad { .. } => "adagrad",
            OptimizerKind::RmsProp { .. } => "rmsprop",
            OptimizerKind::RmsPropMomentum { .. } => "rmsprop_momentum",
            OptimizerKind::Adam { .. } => "adam",
            OptimizerKind::Adamax { .. } => "adamax",
            OptimizerKind::Sm3 { .. } => "sm3",
        }
    }

    pub fn slot_count_for_contract(&self) -> usize {
        self.slot_count()
    }

    pub fn schedule_for_contract(&self) -> Schedule {
        self.schedule.clone()
    }

    /// Source `tree_init`: initialize one optimizer state for each parameter leaf.
    pub fn init_fn(&self, params: &[Vec<f64>]) -> OptimizerState {
        let slot_count = self.slot_count();
        let packed_state = params
            .iter()
            .map(|params| PackedLeafState {
                params: params.clone(),
                slots: (0..slot_count).map(|_| vec![0.0; params.len()]).collect(),
            })
            .collect::<Vec<_>>();
        let tree_def = params.iter().map(Vec::len).collect::<Vec<_>>();
        let subtree_defs = packed_state
            .iter()
            .map(|state| state.slots.iter().map(Vec::len).collect())
            .collect();
        OptimizerState {
            packed_state,
            tree_def,
            subtree_defs,
        }
    }

    /// Source `tree_update`, including parameter-tree and leaf-shape validation.
    pub fn update_fn(
        &self,
        step: usize,
        gradients: &[Vec<f64>],
        state: &OptimizerState,
    ) -> Result<OptimizerState, CoreIrError> {
        if gradients.len() != state.packed_state.len()
            || gradients
                .iter()
                .zip(&state.packed_state)
                .any(|(gradient, state)| gradient.len() != state.params.len())
        {
            return Err(type_error(
                "optimizer update function was passed a gradient tree that did not match the parameter tree structure with which it was initialized",
            ));
        }
        let rate = self.schedule.at(step);
        let mut next = state.clone();
        for (gradient, leaf) in gradients.iter().zip(&mut next.packed_state) {
            for (index, &g) in gradient.iter().enumerate() {
                let p = &mut leaf.params[index];
                match self.kind {
                    OptimizerKind::Sgd => *p -= rate * g,
                    OptimizerKind::Momentum { mass } => {
                        leaf.slots[0][index] = mass * leaf.slots[0][index] + g;
                        *p -= rate * leaf.slots[0][index];
                    }
                    OptimizerKind::Nesterov { mass } => {
                        leaf.slots[0][index] = mass * leaf.slots[0][index] + g;
                        *p -= rate * (mass * leaf.slots[0][index] + g);
                    }
                    OptimizerKind::Adagrad { momentum } => {
                        leaf.slots[0][index] += g * g;
                        let inverse = if leaf.slots[0][index] > 0.0 {
                            1.0 / leaf.slots[0][index].sqrt()
                        } else {
                            0.0
                        };
                        leaf.slots[1][index] =
                            (1.0 - momentum) * g * inverse + momentum * leaf.slots[1][index];
                        *p -= rate * leaf.slots[1][index];
                    }
                    OptimizerKind::RmsProp { gamma, eps } => {
                        leaf.slots[0][index] = gamma * leaf.slots[0][index] + (1.0 - gamma) * g * g;
                        *p -= rate * g / (leaf.slots[0][index] + eps).sqrt();
                    }
                    OptimizerKind::RmsPropMomentum {
                        gamma,
                        eps,
                        momentum,
                    } => {
                        leaf.slots[0][index] = gamma * leaf.slots[0][index] + (1.0 - gamma) * g * g;
                        leaf.slots[1][index] = momentum * leaf.slots[1][index]
                            + rate * g / (leaf.slots[0][index] + eps).sqrt();
                        *p -= leaf.slots[1][index];
                    }
                    OptimizerKind::Adam { b1, b2, eps } => {
                        leaf.slots[0][index] = (1.0 - b1) * g + b1 * leaf.slots[0][index];
                        leaf.slots[1][index] = (1.0 - b2) * g * g + b2 * leaf.slots[1][index];
                        let mhat = leaf.slots[0][index] / (1.0 - b1.powi((step + 1) as i32));
                        let vhat = leaf.slots[1][index] / (1.0 - b2.powi((step + 1) as i32));
                        *p -= rate * mhat / (vhat.sqrt() + eps);
                    }
                    OptimizerKind::Adamax { b1, b2, eps } => {
                        leaf.slots[0][index] = (1.0 - b1) * g + b1 * leaf.slots[0][index];
                        leaf.slots[1][index] = (b2 * leaf.slots[1][index]).max(g.abs());
                        *p -= rate * leaf.slots[0][index]
                            / (1.0 - b1.powi((step + 1) as i32))
                            / (leaf.slots[1][index] + eps);
                    }
                    OptimizerKind::Sm3 { momentum } => {
                        leaf.slots[0][index] = leaf.slots[0][index].max(g * g);
                        let inverse = if leaf.slots[0][index] > 0.0 {
                            1.0 / leaf.slots[0][index].sqrt()
                        } else {
                            0.0
                        };
                        leaf.slots[1][index] =
                            (1.0 - momentum) * g * inverse + momentum * leaf.slots[1][index];
                        *p -= rate * leaf.slots[1][index];
                    }
                }
            }
        }
        Ok(next)
    }

    /// Source `tree_get_params`.
    pub fn params_fn(&self, state: &OptimizerState) -> Vec<Vec<f64>> {
        state
            .packed_state
            .iter()
            .map(|leaf| leaf.params.clone())
            .collect()
    }

    pub fn init(&self, params: &[Vec<f64>]) -> OptimizerState {
        self.init_fn(params)
    }

    pub fn update(
        &self,
        step: usize,
        gradients: &[Vec<f64>],
        state: &OptimizerState,
    ) -> Result<OptimizerState, CoreIrError> {
        self.update_fn(step, gradients, state)
    }

    pub fn params(&self, state: &OptimizerState) -> Vec<Vec<f64>> {
        self.params_fn(state)
    }
}

/// Rust equivalent of the source decorator: constructors already return a tree optimizer.
pub fn optimizer(opt: Optimizer) -> Optimizer {
    opt
}

pub fn make_schedule<T: Into<ScheduleInput>>(input: T) -> Result<Schedule, CoreIrError> {
    match input.into() {
        ScheduleInput::Scalar(value) => Ok(constant(value)),
        ScheduleInput::Schedule(schedule) => Ok(schedule),
    }
}

pub fn constant(step_size: f64) -> Schedule {
    Schedule(Arc::new(move |_| step_size))
}

pub fn exponential_decay(step_size: f64, decay_steps: f64, decay_rate: f64) -> Schedule {
    Schedule(Arc::new(move |step| {
        step_size * decay_rate.powf(step as f64 / decay_steps)
    }))
}

pub fn inverse_time_decay(
    step_size: f64,
    decay_steps: f64,
    decay_rate: f64,
    staircase: bool,
) -> Schedule {
    Schedule(Arc::new(move |step| {
        let step = step as f64;
        let step = if staircase {
            (step / decay_steps).floor()
        } else {
            step / decay_steps
        };
        step_size / (1.0 + decay_rate * step)
    }))
}

pub fn polynomial_decay(
    step_size: f64,
    decay_steps: f64,
    final_step_size: f64,
    power: f64,
) -> Schedule {
    Schedule(Arc::new(move |step| {
        let step = (step as f64).min(decay_steps);
        let multiplier = (1.0 - step / decay_steps).powf(power);
        multiplier * (step_size - final_step_size) + final_step_size
    }))
}

pub fn piecewise_constant(boundaries: &[usize], values: &[f64]) -> Result<Schedule, CoreIrError> {
    if boundaries.len() + 1 != values.len() {
        return Err(source_error(
            SourceErrorClass::ValueError,
            "boundaries length must be one shorter than values length",
        ));
    }
    let boundaries = boundaries.to_vec();
    let values = values.to_vec();
    Ok(Schedule(Arc::new(move |step| {
        let index = boundaries
            .iter()
            .filter(|&&boundary| step > boundary)
            .count();
        values[index]
    })))
}

pub fn sgd<T: Into<ScheduleInput>>(step_size: T) -> Result<Optimizer, CoreIrError> {
    Ok(optimizer(Optimizer::new(
        OptimizerKind::Sgd,
        make_schedule(step_size)?,
    )))
}

pub fn momentum<T: Into<ScheduleInput>>(step_size: T, mass: f64) -> Result<Optimizer, CoreIrError> {
    Ok(optimizer(Optimizer::new(
        OptimizerKind::Momentum { mass },
        make_schedule(step_size)?,
    )))
}

pub fn nesterov<T: Into<ScheduleInput>>(step_size: T, mass: f64) -> Result<Optimizer, CoreIrError> {
    Ok(optimizer(Optimizer::new(
        OptimizerKind::Nesterov { mass },
        make_schedule(step_size)?,
    )))
}

pub fn adagrad<T: Into<ScheduleInput>>(
    step_size: T,
    momentum: f64,
) -> Result<Optimizer, CoreIrError> {
    Ok(optimizer(Optimizer::new(
        OptimizerKind::Adagrad { momentum },
        make_schedule(step_size)?,
    )))
}

pub fn adagrad_default<T: Into<ScheduleInput>>(step_size: T) -> Result<Optimizer, CoreIrError> {
    adagrad(step_size, 0.9)
}

pub fn rmsprop<T: Into<ScheduleInput>>(
    step_size: T,
    gamma: f64,
    eps: f64,
) -> Result<Optimizer, CoreIrError> {
    Ok(optimizer(Optimizer::new(
        OptimizerKind::RmsProp { gamma, eps },
        make_schedule(step_size)?,
    )))
}

pub fn rmsprop_default<T: Into<ScheduleInput>>(step_size: T) -> Result<Optimizer, CoreIrError> {
    rmsprop(step_size, 0.9, 1e-8)
}

pub fn rmsprop_momentum<T: Into<ScheduleInput>>(
    step_size: T,
    gamma: f64,
    eps: f64,
    momentum: f64,
) -> Result<Optimizer, CoreIrError> {
    Ok(optimizer(Optimizer::new(
        OptimizerKind::RmsPropMomentum {
            gamma,
            eps,
            momentum,
        },
        make_schedule(step_size)?,
    )))
}

pub fn rmsprop_momentum_default<T: Into<ScheduleInput>>(
    step_size: T,
) -> Result<Optimizer, CoreIrError> {
    rmsprop_momentum(step_size, 0.9, 1e-8, 0.9)
}

pub fn adam<T: Into<ScheduleInput>>(
    step_size: T,
    b1: f64,
    b2: f64,
    eps: f64,
) -> Result<Optimizer, CoreIrError> {
    Ok(optimizer(Optimizer::new(
        OptimizerKind::Adam { b1, b2, eps },
        make_schedule(step_size)?,
    )))
}

pub fn adam_default<T: Into<ScheduleInput>>(step_size: T) -> Result<Optimizer, CoreIrError> {
    adam(step_size, 0.9, 0.999, 1e-8)
}

pub fn adamax<T: Into<ScheduleInput>>(
    step_size: T,
    b1: f64,
    b2: f64,
    eps: f64,
) -> Result<Optimizer, CoreIrError> {
    Ok(optimizer(Optimizer::new(
        OptimizerKind::Adamax { b1, b2, eps },
        make_schedule(step_size)?,
    )))
}

pub fn adamax_default<T: Into<ScheduleInput>>(step_size: T) -> Result<Optimizer, CoreIrError> {
    adamax(step_size, 0.9, 0.999, 1e-8)
}

pub fn sm3<T: Into<ScheduleInput>>(step_size: T, momentum: f64) -> Result<Optimizer, CoreIrError> {
    Ok(optimizer(Optimizer::new(
        OptimizerKind::Sm3 { momentum },
        make_schedule(step_size)?,
    )))
}

pub fn sm3_default<T: Into<ScheduleInput>>(step_size: T) -> Result<Optimizer, CoreIrError> {
    sm3(step_size, 0.9)
}

pub fn unpack_optimizer_state(opt_state: &OptimizerState) -> Vec<JoinPoint> {
    opt_state
        .packed_state
        .iter()
        .cloned()
        .map(|subtree| JoinPoint { subtree })
        .collect()
}

pub fn pack_optimizer_state(marked_rusttree: &[JoinPoint]) -> OptimizerState {
    let packed_state = marked_rusttree
        .iter()
        .map(|join_point| join_point.subtree.clone())
        .collect::<Vec<_>>();
    OptimizerState {
        tree_def: packed_state
            .iter()
            .map(|state| state.params.len())
            .collect(),
        subtree_defs: packed_state
            .iter()
            .map(|state| state.slots.iter().map(Vec::len).collect())
            .collect(),
        packed_state,
    }
}

/// Simple gradient descent optimizer state.
#[derive(Clone, Debug)]
pub struct SgdState {
    pub params: Vec<f64>,
}

/// Apply one SGD step: `params -= step_size * grads`.
pub fn sgd_update(state: &mut SgdState, grads: &[f64], step_size: f64) {
    for (p, &g) in state.params.iter_mut().zip(grads.iter()) {
        *p -= step_size * g;
    }
}

/// Adam optimizer state mirroring `jax.example_libraries.optimizers.adam`.
#[derive(Clone, Debug)]
pub struct AdamState {
    pub params: Vec<f64>,
    pub m: Vec<f64>,
    pub v: Vec<f64>,
    pub step: usize,
}

impl AdamState {
    /// Initialize zeroed first and second moment buffers for `params`.
    pub fn init(params: Vec<f64>) -> Self {
        let n = params.len();
        Self {
            params,
            m: vec![0.0; n],
            v: vec![0.0; n],
            step: 0,
        }
    }

    /// Apply one bias-corrected Adam update step.
    pub fn update(&mut self, grads: &[f64], step_size: f64, b1: f64, b2: f64, eps: f64) {
        self.step += 1;
        let t = self.step as i32;
        let bc1 = 1.0 - b1.powi(t);
        let bc2 = 1.0 - b2.powi(t);
        for i in 0..self.params.len() {
            let g = grads[i];
            self.m[i] = (1.0 - b1) * g + b1 * self.m[i];
            self.v[i] = (1.0 - b2) * g * g + b2 * self.v[i];
            let mhat = self.m[i] / bc1;
            let vhat = self.v[i] / bc2;
            self.params[i] -= step_size * mhat / (vhat.sqrt() + eps);
        }
    }
}

/// RMSProp optimizer state.
#[derive(Clone, Debug)]
pub struct RmsPropState {
    pub params: Vec<f64>,
    pub avg_sq_grad: Vec<f64>,
}

impl RmsPropState {
    /// Initialize zeroed squared-gradient accumulator for `params`.
    pub fn init(params: Vec<f64>) -> Self {
        let n = params.len();
        Self {
            params,
            avg_sq_grad: vec![0.0; n],
        }
    }

    /// Apply one RMSProp update step.
    pub fn update(&mut self, grads: &[f64], step_size: f64, gamma: f64, eps: f64) {
        for i in 0..self.params.len() {
            let g = grads[i];
            self.avg_sq_grad[i] = gamma * self.avg_sq_grad[i] + (1.0 - gamma) * g * g;
            self.params[i] -= step_size * g / (self.avg_sq_grad[i] + eps).sqrt();
        }
    }
}

/// Compute the Euclidean (L2) norm of a gradient vector.
pub fn l2_norm(grads: &[f64]) -> f64 {
    grads.iter().map(|&g| g * g).sum::<f64>().sqrt()
}

/// Clip gradients by global L2 norm (`optimizers.clip_grads`).
pub fn clip_grads(grads: &[f64], max_norm: f64) -> Vec<f64> {
    let norm = l2_norm(grads);
    if norm <= max_norm || norm == 0.0 {
        grads.to_vec()
    } else {
        let scale = max_norm / norm;
        grads.iter().map(|&g| g * scale).collect()
    }
}

/// Momentum SGD optimizer state (`optimizers.momentum`).
#[derive(Clone, Debug)]
pub struct MomentumState {
    pub params: Vec<f64>,
    pub velocity: Vec<f64>,
}

impl MomentumState {
    pub fn init(params: Vec<f64>) -> Self {
        let n = params.len();
        Self {
            params,
            velocity: vec![0.0; n],
        }
    }

    pub fn update(&mut self, grads: &[f64], step_size: f64, mass: f64) {
        for i in 0..self.params.len() {
            self.velocity[i] = mass * self.velocity[i] + grads[i];
            self.params[i] -= step_size * self.velocity[i];
        }
    }
}

/// Adagrad optimizer state (`optimizers.adagrad`).
#[derive(Clone, Debug)]
pub struct AdagradState {
    pub params: Vec<f64>,
    pub g_sq: Vec<f64>,
    pub momentum_state: Vec<f64>,
}

impl AdagradState {
    pub fn init(params: Vec<f64>) -> Self {
        let n = params.len();
        Self {
            params,
            g_sq: vec![0.0; n],
            momentum_state: vec![0.0; n],
        }
    }

    pub fn update(&mut self, grads: &[f64], step_size: f64, momentum: f64) {
        for i in 0..self.params.len() {
            let g = grads[i];
            self.g_sq[i] += g * g;
            let inverse = if self.g_sq[i] > 0.0 {
                1.0 / self.g_sq[i].sqrt()
            } else {
                0.0
            };
            self.momentum_state[i] =
                (1.0 - momentum) * g * inverse + momentum * self.momentum_state[i];
            self.params[i] -= step_size * self.momentum_state[i];
        }
    }
}

/// Cosine decay learning-rate schedule clamped at `decay_steps`.
pub fn cosine_decay(step_size: f64, decay_steps: f64, alpha: f64, step: f64) -> f64 {
    let clamped = step.clamp(0.0, decay_steps);
    let cos_val = 0.5 * (1.0 + (std::f64::consts::PI * clamped / decay_steps).cos());
    let decayed = (1.0 - alpha) * cos_val + alpha;
    step_size * decayed
}
