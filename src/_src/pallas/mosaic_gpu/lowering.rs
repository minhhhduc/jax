//! Port of `jax/_src/pallas/mosaic_gpu/lowering.py` (pure frontend types,
//! resource accounting/estimation, scope/axis helpers, and indexer merging).

use std::any::Any;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::sync::Arc;

use indexmap::IndexMap;
use num_bigint::BigInt;

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::dtypes::{DType, itemsize_bits};
use crate::_src::indexing::{DimValue, Slice};
use crate::_src::pallas::mosaic_gpu::core::{
    BarrierType, ClusterBarrierType, MemorySpace, SMEM_ALIGNMENT,
};
use crate::_src::state::indexing::{DimIndexer, IndexerValue, NDIndexer};
use crate::experimental::mosaic::gpu::core as mgpu_core;
use crate::experimental::mosaic::gpu::profiler::ProfilerSpec;
use crate::experimental::mosaic::gpu::tcgen05::TMEMLayout;

/// Source `SMEM = gpu_core.SMEM`.
pub const SMEM: MemorySpace = MemorySpace::Smem;

/// Upstream `WARPGROUP_SIZE = 128`.
pub const WARPGROUP_SIZE: usize = 128;

/// Source `CollectiveAxesType = Sequence[Hashable]`.
pub type CollectiveAxesType = Vec<String>;

/// Source `LoweringError`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LoweringError(pub String);

impl fmt::Display for LoweringError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for LoweringError {}

/// Source `LoweringResult` descriptor (excluding the native `ir.Module`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LoweringResult {
    pub module_name: String,
    pub grid: Vec<usize>,
    pub block: Vec<usize>,
    pub new_out_shapes: Vec<mgpu_core::KernelArgument>,
    pub profiler_spec: Option<ProfilerSpec>,
    pub gmem_scratch_shapes: Vec<mgpu_core::KernelArgument>,
    pub use_barrier_semaphore: bool,
}

/// Source `AnyBarrier = mgpu.Barrier | mgpu.ClusterBarrier`.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub enum AnyBarrier {
    Barrier(mgpu_core::Barrier),
    ClusterBarrier(mgpu_core::ClusterBarrier),
}

/// Source `_AxisNames`.
#[derive(Clone, Debug, Default, Eq, Hash, PartialEq)]
pub struct AxisNames {
    pub grid: Vec<String>,
    pub cluster: Vec<String>,
    pub wg: Option<String>,
}

impl AxisNames {
    /// Source `__iter__`: yields `grid`, then `cluster`, then `wg` if present.
    pub fn iter(&self) -> impl Iterator<Item = &str> {
        self.grid
            .iter()
            .chain(&self.cluster)
            .chain(self.wg.iter())
            .map(String::as_str)
    }

    pub fn all_names(&self) -> Vec<String> {
        self.iter().map(str::to_owned).collect()
    }

    /// Source `_AxisNames.reverse`.
    pub fn reverse(&self) -> Self {
        let mut grid = self.grid.clone();
        grid.reverse();
        let mut cluster = self.cluster.clone();
        cluster.reverse();
        Self {
            grid,
            cluster,
            wg: self.wg.clone(),
        }
    }
}

/// Cluster GPU dimension returned by [`resolve_cluster_axis`] (`gpu.Dimension`).
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[repr(u8)]
pub enum ClusterDimension {
    X = 0,
    Y = 1,
    Z = 2,
}

impl ClusterDimension {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::X => "x",
            Self::Y => "y",
            Self::Z => "z",
        }
    }
}

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn runtime_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::RuntimeError, message))
}

fn lookup_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::KeyError, message))
}

fn not_implemented(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::NotImplementedError,
        message,
    ))
}

/// Source `_resolve_cluster_axis`.
pub fn resolve_cluster_axis(
    axis_names: Option<&AxisNames>,
    axis_name: &str,
) -> Result<ClusterDimension, CoreIrError> {
    let Some(axis_names) = axis_names else {
        return Err(lookup_error(
            "No axis names are available. Make sure you are using `pl.core_map` with a `plgpu.Mesh`.",
        ));
    };
    let Some(index) = axis_names.cluster.iter().position(|name| name == axis_name) else {
        return Err(lookup_error(format!(
            "Unknown cluster axis {axis_name}, available axes: {:?}",
            axis_names.cluster
        )));
    };
    match index {
        0 => Ok(ClusterDimension::X),
        1 => Ok(ClusterDimension::Y),
        2 => Ok(ClusterDimension::Z),
        other => Err(value_error(format!(
            "Cluster dimension index out of range [0, 3): {other}"
        ))),
    }
}

/// Source `_is_block_local_scope`.
pub fn is_block_local_scope(collective_axes: &[String], axis_names: &AxisNames) -> bool {
    match &axis_names.wg {
        None => collective_axes.is_empty(),
        Some(wg) => collective_axes.len() == 1 && collective_axes[0] == *wg,
    }
}

/// Source `_is_global_scope`.
pub fn is_global_scope(collective_axes: &[String], axis_names: &AxisNames) -> bool {
    let actual: BTreeSet<&str> = collective_axes.iter().map(String::as_str).collect();
    let expected: BTreeSet<&str> = axis_names.iter().collect();
    actual == expected
}

/// Source `_compute_name_stack_updates`.
pub fn compute_name_stack_updates(
    old_name_stack: &[String],
    new_name_stack: &[String],
) -> (Vec<String>, Vec<String>) {
    let common_prefix_idx = old_name_stack
        .iter()
        .zip(new_name_stack)
        .take_while(|(old, new)| old == new)
        .count();
    (
        old_name_stack[common_prefix_idx..].to_vec(),
        new_name_stack[common_prefix_idx..].to_vec(),
    )
}

/// Source `_get_cluster_barrier`.
pub fn get_cluster_barrier(
    barrier_type: &ClusterBarrierType,
    shape: &[usize],
    axis_names: &AxisNames,
) -> Result<mgpu_core::ClusterBarrier, CoreIrError> {
    let num_barriers = shape
        .iter()
        .try_fold(1usize, |prod, &d| prod.checked_mul(d))
        .ok_or_else(resource_overflow)?;
    let mut collective_dims = Vec::with_capacity(barrier_type.collective_axes.len());
    for group in &barrier_type.collective_axes {
        if group.len() == 1 {
            let dim = resolve_cluster_axis(Some(axis_names), &group[0])?;
            collective_dims.push(mgpu_core::CollectiveDim::Dim(dim.as_str().to_owned()));
        } else {
            let mut dims = Vec::with_capacity(group.len());
            for axis in group {
                let dim = resolve_cluster_axis(Some(axis_names), axis)?;
                dims.push(dim.as_str().to_owned());
            }
            collective_dims.push(mgpu_core::CollectiveDim::Dims(dims));
        }
    }
    Ok(mgpu_core::ClusterBarrier {
        collective_dims,
        arrival_count: barrier_type.num_arrivals,
        num_barriers,
        orders_tensor_core: barrier_type.orders_tensor_core,
        leader_tracked: barrier_type.leader_tracked,
    })
}

/// Upstream `mgpu.LoweringSemantics` subset.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum LoweringSemantics {
    Lane,
    Warpgroup,
}

/// Upstream `ResourceEstimatorContext` metadata (2-field compatible form).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ResourceEstimatorContext {
    pub reduction_scratch_bytes: usize,
    pub lowering_semantics: LoweringSemantics,
}

impl ResourceEstimatorContext {
    pub fn arrival_multiplier(&self) -> usize {
        match self.lowering_semantics {
            LoweringSemantics::Lane => WARPGROUP_SIZE,
            LoweringSemantics::Warpgroup => 1,
        }
    }

    pub fn with_axis_names(&self, axis_names: AxisNames) -> ResourceEstimatorEnv {
        ResourceEstimatorEnv {
            reduction_scratch_bytes: self.reduction_scratch_bytes,
            axis_names,
            lowering_semantics: self.lowering_semantics,
        }
    }
}

/// Full source `ResourceEstimatorContext` including `axis_names`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ResourceEstimatorEnv {
    pub reduction_scratch_bytes: usize,
    pub axis_names: AxisNames,
    pub lowering_semantics: LoweringSemantics,
}

impl ResourceEstimatorEnv {
    pub fn arrival_multiplier(&self) -> usize {
        match self.lowering_semantics {
            LoweringSemantics::Lane => WARPGROUP_SIZE,
            LoweringSemantics::Warpgroup => 1,
        }
    }
}

fn align_resource(value: usize, alignment: usize) -> Result<usize, CoreIrError> {
    let remainder = value % alignment;
    if remainder == 0 {
        return Ok(value);
    }
    value.checked_add(alignment - remainder).ok_or_else(|| {
        CoreIrError::Source(SourceError::new(
            SourceErrorClass::OverflowError,
            "resource size exceeds usize",
        ))
    })
}

/// Source `Resources` descriptor used before native GPU lowering.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Resources {
    pub smem_scratch_bytes: usize,
    pub tmem_scratch_cols: usize,
    pub tmem_collective_scratch_cols: usize,
    pub barrier_counts: IndexMap<AnyBarrier, usize>,
    pub scoped_gmem_semaphores: BTreeMap<CollectiveAxesType, usize>,
    pub use_barrier_semaphore: bool,
}

impl Resources {
    pub fn new(
        smem_scratch_bytes: usize,
        tmem_scratch_cols: usize,
        tmem_collective_scratch_cols: usize,
    ) -> Result<Self, CoreIrError> {
        Ok(Self {
            smem_scratch_bytes: align_resource(smem_scratch_bytes, SMEM_ALIGNMENT)?,
            tmem_scratch_cols: align_resource(tmem_scratch_cols, 8)?,
            tmem_collective_scratch_cols: align_resource(tmem_collective_scratch_cols, 8)?,
            ..Self::default()
        })
    }

    pub fn with_barrier(barrier: AnyBarrier) -> Self {
        let mut barrier_counts = IndexMap::new();
        barrier_counts.insert(barrier, 1);
        Self {
            barrier_counts,
            ..Self::default()
        }
    }

    pub fn with_gmem_semaphores(scope: CollectiveAxesType, count: usize) -> Self {
        let mut scoped_gmem_semaphores = BTreeMap::new();
        scoped_gmem_semaphores.insert(scope, count);
        Self {
            scoped_gmem_semaphores,
            ..Self::default()
        }
    }

    /// Source `Resources.barriers`: expands `barrier_counts` by multiplicity.
    pub fn barriers(&self) -> Vec<AnyBarrier> {
        let mut out = Vec::new();
        for (barrier, &count) in &self.barrier_counts {
            for _ in 0..count {
                out.push(barrier.clone());
            }
        }
        out
    }

    /// Source `Resources.__add__` for the resource fields crossing the boundary.
    pub fn add(&self, other: &Self) -> Result<Self, CoreIrError> {
        let mut out = Self::new(
            self.smem_scratch_bytes
                .checked_add(other.smem_scratch_bytes)
                .ok_or_else(resource_overflow)?,
            self.tmem_scratch_cols
                .checked_add(other.tmem_scratch_cols)
                .ok_or_else(resource_overflow)?,
            self.tmem_collective_scratch_cols
                .checked_add(other.tmem_collective_scratch_cols)
                .ok_or_else(resource_overflow)?,
        )?;
        out.barrier_counts = self.barrier_counts.clone();
        for (barrier, &count) in &other.barrier_counts {
            let entry = out.barrier_counts.entry(barrier.clone()).or_insert(0);
            *entry = entry.checked_add(count).ok_or_else(resource_overflow)?;
        }
        out.scoped_gmem_semaphores = self.scoped_gmem_semaphores.clone();
        for (scope, &count) in &other.scoped_gmem_semaphores {
            let entry = out
                .scoped_gmem_semaphores
                .entry(scope.clone())
                .or_insert(0);
            *entry = entry.checked_add(count).ok_or_else(resource_overflow)?;
        }
        out.use_barrier_semaphore = self.use_barrier_semaphore || other.use_barrier_semaphore;
        Ok(out)
    }

    /// Source `Resources.or_`: combines mutually exclusive / sequential scopes.
    pub fn or_(&self, other: &Self, axis_names: &AxisNames) -> Result<Self, CoreIrError> {
        let mut out = Self::new(
            self.smem_scratch_bytes.max(other.smem_scratch_bytes),
            self.tmem_scratch_cols.max(other.tmem_scratch_cols),
            self.tmem_collective_scratch_cols
                .max(other.tmem_collective_scratch_cols),
        )?;
        out.barrier_counts = self.barrier_counts.clone();
        for (barrier, &count) in &other.barrier_counts {
            let entry = out.barrier_counts.entry(barrier.clone()).or_insert(0);
            *entry = (*entry).max(count);
        }
        let scopes: BTreeSet<&CollectiveAxesType> = self
            .scoped_gmem_semaphores
            .keys()
            .chain(other.scoped_gmem_semaphores.keys())
            .collect();
        for scope in scopes {
            let lhs = self.scoped_gmem_semaphores.get(scope).copied().unwrap_or(0);
            let rhs = other
                .scoped_gmem_semaphores
                .get(scope)
                .copied()
                .unwrap_or(0);
            let value = if is_block_local_scope(scope, axis_names) {
                lhs.max(rhs)
            } else if is_global_scope(scope, axis_names) {
                lhs.checked_add(rhs).ok_or_else(resource_overflow)?
            } else {
                return Err(runtime_error(format!(
                    "Unrecognized semaphore scope: {scope:?}"
                )));
            };
            out.scoped_gmem_semaphores.insert(scope.clone(), value);
        }
        out.use_barrier_semaphore = self.use_barrier_semaphore || other.use_barrier_semaphore;
        Ok(out)
    }
}

fn resource_overflow() -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::OverflowError,
        "resource size exceeds usize",
    ))
}

/// One scoped allocation modeled by [`run_scoped_resource_estimator`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ScopedAlloc {
    Barrier {
        barrier_type: BarrierType,
        shape: Vec<usize>,
    },
    ClusterBarrier {
        barrier_type: ClusterBarrierType,
        shape: Vec<usize>,
    },
    TmemUnion {
        shape: Vec<usize>,
        collective: bool,
    },
    Tmem {
        physical_shape: Vec<usize>,
        dtype: DType,
        layout: TMEMLayout,
        collective: bool,
    },
    Smem {
        shape: Vec<usize>,
        dtype: DType,
    },
    Regs,
    GmemSemaphore {
        shape: Vec<usize>,
    },
    UnsupportedMemorySpace(MemorySpace),
}

/// Global allocation modeled by [`get_global_resource_estimator`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum GlobalAlloc {
    GmemSemaphore { size: usize },
    Other(String),
}

/// Payload for an equation in [`ResourceJaxpr`].
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub enum ResourceEqnParams {
    #[default]
    None,
    Branches(Vec<ResourceJaxpr>),
    SingleJaxpr(ResourceJaxpr),
    While {
        cond_jaxpr: ResourceJaxpr,
        body_jaxpr: ResourceJaxpr,
    },
    EvalJaxpr {
        call_jaxpr: ResourceJaxpr,
        has_consts: bool,
    },
    MpmdMap(Vec<ResourceJaxpr>),
    RunScoped {
        allocs: Vec<ScopedAlloc>,
        collective_axes: CollectiveAxesType,
        jaxpr: ResourceJaxpr,
    },
    GetGlobal(GlobalAlloc),
}

impl ResourceEqnParams {
    fn has_subjaxpr(&self) -> bool {
        matches!(
            self,
            Self::Branches(_)
                | Self::SingleJaxpr(_)
                | Self::While { .. }
                | Self::EvalJaxpr { .. }
                | Self::MpmdMap(_)
                | Self::RunScoped { .. }
        )
    }
}

/// One equation in a [`ResourceJaxpr`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ResourceEqn {
    pub primitive: String,
    pub params: ResourceEqnParams,
}

impl ResourceEqn {
    pub fn new(primitive: impl Into<String>, params: ResourceEqnParams) -> Self {
        Self {
            primitive: primitive.into(),
            params,
        }
    }
}

/// Lightweight Jaxpr descriptor for resource estimation.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ResourceJaxpr {
    pub eqns: Vec<ResourceEqn>,
}

/// Source `ResourceEstimator` protocol callback type.
pub type ResourceEstimator = fn(
    &ResourceEstimatorEnv,
    &ResourceEqn,
    &ResourceEstimatorRegistry,
) -> Result<Resources, CoreIrError>;

/// Source `_resource_estimators` registry and `_register_resource_estimator`.
#[derive(Default)]
pub struct ResourceEstimatorRegistry {
    estimators: HashMap<String, ResourceEstimator>,
}

impl ResourceEstimatorRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_default_estimators() -> Self {
        let mut registry = Self::new();
        registry.register_resource_estimator("cond", cond_resource_estimator);
        registry.register_resource_estimator("scan", scan_resource_estimator);
        registry.register_resource_estimator("while", while_resource_estimator);
        registry.register_resource_estimator("pjit", pjit_resource_estimator);
        registry.register_resource_estimator("eval_jaxpr", eval_jaxpr_resource_estimator);
        registry.register_resource_estimator("custom_jvp_call", eval_jaxpr_resource_estimator);
        registry.register_resource_estimator("custom_vjp_call", eval_jaxpr_resource_estimator);
        registry.register_resource_estimator("mpmd_map", mpmd_map_resource_estimator);
        registry.register_resource_estimator("run_state", run_state_resource_estimator);
        registry.register_resource_estimator("run_scoped", run_scoped_resource_estimator);
        registry.register_resource_estimator("reduce_sum", reduce_resource_estimator);
        registry.register_resource_estimator("reduce_max", reduce_resource_estimator);
        registry.register_resource_estimator("reduce_min", reduce_resource_estimator);
        registry.register_resource_estimator("reduce_prod", reduce_resource_estimator);
        registry.register_resource_estimator("get_global", get_global_resource_estimator);
        registry
    }

    /// Source `_register_resource_estimator`.
    pub fn register_resource_estimator(
        &mut self,
        primitive: impl Into<String>,
        estimator: ResourceEstimator,
    ) {
        self.estimators.insert(primitive.into(), estimator);
    }

    /// Source `_estimate_resources`.
    pub fn estimate_resources(
        &self,
        ctx: &ResourceEstimatorEnv,
        jaxpr: &ResourceJaxpr,
    ) -> Result<Resources, CoreIrError> {
        let mut rs = Resources::new(0, 0, 0)?;
        for eqn in &jaxpr.eqns {
            if let Some(rule) = self.estimators.get(&eqn.primitive) {
                let eqn_rs = rule(ctx, eqn, self)?;
                rs = rs.or_(&eqn_rs, &ctx.axis_names)?;
                continue;
            }
            if eqn.params.has_subjaxpr() {
                return Err(not_implemented(format!(
                    "Resource estimation does not support {}",
                    eqn.primitive
                )));
            }
        }
        Ok(rs)
    }
}

/// Source `_estimate_resources` using the default estimator registry.
pub fn estimate_resources(
    ctx: &ResourceEstimatorEnv,
    jaxpr: &ResourceJaxpr,
) -> Result<Resources, CoreIrError> {
    ResourceEstimatorRegistry::with_default_estimators().estimate_resources(ctx, jaxpr)
}

/// Source `_cond_resource_estimator`.
pub fn cond_resource_estimator(
    ctx: &ResourceEstimatorEnv,
    eqn: &ResourceEqn,
    registry: &ResourceEstimatorRegistry,
) -> Result<Resources, CoreIrError> {
    let ResourceEqnParams::Branches(branches) = &eqn.params else {
        return Err(value_error("cond requires branch jaxprs"));
    };
    let mut iter = branches.iter();
    let Some(first) = iter.next() else {
        return Resources::new(0, 0, 0);
    };
    let mut acc = registry.estimate_resources(ctx, first)?;
    for branch in iter {
        let branch_rs = registry.estimate_resources(ctx, branch)?;
        acc = acc.or_(&branch_rs, &ctx.axis_names)?;
    }
    Ok(acc)
}

/// Source `_scan_resource_estimator`.
pub fn scan_resource_estimator(
    ctx: &ResourceEstimatorEnv,
    eqn: &ResourceEqn,
    registry: &ResourceEstimatorRegistry,
) -> Result<Resources, CoreIrError> {
    let ResourceEqnParams::SingleJaxpr(jaxpr) = &eqn.params else {
        return Err(value_error("scan requires a body jaxpr"));
    };
    registry.estimate_resources(ctx, jaxpr)
}

/// Source `_while_resource_estimator`.
pub fn while_resource_estimator(
    ctx: &ResourceEstimatorEnv,
    eqn: &ResourceEqn,
    registry: &ResourceEstimatorRegistry,
) -> Result<Resources, CoreIrError> {
    let ResourceEqnParams::While {
        cond_jaxpr,
        body_jaxpr,
    } = &eqn.params
    else {
        return Err(value_error("while requires cond_jaxpr and body_jaxpr"));
    };
    let cond_rs = registry.estimate_resources(ctx, cond_jaxpr)?;
    let body_rs = registry.estimate_resources(ctx, body_jaxpr)?;
    cond_rs.or_(&body_rs, &ctx.axis_names)
}

/// Source `_pjit_resource_estimator`.
pub fn pjit_resource_estimator(
    ctx: &ResourceEstimatorEnv,
    eqn: &ResourceEqn,
    registry: &ResourceEstimatorRegistry,
) -> Result<Resources, CoreIrError> {
    let ResourceEqnParams::SingleJaxpr(jaxpr) = &eqn.params else {
        return Err(value_error("pjit requires a jaxpr"));
    };
    registry.estimate_resources(ctx, jaxpr)
}

/// Source `_eval_jaxpr_resource_estimator`.
pub fn eval_jaxpr_resource_estimator(
    ctx: &ResourceEstimatorEnv,
    eqn: &ResourceEqn,
    registry: &ResourceEstimatorRegistry,
) -> Result<Resources, CoreIrError> {
    let ResourceEqnParams::EvalJaxpr {
        call_jaxpr,
        has_consts,
    } = &eqn.params
    else {
        return Err(value_error("eval_jaxpr requires call_jaxpr"));
    };
    if *has_consts {
        return Err(not_implemented("eval_jaxpr with consts is not supported"));
    }
    registry.estimate_resources(ctx, call_jaxpr)
}

/// Source `_mpmd_map_resource_estimator`.
pub fn mpmd_map_resource_estimator(
    ctx: &ResourceEstimatorEnv,
    eqn: &ResourceEqn,
    registry: &ResourceEstimatorRegistry,
) -> Result<Resources, CoreIrError> {
    let ResourceEqnParams::MpmdMap(jaxprs) = &eqn.params else {
        return Err(value_error("mpmd_map requires jaxprs"));
    };
    if jaxprs.len() > 1 {
        return Err(not_implemented(
            "MPMD map with multiple jaxprs not supported for resource estimation.",
        ));
    }
    let Some(first) = jaxprs.first() else {
        return Resources::new(0, 0, 0);
    };
    registry.estimate_resources(ctx, first)
}

/// Source `_run_state_resource_estimator`.
pub fn run_state_resource_estimator(
    ctx: &ResourceEstimatorEnv,
    eqn: &ResourceEqn,
    registry: &ResourceEstimatorRegistry,
) -> Result<Resources, CoreIrError> {
    let ResourceEqnParams::SingleJaxpr(jaxpr) = &eqn.params else {
        return Err(value_error("run_state requires a jaxpr"));
    };
    registry.estimate_resources(ctx, jaxpr)
}

/// Source `_run_scoped_resource_estimator`.
pub fn run_scoped_resource_estimator(
    ctx: &ResourceEstimatorEnv,
    eqn: &ResourceEqn,
    registry: &ResourceEstimatorRegistry,
) -> Result<Resources, CoreIrError> {
    let ResourceEqnParams::RunScoped {
        allocs,
        collective_axes,
        jaxpr,
    } = &eqn.params
    else {
        return Err(value_error("run_scoped requires allocs and jaxpr"));
    };
    let mut rs = Resources::default();
    for alloc in allocs {
        match alloc {
            ScopedAlloc::Barrier {
                barrier_type,
                shape,
            } => {
                let spec = get_barrier_spec(
                    barrier_type.num_arrivals,
                    shape,
                    barrier_type.orders_tensor_core,
                    ctx.arrival_multiplier(),
                );
                let barrier = mgpu_core::Barrier::new(
                    spec.num_arrivals,
                    spec.num_barriers,
                    spec.orders_tensor_core,
                )?;
                rs = rs.add(&Resources::with_barrier(AnyBarrier::Barrier(barrier)))?;
            }
            ScopedAlloc::ClusterBarrier {
                barrier_type,
                shape,
            } => {
                let barrier = get_cluster_barrier(barrier_type, shape, &ctx.axis_names)?;
                rs = rs.add(&Resources::with_barrier(AnyBarrier::ClusterBarrier(
                    barrier,
                )))?;
            }
            ScopedAlloc::TmemUnion { shape, collective } => {
                if shape.len() != 2 || shape[0] != 128 {
                    return Err(CoreIrError::Source(SourceError::new(
                        SourceErrorClass::AssertionError,
                        format!("Expected canonical 2D (128, cols) TMEM union shape, got {shape:?}"),
                    )));
                }
                let cols_used = shape[1];
                let delta = if *collective {
                    Resources::new(0, 0, cols_used)?
                } else {
                    Resources::new(0, cols_used, 0)?
                };
                rs = rs.add(&delta)?;
            }
            ScopedAlloc::Tmem {
                physical_shape,
                dtype,
                layout,
                collective,
            } => {
                if physical_shape.len() != 2 {
                    return Err(value_error(format!(
                        "TMEM allocations must be 2D. Got {physical_shape:?}"
                    )));
                }
                let bits =
                    usize::from(itemsize_bits(*dtype).map_err(|e| value_error(e.to_string()))?);
                let cols_used = layout.cols_in_shape(physical_shape, bits)?;
                let delta = if *collective {
                    Resources::new(0, 0, cols_used)?
                } else {
                    Resources::new(0, cols_used, 0)?
                };
                rs = rs.add(&delta)?;
            }
            ScopedAlloc::Smem { shape, dtype } => {
                let bytes = mgpu_core::count_buffer_bytes(shape, *dtype)?;
                rs = rs.add(&Resources::new(bytes, 0, 0)?)?;
            }
            ScopedAlloc::Regs => {}
            ScopedAlloc::GmemSemaphore { shape } => {
                if is_block_local_scope(collective_axes, &ctx.axis_names) {
                    let size = shape
                        .iter()
                        .try_fold(1usize, |prod, &d| prod.checked_mul(d))
                        .ok_or_else(resource_overflow)?;
                    rs = rs.add(&Resources::with_gmem_semaphores(
                        collective_axes.clone(),
                        size,
                    ))?;
                } else {
                    return Err(value_error(
                        "Only thread-collective allocations are supported in run_scoped. To allocate global semaphores, use pl.get_global.",
                    ));
                }
            }
            ScopedAlloc::UnsupportedMemorySpace(space) => {
                return Err(not_implemented(format!(
                    "Unsupported memory space: {}",
                    space.as_str()
                )));
            }
        }
    }
    rs.add(&registry.estimate_resources(ctx, jaxpr)?)
}

/// Source `_reduce_resource_estimator`.
pub fn reduce_resource_estimator(
    ctx: &ResourceEstimatorEnv,
    _eqn: &ResourceEqn,
    _registry: &ResourceEstimatorRegistry,
) -> Result<Resources, CoreIrError> {
    Resources::new(ctx.reduction_scratch_bytes, 0, 0)
}

/// Source `_get_global_resource_estimator`.
pub fn get_global_resource_estimator(
    ctx: &ResourceEstimatorEnv,
    eqn: &ResourceEqn,
    _registry: &ResourceEstimatorRegistry,
) -> Result<Resources, CoreIrError> {
    let ResourceEqnParams::GetGlobal(what) = &eqn.params else {
        return Err(value_error("get_global requires a GlobalAlloc descriptor"));
    };
    match what {
        GlobalAlloc::GmemSemaphore { size } => Ok(Resources::with_gmem_semaphores(
            ctx.axis_names.all_names(),
            *size,
        )),
        GlobalAlloc::Other(desc) => Err(not_implemented(format!(
            "get_global only supports semaphores, got {desc}"
        ))),
    }
}

fn static_int_from_value(value: &IndexerValue) -> Option<BigInt> {
    if !value.shape().is_empty() {
        return None;
    }
    let any = &**value.value() as &dyn Any;
    if let Some(v) = any.downcast_ref::<BigInt>() {
        return Some(v.clone());
    }
    if let Some(v) = any.downcast_ref::<i64>() {
        return Some(BigInt::from(*v));
    }
    if let Some(v) = any.downcast_ref::<i32>() {
        return Some(BigInt::from(*v));
    }
    if let Some(v) = any.downcast_ref::<usize>() {
        return Some(BigInt::from(*v));
    }
    None
}

/// Source `merge_indexers`: composes a sequence of static integer [`NDIndexer`]s.
pub fn merge_indexers(indexers: &[NDIndexer]) -> Result<NDIndexer, CoreIrError> {
    if indexers.is_empty() {
        return Err(value_error("Cannot merge empty list of indexers"));
    }
    if indexers.len() == 1 {
        return Ok(indexers[0].clone());
    }
    let root_shape = indexers[0].shape().to_vec();
    let mut current_indices: Vec<DimIndexer> = root_shape
        .iter()
        .map(|size| {
            Slice::new(
                DimValue::Static(BigInt::from(0)),
                DimValue::Static(size.clone()),
                BigInt::from(1),
            )
            .map(DimIndexer::Slice)
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(CoreIrError::Source)?;
    let mut removed_dimensions = BTreeSet::new();
    let one = BigInt::from(1);
    for indexer in indexers {
        if !indexer.int_indexer_shape().is_empty() {
            return Err(not_implemented(
                "Non-empty int_indexer_shape not implemented.",
            ));
        }
        let mut num_skipped = 0usize;
        for i in 0..current_indices.len() {
            if removed_dimensions.contains(&i) {
                num_skipped += 1;
                continue;
            }
            let Some(dim_indexer) = indexer.indices().get(i - num_skipped) else {
                return Err(value_error("Indexer rank does not match remaining dimensions"));
            };
            let current_start = match &current_indices[i] {
                DimIndexer::Slice(slice) => match &slice.start {
                    DimValue::Static(start) => start.clone(),
                    DimValue::Dynamic(_) => {
                        return Err(not_implemented(
                            "Dynamic slice starts require MLIR FragmentedArray lowering.",
                        ));
                    }
                },
                DimIndexer::Int(_) => {
                    return Err(CoreIrError::Source(SourceError::new(
                        SourceErrorClass::AssertionError,
                        "expected Slice at unremoved dimension",
                    )));
                }
            };
            match dim_indexer {
                DimIndexer::Slice(slice) => {
                    if slice.stride != one {
                        return Err(not_implemented("Non-unit strides not implemented."));
                    }
                    let DimValue::Static(start) = &slice.start else {
                        return Err(not_implemented(
                            "Dynamic slice starts require MLIR FragmentedArray lowering.",
                        ));
                    };
                    let merged = Slice::new(
                        DimValue::Static(current_start + start),
                        slice.size.clone(),
                        BigInt::from(1),
                    )
                    .map_err(CoreIrError::Source)?;
                    current_indices[i] = DimIndexer::Slice(merged);
                }
                DimIndexer::Int(int_indexer) => {
                    let Some(offset) = static_int_from_value(int_indexer) else {
                        return Err(not_implemented(
                            "Non-static integer indexers require MLIR FragmentedArray lowering.",
                        ));
                    };
                    current_indices[i] =
                        DimIndexer::Int(IndexerValue::new(Arc::new(current_start + offset), Vec::new()));
                    removed_dimensions.insert(i);
                }
            }
        }
    }
    NDIndexer::new(current_indices, root_shape, Vec::new(), false).map_err(CoreIrError::Source)
}

/// Barrier descriptor matching `_get_barrier`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BarrierSpec {
    pub num_arrivals: usize,
    pub num_barriers: usize,
    pub orders_tensor_core: bool,
}

/// Exact translation of `_get_barrier` arrival/count computation.
pub fn get_barrier_spec(
    num_arrivals: usize,
    shape: &[usize],
    orders_tensor_core: bool,
    arrival_multiplier: usize,
) -> BarrierSpec {
    let num_barriers: usize = shape.iter().product();
    let effective_arrivals = if orders_tensor_core {
        num_arrivals
    } else {
        num_arrivals * arrival_multiplier
    };
    BarrierSpec {
        num_arrivals: effective_arrivals,
        num_barriers,
        orders_tensor_core,
    }
}

pub const MODULE_NAME: &str = "lowering";
