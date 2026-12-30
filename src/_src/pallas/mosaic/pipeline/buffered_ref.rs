use super::*;

/// A source `BufferedRef`: pipeline slot metadata plus its cumulative slots.
#[derive(Clone, Debug)]
pub struct BufferedRef {
    /// The block spec.
    pub spec: BlockSpec,
    /// Buffer semantics.
    pub buffer_type: BufferType,
    /// Input slots.
    pub in_buffer_count: usize,
    /// Output slots.
    pub out_buffer_count: usize,
    /// Pipeline grid rank (lookahead buffers only).
    pub grid_rank: Option<usize>,
    /// Cumulative copy-in counter.
    pub copy_in_slot: Option<GridDim>,
    /// Cumulative wait-in counter.
    pub wait_in_slot: Option<GridDim>,
    /// Cumulative copy-out counter.
    pub copy_out_slot: Option<GridDim>,
    /// Cumulative wait-out counter.
    pub wait_out_slot: Option<GridDim>,
    /// Next grid indices to fetch for lookahead.
    pub next_fetch: Option<Vec<GridDim>>,
    /// The assumed tiling.
    pub tiling: Option<Tiling>,
    /// Whether the window covers the whole array.
    pub is_trivial_windowing: bool,
    /// Whether the buffer was allocated apart from the source.
    pub has_allocated_buffer: bool,
    /// Number of prefetched slots.
    pub prefetched_count: usize,
    /// Whether the folded pipeline awaits prefetched slots.
    pub await_prefetch: bool,
    /// Whether an external window ref has been bound (the source
    /// `window_ref is not None` check; the handle itself is opaque here).
    pub window_bound: bool,
}

impl BufferedRefBase for BufferedRef {
    fn spec(&self) -> &BlockSpec {
        &self.spec
    }

    fn buffer_type(&self) -> BufferType {
        self.buffer_type
    }

    fn in_buffer_count(&self) -> usize {
        self.in_buffer_count
    }

    fn out_buffer_count(&self) -> usize {
        self.out_buffer_count
    }

    fn is_buffered(&self) -> bool {
        self.in_buffer_count > 0 || self.out_buffer_count > 0
    }

    fn is_trivial_windowing(&self) -> bool {
        self.is_trivial_windowing
    }

    fn prefetched_count(&self) -> usize {
        self.prefetched_count
    }

    fn await_prefetch(&self) -> bool {
        self.await_prefetch
    }
}

impl BufferedRef {
    /// Builds a ref from a plan (allocation is the caller's responsibility).
    pub fn from_plan(plan: BufferedRefPlan, spec: BlockSpec, buffer_type: BufferType) -> Self {
        Self {
            spec,
            buffer_type,
            in_buffer_count: plan.in_buffer_count,
            out_buffer_count: plan.out_buffer_count,
            grid_rank: plan.grid_rank,
            copy_in_slot: None,
            wait_in_slot: None,
            copy_out_slot: None,
            wait_out_slot: None,
            next_fetch: None,
            tiling: plan.tiling,
            is_trivial_windowing: plan.is_trivial_windowing,
            has_allocated_buffer: !plan.aliases_source,
            prefetched_count: plan.prefetched_count,
            await_prefetch: false,
            window_bound: false,
        }
    }

    /// Source `use_lookahead`.
    pub fn use_lookahead(&self) -> bool {
        self.grid_rank.is_some()
    }

    /// Source `buffer_count`.
    pub fn buffer_count(&self) -> Result<usize, CoreIrError> {
        if !self.is_buffered() {
            return Err(value_error("buffer count is undefined"));
        }
        Ok(total_buffer_count(
            self.in_buffer_count,
            self.out_buffer_count,
            self.buffer_type,
        ))
    }

    /// Source `with_spec`.
    pub fn with_spec(mut self, spec: BlockSpec) -> Self {
        self.spec = spec;
        self
    }

    /// Source `with_next_fetch`.
    pub fn with_next_fetch(mut self, next_fetch: Option<Vec<GridDim>>) -> Self {
        self.next_fetch = next_fetch;
        self
    }

    /// Source `with_slot_index`: only provided slots are replaced.
    pub fn with_slot_index(
        mut self,
        copy_in_slot: Option<GridDim>,
        copy_out_slot: Option<GridDim>,
        wait_in_slot: Option<GridDim>,
        wait_out_slot: Option<GridDim>,
    ) -> Self {
        if let Some(slot) = copy_in_slot {
            self.copy_in_slot = Some(slot);
        }
        if let Some(slot) = copy_out_slot {
            self.copy_out_slot = Some(slot);
        }
        if let Some(slot) = wait_in_slot {
            self.wait_in_slot = Some(slot);
        }
        if let Some(slot) = wait_out_slot {
            self.wait_out_slot = Some(slot);
        }
        self
    }

    fn slot_modulo(&self, cumulative: Option<GridDim>) -> GridDim {
        match cumulative {
            Some(GridDim::Static(value)) => {
                GridDim::Static(value % self.buffer_count().expect("buffered ref"))
            }
            _ => GridDim::Dynamic,
        }
    }

    /// Source `current_copy_in_slot`.
    pub fn current_copy_in_slot(&self) -> GridDim {
        self.slot_modulo(self.copy_in_slot)
    }

    /// Source `current_copy_out_slot`.
    pub fn current_copy_out_slot(&self) -> GridDim {
        self.slot_modulo(self.copy_out_slot)
    }

    /// Source `current_wait_in_slot`.
    pub fn current_wait_in_slot(&self) -> GridDim {
        self.slot_modulo(self.wait_in_slot)
    }

    /// Source `current_wait_out_slot`.
    pub fn current_wait_out_slot(&self) -> GridDim {
        self.slot_modulo(self.wait_out_slot)
    }
}

impl BufferedRef {
    /// Source `next_fetch_indices`.
    pub fn next_fetch_indices(&self) -> Result<&[GridDim], CoreIrError> {
        if !self.use_lookahead() {
            return Err(value_error(
                "Can only get fetch indices if using lookahead.",
            ));
        }
        self.next_fetch
            .as_deref()
            .ok_or_else(|| value_error("next_fetch is None"))
    }

    /// Source `bind_existing_ref` (binding an external window ref).
    pub fn bind_existing_ref(mut self) -> Self {
        if !self.is_buffered() && !self.has_allocated_buffer {
            self.window_bound = true;
        }
        self
    }

    /// Source `unbind_refs`.
    pub fn unbind_refs(mut self) -> Self {
        if !self.is_buffered() && !self.has_allocated_buffer {
            self.window_bound = false;
        }
        self
    }

    /// Source `initialize_slots`: slots start at zero for each direction.
    pub fn initialize_slots(mut self) -> Result<Self, CoreIrError> {
        if !self.window_bound && self.prefetched_count > 0 {
            return Err(value_error(format!(
                "Expected external window buffer to be bound for prefetched input (prefetched_count={}), but window_ref is None. Ensure .with_window_ref(...) is called on the BufferedRef in allocations.",
                self.prefetched_count
            )));
        }
        let is_input = self.is_input();
        let is_output = self.is_output();
        self.copy_in_slot = is_input.then_some(GridDim::Static(0));
        self.wait_in_slot = is_input.then_some(GridDim::Static(0));
        self.copy_out_slot = is_output.then_some(GridDim::Static(0));
        self.wait_out_slot = is_output.then_some(GridDim::Static(0));
        self.next_fetch = self.grid_rank.map(|rank| vec![GridDim::Static(0); rank]);
        Ok(self)
    }

    fn advance_slot(slot: Option<GridDim>, predicate: Option<bool>) -> Option<GridDim> {
        let slot = slot?;
        match predicate {
            Some(true) => Some(increment(slot, 1)),
            Some(false) => Some(slot),
            None => Some(GridDim::Dynamic),
        }
    }

    /// Source `advance_copy_in_slot`.
    pub fn advance_copy_in_slot(mut self, predicate: Option<bool>) -> Self {
        if !self.is_buffered() || !self.is_input() {
            return self;
        }
        self.copy_in_slot = Self::advance_slot(self.copy_in_slot, predicate);
        self
    }

    /// Source `advance_wait_in_slot`.
    pub fn advance_wait_in_slot(mut self, predicate: Option<bool>) -> Self {
        if !self.is_buffered() || !self.is_input() {
            return self;
        }
        self.wait_in_slot = Self::advance_slot(self.wait_in_slot, predicate);
        self
    }

    /// Source `advance_copy_out_slot`.
    pub fn advance_copy_out_slot(mut self, predicate: Option<bool>) -> Self {
        if !self.is_buffered() || !self.is_output() {
            return self;
        }
        self.copy_out_slot = Self::advance_slot(self.copy_out_slot, predicate);
        self
    }

    /// Source `advance_wait_out_slot`.
    pub fn advance_wait_out_slot(mut self, predicate: Option<bool>) -> Self {
        if !self.is_buffered() || !self.is_output() {
            return self;
        }
        self.wait_out_slot = Self::advance_slot(self.wait_out_slot, predicate);
        self
    }

    /// Source `advance_next_fetch`.
    pub fn advance_next_fetch(mut self, grid: &[GridDim]) -> Result<Self, CoreIrError> {
        let Some(next_fetch) = self.next_fetch.take() else {
            return Err(value_error("next_fetch is None"));
        };
        self.next_fetch = Some(next_index(&next_fetch, grid, false));
        Ok(self)
    }

    /// Source `compute_slice`: needs the index map evaluation.
    pub fn compute_slice(&self) -> CoreIrError {
        crate::_src::core::CoreIrError::UnsupportedProvider {
            operation: "BufferedRef.compute_slice (index-map evaluation)",
        }
    }

    /// The DMA copies are effectful tracing operations.
    pub fn copy_boundary(operation: &'static str) -> CoreIrError {
        crate::_src::core::CoreIrError::UnsupportedProvider { operation }
    }
}

// ---------------------------------------------------------------------------
// Scheduler
// ---------------------------------------------------------------------------

/// Source `Scheduler`: sequences pipeline copies and waits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Scheduler {
    /// Inner step number.
    pub step: GridDim,
    /// Offset-applied grid indices for the present step.
    pub indices: Vec<GridDim>,
    /// The pallas grid.
    pub grid: Vec<GridDim>,
    /// Grid index offsets (megacore).
    pub grid_offsets: Vec<GridDim>,
    /// Pipeline stage count.
    pub num_stages: usize,
    /// Whether blocks are traced under named scopes.
    pub trace_scopes: bool,
    /// Whether the pipeline uses explicit indices.
    pub explicit_indices: bool,
    /// Total number of linear steps.
    pub num_steps: GridDim,
    /// `step == 0`.
    pub first_step: Option<bool>,
    /// `step == num_steps - 1`.
    pub last_step: Option<bool>,
    /// Offset-applied indices for the next step.
    pub next_indices: Vec<GridDim>,
    /// Lookahead indices, indexed by lookahead distance.
    pub fetch_indices: Vec<Vec<GridDim>>,
    /// Lagging indices, indexed by lag distance.
    pub prev_indices: Vec<Vec<GridDim>>,
}

fn add_offset(indices: &[GridDim], offsets: &[GridDim]) -> Vec<GridDim> {
    indices
        .iter()
        .zip(offsets)
        .map(|(index, offset)| match (index, offset) {
            (GridDim::Static(index), GridDim::Static(offset)) => {
                GridDim::Static(index.wrapping_add(*offset))
            }
            _ => GridDim::Dynamic,
        })
        .collect()
}

fn product(grid: &[GridDim]) -> GridDim {
    grid.iter()
        .try_fold(1usize, |acc, dim| match dim {
            GridDim::Static(size) => Some(acc.wrapping_mul(*size)),
            GridDim::Dynamic => None,
        })
        .map_or(GridDim::Dynamic, GridDim::Static)
}

impl Scheduler {
    /// Source `Scheduler.__init__`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        step: GridDim,
        indices: &[GridDim],
        grid: &[GridDim],
        grid_offsets: &[GridDim],
        num_stages: usize,
        trace_scopes: bool,
        explicit_indices: bool,
    ) -> Self {
        let num_steps = product(grid);
        let first_step = match step {
            GridDim::Static(step) => Some(step == 0),
            GridDim::Dynamic => None,
        };
        let last_step = match (step, num_steps) {
            (GridDim::Static(step), GridDim::Static(num_steps)) => {
                Some(step as isize == num_steps as isize - 1)
            }
            _ => None,
        };
        let present = add_offset(indices, grid_offsets);
        let mut raw_next = next_index(indices, grid, false);
        let next = add_offset(&raw_next, grid_offsets);
        let mut fetch_indices = vec![present.clone(), next.clone()];
        let mut prev_indices = vec![present.clone()];
        let mut raw_prev = indices.to_vec();
        for _ in 0..num_stages.saturating_sub(1) {
            raw_prev = prev_index(&raw_prev, grid);
            raw_next = next_index(&raw_next, grid, false);
            prev_indices.push(add_offset(&raw_prev, grid_offsets));
            fetch_indices.push(add_offset(&raw_next, grid_offsets));
        }
        Self {
            step,
            indices: present,
            grid: grid.to_vec(),
            grid_offsets: grid_offsets.to_vec(),
            num_stages,
            trace_scopes,
            explicit_indices,
            num_steps,
            first_step,
            last_step,
            next_indices: next,
            fetch_indices,
            prev_indices,
        }
    }

    /// Source `out_of_fetch`: whether there are no more blocks to fetch.
    pub fn out_of_fetch(&self, buffered_ref: &dyn BufferedRefBase) -> Option<bool> {
        if !buffered_ref.is_buffered() {
            return Some(false);
        }
        match (self.step, self.num_steps) {
            (GridDim::Static(step), GridDim::Static(num_steps)) => Some(
                step as isize >= num_steps as isize - buffered_ref.in_buffer_count() as isize + 1,
            ),
            _ => None,
        }
    }

    fn index_map_boundary(operation: &'static str) -> CoreIrError {
        crate::_src::core::CoreIrError::UnsupportedProvider { operation }
    }

    /// Source `has_changed`: whether the block changed at `step - steps_back + 1`.
    pub fn has_changed(
        &self,
        buffered_ref: &dyn BufferedRefBase,
        steps_back: usize,
    ) -> Result<Option<bool>, CoreIrError> {
        if steps_back < 1 {
            return Err(value_error("steps_back must be at least 1"));
        }
        self.change_check(buffered_ref, "Scheduler.has_changed (index-map evaluation)")
    }

    fn change_check(
        &self,
        buffered_ref: &dyn BufferedRefBase,
        operation: &'static str,
    ) -> Result<Option<bool>, CoreIrError> {
        if !buffered_ref.is_buffered() || buffered_ref.is_trivial_windowing() {
            return Ok(Some(false));
        }
        if buffered_ref.has_indirect() {
            return Ok(Some(true));
        }
        Err(Self::index_map_boundary(operation))
    }

    /// Source `will_change_current`.
    pub fn will_change_current(
        &self,
        buffered_ref: &dyn BufferedRefBase,
    ) -> Result<Option<bool>, CoreIrError> {
        self.change_check(
            buffered_ref,
            "Scheduler.will_change_current (index-map evaluation)",
        )
    }

    /// Source `will_change_fetch`.
    pub fn will_change_fetch(
        &self,
        buffered_ref: &dyn BufferedRefBase,
    ) -> Result<Option<bool>, CoreIrError> {
        if buffered_ref.is_buffered()
            && !buffered_ref.is_trivial_windowing()
            && !buffered_ref.has_indirect()
            && buffered_ref.in_buffer_count() < 2
        {
            return self.has_changed(buffered_ref, 1);
        }
        self.change_check(
            buffered_ref,
            "Scheduler.will_change_fetch (index-map evaluation)",
        )
    }
}

// ---------------------------------------------------------------------------
// Pipeline allocation planning
// ---------------------------------------------------------------------------

/// Source `_zip_grid`: fills static grid dims from the dynamic grid spec.
pub fn zip_grid(dynamic_grid_spec: &[GridDim], static_grid_spec: &[GridDim]) -> Vec<GridDim> {
    let mut dynamic = dynamic_grid_spec.iter();
    static_grid_spec
        .iter()
        .map(|dim| match dim {
            GridDim::Dynamic => dynamic.next().copied().unwrap_or(GridDim::Dynamic),
            other => *other,
        })
        .collect()
}

/// Source `_jaxpr_has_primitive`, including nested subjaxprs.
pub fn jaxpr_has_primitive(jaxpr: &Jaxpr, primitive: &crate::_src::core::PrimitiveRef) -> bool {
    if jaxpr
        .eqns()
        .read()
        .expect("jaxpr eqns lock")
        .iter()
        .any(|eqn| eqn.primitive().same_identity(primitive))
    {
        return true;
    }
    crate::_src::core::subjaxprs(jaxpr)
        .any(|sub| sub.is_ok_and(|sub| jaxpr_has_primitive(&sub, primitive)))
}

/// Source `_spec_has_trivial_windowing`.
pub fn spec_has_trivial_windowing(
    spec: Option<&BlockSpec>,
    grid: &[GridDim],
    full_shape: &[usize],
) -> Result<bool, CoreIrError> {
    let Some(spec) = spec else {
        return Ok(true);
    };
    let Some(block_shape) = spec.block_shape.as_ref() else {
        return Ok(true);
    };
    for (block_dim, full_dim) in block_shape.iter().zip(full_shape) {
        if matches!(
            block_dim,
            BlockDim::BoundedSlice(_) | BlockDim::Indirect(_) | BlockDim::Squeezed
        ) {
            return Ok(false);
        }
        if block_dim.block_size() != *full_dim {
            return Ok(false);
        }
    }
    if spec.index_map.is_none() {
        return Ok(true);
    }
    let nontrivial = grid.iter().any(|dim| !matches!(dim, GridDim::Static(1)));
    if !nontrivial {
        return Ok(true);
    }
    Err(crate::_src::core::CoreIrError::UnsupportedProvider {
        operation: "spec_has_trivial_windowing (index-map tracing)",
    })
}

/// Source `PipelineStep`: context for one pipeline body invocation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PipelineStep {
    /// Multi-dimensional grid indices for the current step.
    pub index: Vec<GridDim>,
    /// Linear iteration counter.
    pub local_index: GridDim,
}

/// One pipeline argument: its spec, value shape, and source memory space.
#[derive(Clone, Debug)]
pub struct PipelineRefSpec<'a> {
    /// The block spec (`None` for unwindowed arguments).
    pub spec: Option<BlockSpec>,
    /// Shape of the ref's value.
    pub value_shape: &'a [usize],
    /// Memory space of the source ref.
    pub memory_space: MemorySpaceValue,
}

/// Planned pipeline allocations, in source order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PipelineAllocationPlans {
    /// Input buffer plans.
    pub inputs: Vec<BufferedRefPlan>,
    /// Output buffer plans.
    pub outputs: Vec<BufferedRefPlan>,
}

impl PipelineAllocationPlans {
    /// The flattened `(*in_brefs, *out_brefs)` order.
    pub fn into_vec(self) -> Vec<BufferedRefPlan> {
        let mut plans = self.inputs;
        plans.extend(self.outputs);
        plans
    }
}

fn pipeline_buffer_count(count: crate::_src::pallas::core::BufferCount) -> BufferCount {
    use crate::_src::pallas::core::BufferCount as Core;
    match count {
        Core::Single(count) => BufferCount::Int(count),
        Core::Pair(inputs, outputs) => BufferCount::Pair((inputs, outputs)),
    }
}

/// Source `_make_pipeline_allocations` without the ref allocations.
pub fn plan_pipeline_allocations(
    inputs: &[PipelineRefSpec<'_>],
    outputs: &[PipelineRefSpec<'_>],
    grid: Option<&[GridDim]>,
    tiling: Option<Tiling>,
) -> Result<PipelineAllocationPlans, CoreIrError> {
    let mut input_plans = Vec::with_capacity(inputs.len());
    for input in inputs {
        let Some(spec) = input.spec.as_ref() else {
            continue;
        };
        let mut buffer_count = BufferCount::Int(2);
        let mut use_lookahead = false;
        let mut prefetched_count = 0;
        let has_buffering = spec.pipeline_mode.is_some();
        if let Some(mode) = spec.pipeline_mode {
            buffer_count = pipeline_buffer_count(mode.buffer_count);
            use_lookahead = mode.use_lookahead;
            prefetched_count = mode.prefetched_count;
        }
        if use_lookahead && grid.is_none() {
            return Err(value_error("Grid must be specified when using lookahead."));
        }
        let grid_dims = grid.unwrap_or(&[]);
        let grid_rank = grid.map(<[GridDim]>::len);
        let is_trivial = spec_has_trivial_windowing(Some(spec), grid_dims, input.value_shape)?;
        if !has_buffering && is_trivial {
            buffer_count = BufferCount::Int(1);
        }
        input_plans.push(plan_buffered_ref(
            spec,
            input.value_shape,
            BufferType::Input,
            buffer_count,
            grid_rank,
            use_lookahead,
            &input.memory_space,
            tiling,
            is_trivial,
            prefetched_count,
        )?);
    }

    let mut output_plans = Vec::with_capacity(outputs.len());
    for output in outputs {
        let Some(spec) = output.spec.as_ref() else {
            continue;
        };
        let mut buffer_count = BufferCount::Int(2);
        let has_buffering = spec.pipeline_mode.is_some();
        if let Some(mode) = spec.pipeline_mode {
            buffer_count = pipeline_buffer_count(mode.buffer_count);
            if mode.use_lookahead {
                return Err(value_error("Output buffering does not support lookahead."));
            }
            if mode.revisit.is_some() {
                return Err(crate::_src::core::CoreIrError::Source(SourceError::new(
                    SourceErrorClass::NotImplementedError,
                    "emit_pipeline does not implement RevisitMode. A block may be revisited once the previous write back has landed: it is awaited out_buffer_count - 1 steps after the visit that wrote it, and an input_output block is re-fetched in_buffer_count - 1 steps before the revisit, so visits must be in_buffer_count + out_buffer_count - 1 grid steps apart.",
                )));
            }
        }
        let is_trivial =
            spec_has_trivial_windowing(Some(spec), grid.unwrap_or(&[]), output.value_shape)?;
        if !has_buffering && is_trivial {
            buffer_count = BufferCount::Int(1);
        }
        output_plans.push(plan_buffered_ref(
            spec,
            output.value_shape,
            BufferType::Output,
            buffer_count,
            None,
            false,
            &output.memory_space,
            tiling,
            is_trivial,
            0,
        )?);
    }
    Ok(PipelineAllocationPlans {
        inputs: input_plans,
        outputs: output_plans,
    })
}

/// Source `_rebind_grid_mapping_consts`: rebind index-map constants from the
/// flattened pipeline arguments.
pub fn rebind_grid_mapping_consts(
    grid_mapping: &crate::_src::pallas::core::GridMapping,
    all_index_map_consts: &[CoreIrValue],
) -> Result<crate::_src::pallas::core::GridMapping, CoreIrError> {
    let counts: Vec<usize> = grid_mapping
        .block_mappings
        .iter()
        .map(|mapping| {
            mapping
                .index_map_jaxpr
                .consts()
                .read()
                .expect("jaxpr consts lock")
                .len()
        })
        .collect();
    let consts_per_mapping = crate::_src::util::split_list_checked(all_index_map_consts, &counts)
        .map_err(|error| {
        CoreIrError::Source(SourceError::new(
            SourceErrorClass::AssertionError,
            error.to_string(),
        ))
    })?;
    let mut updated = grid_mapping.clone();
    for (mapping, consts) in updated.block_mappings.iter_mut().zip(consts_per_mapping) {
        mapping.index_map_jaxpr = mapping
            .index_map_jaxpr
            .with_consts(consts)
            .map_err(|error| {
                CoreIrError::Source(SourceError::new(
                    SourceErrorClass::AssertionError,
                    format!("{error:?}"),
                ))
            })?;
    }
    Ok(updated)
}

/// Source `EmitPipelinePrimitiveArgs` flattened argument descriptor.
#[derive(Clone)]
pub struct EmitPipelinePrimitiveArgs {
    pub all_index_map_consts: Vec<CoreIrValue>,
    pub dynamic_grid_spec: Vec<CoreIrValue>,
    pub core_id: Option<CoreIrValue>,
    pub body_consts: Vec<CoreIrValue>,
    pub refs_flat: Vec<CoreIrValue>,
    pub allocations: Option<CoreIrValue>,
}

impl EmitPipelinePrimitiveArgs {
    /// Offset where body constants and refs begin.
    pub fn body_offset(&self) -> usize {
        self.all_index_map_consts.len()
            + self.dynamic_grid_spec.len()
            + usize::from(self.has_core_id())
    }

    /// Offset where flattened body refs begin.
    pub fn refs_offset(&self) -> usize {
        self.body_offset() + self.body_consts.len()
    }

    pub const fn has_core_id(&self) -> bool {
        self.core_id.is_some()
    }
}

/// Validates `emit_pipeline` arguments before tracing/lowering the body.
pub fn validate_emit_pipeline(
    grid: &[Option<usize>],
    has_core_axis: bool,
    has_core_axis_name: bool,
    dimension_semantics: Option<&[GridDimensionSemantics]>,
) -> Result<(), CoreIrError> {
    if let Some(size) = grid.iter().flatten().find(|&&size| size == 0) {
        return Err(value_error(format!(
            "All elements in the grid must be strictly positive, but got grid={grid:?} (zero at {size})"
        )));
    }
    if has_core_axis && has_core_axis_name {
        return Err(value_error(
            "Only one of `core_axis` or `core_axis_name` can be set.",
        ));
    }
    if let Some(semantics) = dimension_semantics
        && semantics.len() != grid.len()
    {
        return Err(value_error(format!(
            "Length of grid does not match length of dimension semantics. len(grid)={}, dimension_semantics.len()={}",
            grid.len(),
            semantics.len()
        )));
    }
    Ok(())
}

/// Native pipeline tracing/lowering remains a provider boundary.
pub fn emit_pipeline_boundary() -> CoreIrError {
    CoreIrError::UnsupportedProvider {
        operation: "pallas.mosaic.pipeline.emit_pipeline (native lowering)",
    }
}
