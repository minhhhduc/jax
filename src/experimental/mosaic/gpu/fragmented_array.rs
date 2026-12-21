//! Source translation of `jax/experimental/mosaic/gpu/fragmented_array.py`
//! (`Tiling` expression, validation, and `tile_shape`).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

pub const SMEM_BANKS: usize = 32;
pub const SMEM_BANK_BYTES: usize = 4;

fn value_error(msg: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, msg))
}

fn assertion_error(msg: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::AssertionError, msg))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FragmentedArrayLayout {
    pub num_warps: usize,
}

/// Exact translation of `Tiling`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tiling {
    pub tiles: Vec<Vec<usize>>,
}

impl Tiling {
    pub fn new(tiles: Vec<Vec<usize>>) -> Result<Self, CoreIrError> {
        if let Some(first) = tiles.first() {
            let mut last_rank = first.len();
            for tile in &tiles {
                if tile.len() > last_rank {
                    return Err(value_error("Tiles must have a decreasing rank"));
                }
                if tile.is_empty() {
                    return Err(value_error("Tiles must not be empty"));
                }
                if tile.contains(&0) {
                    return Err(value_error(format!(
                        "Tile shape must only have positive sizes, got: {tiles:?}"
                    )));
                }
                last_rank = tile.len();
            }
        }
        Ok(Self { tiles })
    }

    /// Computes the shape of an array after applying all tiling levels.
    pub fn tile_shape(&self, shape: &[usize]) -> Result<Vec<usize>, CoreIrError> {
        let mut cur = shape.to_vec();
        for tile in &self.tiles {
            if tile.len() > cur.len() {
                return Err(value_error(format!(
                    "Tiling {:?} does not apply to shape {:?}",
                    self.tiles, shape
                )));
            }
            let split = cur.len() - tile.len();
            let untiled = &cur[..split];
            let tiled = &cur[split..];
            for (&s, &t) in tiled.iter().zip(tile.iter()) {
                if !s.is_multiple_of(t) {
                    return Err(value_error(format!(
                        "Tiling {:?} does not apply to shape {:?}",
                        self.tiles, shape
                    )));
                }
            }
            let mut next = Vec::with_capacity(untiled.len() + tile.len() * 2);
            next.extend_from_slice(untiled);
            for (&s, &t) in tiled.iter().zip(tile.iter()) {
                next.push(s / t);
            }
            next.extend_from_slice(tile);
            cur = next;
        }
        Ok(cur)
    }
}

/// Source `Rounding`: PTX rounding modes used by conversions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rounding {
    /// Round to nearest, ties to even.
    ToNearestEven,
    /// Round toward positive infinity.
    ToPositiveInfinity,
    /// Round toward zero.
    ToZero,
}

impl Rounding {
    /// Source `ptx` mnemonic.
    pub const fn ptx(self) -> &'static str {
        match self {
            Self::ToNearestEven => "rn",
            Self::ToPositiveInfinity => "rp",
            Self::ToZero => "rz",
        }
    }
}

/// Source `enumerate_negative`: indices are negative offsets into `elems`.
pub fn enumerate_negative<T: Clone>(elems: &[T]) -> Vec<(isize, T)> {
    let offset = elems.len() as isize;
    elems
        .iter()
        .enumerate()
        .map(|(index, elem)| (index as isize - offset, elem.clone()))
        .collect()
}

/// Source `Unreduced`: a dimension not yet reduced across warps or lanes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Unreduced {
    /// The unreduced factor.
    pub times: usize,
}

/// Source `can_relayout_wgmma_4x_to_wgmma_2x`.
pub const fn can_relayout_wgmma_4x_to_wgmma_2x(bitwidth: usize) -> bool {
    bitwidth == 4
}

/// Source `can_relayout_wgmma_2x_to_wgmma`.
pub const fn can_relayout_wgmma_2x_to_wgmma(bitwidth: usize) -> bool {
    matches!(bitwidth, 4 | 8 | 16)
}

/// Source `tmem_native_layout`.
pub fn tmem_native_layout(
    vector_length: usize,
) -> crate::experimental::mosaic::gpu::layouts::FragmentedLayout {
    use crate::experimental::mosaic::gpu::layouts::{FragmentedLayout, WarpOrLaneDim};
    FragmentedLayout::TiledLayout {
        tiles: vec![
            vec![128, vector_length as i64],
            vec![32, vector_length as i64],
        ],
        warp_dims: vec![WarpOrLaneDim::Dim(-4)],
        lane_dims: vec![WarpOrLaneDim::Dim(-2)],
        vector_dim: -1,
    }
}

/// Source `TMEM_NATIVE_LAYOUT`.
pub fn tmem_native_layout_default() -> crate::experimental::mosaic::gpu::layouts::FragmentedLayout {
    tmem_native_layout(2)
}

/// Source `TMA_INDICES_LAYOUT`.
pub fn tma_indices_layout() -> crate::experimental::mosaic::gpu::layouts::FragmentedLayout {
    use crate::experimental::mosaic::gpu::layouts::{FragmentedLayout, Replicated, WarpOrLaneDim};
    FragmentedLayout::TiledLayout {
        tiles: vec![vec![16], vec![4]],
        warp_dims: vec![WarpOrLaneDim::Dim(-2)],
        lane_dims: vec![WarpOrLaneDim::Replicated(Replicated { times: 32 })],
        vector_dim: -1,
    }
}

/// Source `TMA_INDICES_4_LAYOUT`.
pub fn tma_indices_4_layout() -> crate::experimental::mosaic::gpu::layouts::FragmentedLayout {
    use crate::experimental::mosaic::gpu::layouts::{FragmentedLayout, Replicated, WarpOrLaneDim};
    FragmentedLayout::TiledLayout {
        tiles: vec![vec![4]],
        warp_dims: vec![WarpOrLaneDim::Replicated(Replicated { times: 4 })],
        lane_dims: vec![WarpOrLaneDim::Replicated(Replicated { times: 32 })],
        vector_dim: -1,
    }
}

impl Tiling {
    /// Source `canonicalize`: drop redundant trailing tiling actions.
    pub fn canonicalize(&self) -> Result<Self, CoreIrError> {
        if self.tiles.len() <= 1 {
            return Ok(self.clone());
        }
        let mut shape = self.tiles[0].clone();
        let mut new_tiling = vec![self.tiles[0].clone()];
        for tile in &self.tiles[1..] {
            let canonical_tile: Vec<usize> = match tile.iter().position(|&dim| dim != 1) {
                Some(index) => tile[index..].to_vec(),
                None => vec![1],
            };
            let tiled_dims = &shape[shape.len().saturating_sub(canonical_tile.len())..];
            if tiled_dims == canonical_tile.as_slice() {
                continue;
            }
            shape = canonical_tile.clone();
            new_tiling.push(canonical_tile);
        }
        Self::new(new_tiling)
    }

    /// Source `tile_strides`: strides after applying the tiling.
    pub fn tile_strides(&self, strides: &[usize]) -> Result<Vec<usize>, CoreIrError> {
        let mut strides = strides.to_vec();
        for tile in &self.tiles {
            if tile.len() > strides.len() {
                return Err(value_error("Tiling rank exceeds stride rank"));
            }
            let untiled = strides[..strides.len() - tile.len()].to_vec();
            let tiled = &strides[strides.len() - tile.len()..];
            let mut next = untiled;
            for (&stride, &tile_dim) in tiled.iter().zip(tile) {
                next.push(
                    stride
                        .checked_mul(tile_dim)
                        .ok_or_else(|| value_error("Tiled stride exceeds host limits"))?,
                );
            }
            next.extend_from_slice(tiled);
            strides = next;
        }
        Ok(strides)
    }

    /// Source `tile_dimension`: which output dims came from `dim`.
    pub fn tile_dimension(&self, dim: usize) -> Result<Vec<bool>, CoreIrError> {
        let tiling_rank = self.tiles[0].len();
        if dim >= tiling_rank {
            return Err(value_error(format!(
                "Invalid dimension {dim} for tiling {:?}",
                self.tiles
            )));
        }
        let mut strides = vec![1usize; tiling_rank];
        strides[dim] = 0;
        Ok(self
            .tile_strides(&strides)?
            .into_iter()
            .map(|stride| stride == 0)
            .collect())
    }
}

/// Source `WARP_SIZE`.
pub const WARP_SIZE: usize = 32;
/// Source `WARPS_IN_WARPGROUP` (`WARPGROUP_SIZE / WARP_SIZE`).
pub const WARPS_IN_WARPGROUP: usize = 4;

/// One partition dimension of a tiled layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayoutDim {
    /// A concrete (negative) dimension index.
    Dim(isize),
    /// A replicated dimension.
    Replicated(usize),
    /// An unreduced dimension.
    Unreduced(usize),
}

impl LayoutDim {
    fn product_term(self, min_tiled_shape: &[usize]) -> Result<usize, CoreIrError> {
        match self {
            Self::Dim(index) => {
                let normalized = usize::try_from(min_tiled_shape.len() as isize + index)
                    .map_err(|_| value_error("Dimension out of range"))?;
                min_tiled_shape
                    .get(normalized)
                    .copied()
                    .ok_or_else(|| value_error("Dimension out of range"))
            }
            Self::Replicated(times) | Self::Unreduced(times) => Ok(times),
        }
    }
}

/// Source `TiledLayout` fields validated by `__post_init__`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TiledLayoutSpec {
    /// The tiling expression.
    pub tiling: Tiling,
    /// Warp partition dimensions.
    pub warp_dims: Vec<LayoutDim>,
    /// Lane partition dimensions.
    pub lane_dims: Vec<LayoutDim>,
    /// The vectorized dimension.
    pub vector_dim: isize,
    /// The unreduced operation, when the layout has unreduced dimensions.
    pub unreduced_operation: Option<String>,
    /// Whether to enforce canonicality.
    pub check_canonical: bool,
}

/// Source `TiledLayout.__post_init__`.
pub fn validate_tiled_layout(spec: &TiledLayoutSpec) -> Result<(), CoreIrError> {
    if spec.tiling.tiles.is_empty() {
        return Err(value_error("Tiling must have at least one tile"));
    }
    let min_shape = &spec.tiling.tiles[0];
    let min_tiled_shape = spec.tiling.tile_shape(min_shape)?;
    let partitioned_warp: Vec<isize> = spec
        .warp_dims
        .iter()
        .filter_map(|dim| match dim {
            LayoutDim::Dim(index) => Some(*index),
            _ => None,
        })
        .collect();
    let partitioned_lane: Vec<isize> = spec
        .lane_dims
        .iter()
        .filter_map(|dim| match dim {
            LayoutDim::Dim(index) => Some(*index),
            _ => None,
        })
        .collect();
    let mut all_dims: Vec<isize> = partitioned_warp.clone();
    all_dims.extend(&partitioned_lane);
    all_dims.push(spec.vector_dim);
    let mut unique = all_dims.clone();
    unique.sort_unstable();
    unique.dedup();
    if unique.len() != all_dims.len() {
        return Err(value_error("Duplicate partitioning dimensions"));
    }
    let max_negative = (min_tiled_shape.len() - min_shape.len()) as isize;
    for &dim in &all_dims {
        if dim >= 0 {
            return Err(value_error("All dimensions must be negative"));
        }
        if dim < -max_negative {
            return Err(value_error("Dimension out of range"));
        }
    }
    let mut warp_product = 1usize;
    for dim in &spec.warp_dims {
        warp_product *= dim.product_term(&min_tiled_shape)?;
    }
    if warp_product != WARPS_IN_WARPGROUP {
        return Err(value_error(
            "The product of warp dims does not equal the number of warps in a warpgroup",
        ));
    }
    let mut lane_product = 1usize;
    for dim in &spec.lane_dims {
        lane_product *= dim.product_term(&min_tiled_shape)?;
    }
    if lane_product != WARP_SIZE {
        return Err(value_error(
            "The product of lane dims does not equal the warp size",
        ));
    }
    let has_unreduced = spec
        .warp_dims
        .iter()
        .chain(&spec.lane_dims)
        .any(|dim| matches!(dim, LayoutDim::Unreduced(_)));
    match (&spec.unreduced_operation, has_unreduced) {
        (Some(_), false) => {
            return Err(value_error(
                "unreduced_operation is set but layout has no unreduced dimensions",
            ));
        }
        (None, true) => {
            return Err(value_error(
                "layout has unreduced dimensions but unreduced_operation is None",
            ));
        }
        _ => {}
    }
    if spec.check_canonical {
        let canonical = spec.tiling.canonicalize()?;
        if canonical != spec.tiling {
            return Err(value_error(format!("{spec:?} is not canonical.")));
        }
    }
    Ok(())
}

fn py_tuple(values: &[usize]) -> String {
    match values {
        [] => "()".to_owned(),
        [only] => format!("({only},)"),
        _ => format!(
            "({})",
            values
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

impl std::fmt::Display for Tiling {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("Tiling(")?;
        for tile in &self.tiles {
            formatter.write_str(&py_tuple(tile))?;
        }
        formatter.write_str(")")
    }
}

impl Tiling {
    /// The rank of the base tile.
    pub fn tiling_rank(&self) -> usize {
        self.tiles.first().map(Vec::len).unwrap_or(0)
    }

    /// Source `untile_shape`: the shape before tiling.
    pub fn untile_shape(&self, shape: &[usize]) -> Result<Vec<usize>, CoreIrError> {
        let orig_shape = shape.to_vec();
        let mut shape = shape.to_vec();
        for tile in self.tiles.iter().rev() {
            let fail = || {
                value_error(format!(
                    "shape {} is not a valid result of applying tiling {self}.",
                    py_tuple(&orig_shape)
                ))
            };
            let tile_width = tile
                .len()
                .checked_mul(2)
                .ok_or_else(|| value_error("Tiling rank exceeds host limits"))?;
            if tile_width > shape.len() {
                return Err(fail());
            }
            let untiled = shape[..shape.len() - tile_width].to_vec();
            let tiled = &shape[shape.len() - tile_width..shape.len() - tile.len()];
            let tiling = &shape[shape.len() - tile.len()..];
            if tiling != tile.as_slice() {
                return Err(fail());
            }
            let mut next = untiled;
            next.extend(
                tiled
                    .iter()
                    .zip(tile)
                    .map(|(&dim, &tile_dim)| {
                        dim.checked_mul(tile_dim)
                            .ok_or_else(|| value_error("Untiled shape exceeds host limits"))
                    })
                    .collect::<Result<Vec<_>, _>>()?,
            );
            shape = next;
        }
        Ok(shape)
    }

    /// Source `remove_dimension`.
    pub fn remove_dimension(&self, dim: usize) -> Result<Self, CoreIrError> {
        let tiling_rank = self.tiling_rank();
        if dim >= tiling_rank {
            return Err(value_error(format!(
                "Invalid dimension {dim} for tiling {self}"
            )));
        }
        let mut dim_in_tile = dim as isize;
        let mut tiles = Vec::with_capacity(self.tiles.len());
        let mut last_tile_rank = self.tiles[0].len();
        for tile in &self.tiles {
            debug_assert!(last_tile_rank >= tile.len());
            dim_in_tile -= (last_tile_rank - tile.len()) as isize;
            last_tile_rank = tile.len();
            let mut tile = tile.clone();
            if dim_in_tile >= 0 {
                tile.remove(dim_in_tile as usize);
            }
            if tile.is_empty() {
                break;
            }
            tiles.push(tile);
        }
        Self::new(tiles)
    }

    /// Source `tile_indices`.
    pub fn tile_indices(&self, indices: &[usize]) -> Result<Vec<usize>, CoreIrError> {
        let mut indices = indices.to_vec();
        for tile in &self.tiles {
            if tile.len() > indices.len() || tile.contains(&0) {
                return Err(value_error("Tiling does not apply to index rank"));
            }
            let untiled = indices[..indices.len() - tile.len()].to_vec();
            let tiled = &indices[indices.len() - tile.len()..];
            let mut next = untiled;
            next.extend(
                tiled
                    .iter()
                    .zip(tile)
                    .map(|(&index, &tile_dim)| index / tile_dim),
            );
            next.extend(
                tiled
                    .iter()
                    .zip(tile)
                    .map(|(&index, &tile_dim)| index % tile_dim),
            );
            indices = next;
        }
        Ok(indices)
    }

    /// Source `untile_indices`.
    pub fn untile_indices(&self, indices: &[usize]) -> Result<Vec<usize>, CoreIrError> {
        let mut indices = indices.to_vec();
        for tile in self.tiles.iter().rev() {
            let tile_width = tile
                .len()
                .checked_mul(2)
                .ok_or_else(|| value_error("Tiling rank exceeds host limits"))?;
            if tile_width > indices.len() || tile.contains(&0) {
                return Err(value_error("Untiling does not apply to index rank"));
            }
            let untiled = indices[..indices.len() - tile_width].to_vec();
            let outer = &indices[indices.len() - tile_width..indices.len() - tile.len()];
            let inner = &indices[indices.len() - tile.len()..];
            let mut next = untiled;
            next.extend(
                outer
                    .iter()
                    .zip(inner)
                    .zip(tile)
                    .map(|((&outer, &inner), &tile_dim)| {
                        outer
                            .checked_mul(tile_dim)
                            .and_then(|value| value.checked_add(inner))
                            .ok_or_else(|| value_error("Untiled index exceeds host limits"))
                    })
                    .collect::<Result<Vec<_>, _>>()?,
            );
            indices = next;
        }
        Ok(indices)
    }
}

impl TiledLayoutSpec {
    /// Whether this layout carries a pending cross-thread reduction.
    pub fn has_unreduced_dims(&self) -> bool {
        self.unreduced_operation.is_some()
    }

    /// Negative dimensions partitioned across warps.
    pub fn partitioned_warp_dims(&self) -> Vec<isize> {
        self.warp_dims
            .iter()
            .filter_map(|dim| match dim {
                LayoutDim::Dim(index) => Some(*index),
                LayoutDim::Replicated(_) | LayoutDim::Unreduced(_) => None,
            })
            .collect()
    }

    /// Negative dimensions partitioned across lanes.
    pub fn partitioned_lane_dims(&self) -> Vec<isize> {
        self.lane_dims
            .iter()
            .filter_map(|dim| match dim {
                LayoutDim::Dim(index) => Some(*index),
                LayoutDim::Replicated(_) | LayoutDim::Unreduced(_) => None,
            })
            .collect()
    }

    /// The product of explicit replicated warp and lane dimensions.
    pub fn replication_factor(&self) -> Result<usize, CoreIrError> {
        self.warp_dims
            .iter()
            .chain(&self.lane_dims)
            .try_fold(1usize, |factor, dim| match dim {
                LayoutDim::Replicated(times) => factor
                    .checked_mul(*times)
                    .ok_or_else(|| value_error("Replication factor exceeds host limits")),
                LayoutDim::Dim(_) | LayoutDim::Unreduced(_) => Ok(factor),
            })
    }

    /// Source `base_tile_shape`: the first tiling level.
    pub fn base_tile_shape(&self) -> &[usize] {
        self.tiling.tiles.first().map(Vec::as_slice).unwrap_or(&[])
    }

    /// Source `tiled_tiling_shape`.
    pub fn tiled_tiling_shape(&self) -> Result<Vec<usize>, CoreIrError> {
        let base = self.base_tile_shape();
        let tiled = self.tiling.tile_shape(base)?;
        Ok(tiled[base.len()..].to_vec())
    }

    /// Source `tiled_tiling_rank`.
    pub fn tiled_tiling_rank(&self) -> Result<usize, CoreIrError> {
        Ok(self.tiled_tiling_shape()?.len())
    }

    /// Source `vector_length`: the tiled shape at `vector_dim`.
    pub fn vector_length(&self) -> Result<usize, CoreIrError> {
        let tiled = self.tiled_tiling_shape()?;
        let normalized = usize::try_from(tiled.len() as isize + self.vector_dim)
            .map_err(|_| value_error("Dimension out of range"))?;
        tiled
            .get(normalized)
            .copied()
            .ok_or_else(|| value_error("Dimension out of range"))
    }

    /// Source `registers_shape`.
    pub fn registers_shape(&self, shape: &[usize]) -> Result<Vec<usize>, CoreIrError> {
        let mut tiled = self.tiling.tile_shape(shape)?;
        let set_one = |tiled: &mut Vec<usize>, dim: isize| -> Result<(), CoreIrError> {
            let normalized = usize::try_from(tiled.len() as isize + dim)
                .map_err(|_| value_error("Dimension out of range"))?;
            let slot = tiled
                .get_mut(normalized)
                .ok_or_else(|| value_error("Dimension out of range"))?;
            *slot = 1;
            Ok(())
        };
        for dim in &self.warp_dims {
            if let LayoutDim::Dim(dim) = dim {
                set_one(&mut tiled, *dim)?;
            }
        }
        for dim in &self.lane_dims {
            if let LayoutDim::Dim(dim) = dim {
                set_one(&mut tiled, *dim)?;
            }
        }
        set_one(&mut tiled, self.vector_dim)?;
        Ok(tiled)
    }

    /// Return the negative tile index and position containing a dimension.
    pub fn find_dim_in_tiling(&self, dim: isize) -> Result<(isize, usize), CoreIrError> {
        if dim >= 0 {
            return Err(value_error("Tiled dimensions must be negative"));
        }
        let mut dims = 0isize;
        for (offset, tile) in self.tiling.tiles.iter().rev().enumerate() {
            dims -= tile.len() as isize;
            if dim >= dims {
                return Ok((-((offset as isize) + 1), (dim - dims) as usize));
            }
        }
        Err(value_error(format!("Dimension {dim} not found in tiling")))
    }

    /// Source `remove_dimension`: remove one logical dimension and preserve
    /// the replication metadata needed by the native reduction boundary.
    pub fn remove_dimension(
        &self,
        dim: usize,
        local_only: bool,
        op: Option<&str>,
    ) -> Result<Self, CoreIrError> {
        if dim >= self.tiling.tiling_rank() {
            return Err(value_error(format!(
                "Dimension {dim} is out of range for {self:?}"
            )));
        }
        let mut new_tiling = self.tiling.remove_dimension(dim)?;
        let tiled_shape = self.tiled_tiling_shape()?;
        let removed_dim = self.tiling.tile_dimension(dim)?;
        let mut dim_offsets = vec![0usize; removed_dim.len()];
        let mut removed_after = 0usize;
        for index in (0..removed_dim.len()).rev() {
            if removed_dim[index] {
                removed_after = removed_after
                    .checked_add(1)
                    .ok_or_else(|| value_error("Dimension offset exceeds host limits"))?;
            }
            dim_offsets[index] = removed_after;
        }

        let vector_index = normalize_negative_dim(self.vector_dim, removed_dim.len())?;
        let new_vector_dim = if removed_dim[vector_index] {
            new_tiling.tiles.push(vec![1]);
            dim_offsets.iter_mut().for_each(|offset| *offset -= 1);
            -1
        } else {
            self.vector_dim
                .checked_add(dim_offsets[vector_index] as isize)
                .ok_or_else(|| value_error("Vector dimension exceeds host limits"))?
        };

        let replace_dim = |layout_dim: LayoutDim| -> Result<LayoutDim, CoreIrError> {
            match layout_dim {
                LayoutDim::Replicated(times) => Ok(LayoutDim::Replicated(times)),
                LayoutDim::Unreduced(times) => Ok(LayoutDim::Unreduced(times)),
                LayoutDim::Dim(index) => {
                    let full_index = normalize_negative_dim(index, removed_dim.len())?;
                    let shape_index = normalize_negative_dim(index, tiled_shape.len())?;
                    if removed_dim[full_index] {
                        let size = tiled_shape[shape_index];
                        Ok(if local_only {
                            LayoutDim::Unreduced(size)
                        } else {
                            LayoutDim::Replicated(size)
                        })
                    } else {
                        Ok(LayoutDim::Dim(
                            (full_index as isize - removed_dim.len() as isize)
                                .checked_add(dim_offsets[full_index] as isize)
                                .ok_or_else(|| {
                                    value_error("Layout dimension exceeds host limits")
                                })?,
                        ))
                    }
                }
            }
        };
        let warp_dims = self
            .warp_dims
            .iter()
            .copied()
            .map(replace_dim)
            .collect::<Result<Vec<_>, _>>()?;
        let lane_dims = self
            .lane_dims
            .iter()
            .copied()
            .map(replace_dim)
            .collect::<Result<Vec<_>, _>>()?;
        let has_unreduced = warp_dims
            .iter()
            .chain(&lane_dims)
            .any(|dim| matches!(dim, LayoutDim::Unreduced(_)));
        let unreduced_operation = if has_unreduced {
            op.or(self.unreduced_operation.as_deref())
                .map(str::to_owned)
        } else {
            None
        };
        let new_spec = Self {
            tiling: new_tiling,
            warp_dims,
            lane_dims,
            vector_dim: new_vector_dim,
            unreduced_operation,
            check_canonical: false,
        };
        new_spec.canonicalize()
    }

    /// Source `reduce`: remove axes and optionally preserve a pending
    /// cross-thread reduction for a later full reduction.
    pub fn reduce(
        &self,
        axes: &[usize],
        local_only: bool,
        op: Option<&str>,
    ) -> Result<Self, CoreIrError> {
        if local_only && op.is_none() {
            return Err(value_error(
                "op must be specified for local-only reductions",
            ));
        }
        if local_only {
            if let (Some(existing), Some(requested)) = (self.unreduced_operation.as_deref(), op) {
                if existing != requested {
                    return Err(value_error(format!(
                        "Cannot partially reduce layout with op {requested:?} when it is already unreduced with respect to {existing:?}"
                    )));
                }
            }
        }
        let mut sorted_axes = axes.to_vec();
        sorted_axes.sort_unstable_by(|left, right| right.cmp(left));
        let mut reduced = self.clone();
        for axis in sorted_axes {
            reduced = reduced.remove_dimension(axis, local_only, op)?;
        }
        if !local_only && reduced.has_unreduced_dims() {
            reduced.warp_dims = reduced
                .warp_dims
                .into_iter()
                .map(|dim| match dim {
                    LayoutDim::Unreduced(times) => LayoutDim::Replicated(times),
                    other => other,
                })
                .collect();
            reduced.lane_dims = reduced
                .lane_dims
                .into_iter()
                .map(|dim| match dim {
                    LayoutDim::Unreduced(times) => LayoutDim::Replicated(times),
                    other => other,
                })
                .collect();
            reduced.unreduced_operation = None;
        }
        Ok(reduced)
    }

    /// Source `canonicalize`: remove redundant singleton dimensions from the
    /// layout metadata while retaining the logical tiling contract.
    pub fn canonicalize(&self) -> Result<Self, CoreIrError> {
        let canonical_tiling = self.tiling.canonicalize()?;
        let base_shape = self.base_tile_shape();
        let tiled_shape = self.tiled_tiling_shape()?;
        let canonical_tiled_shape =
            canonical_tiling.tile_shape(base_shape)?[base_shape.len()..].to_vec();
        let mut offset = canonical_tiled_shape.len() as isize - 1;
        let mut removed_reversed = Vec::with_capacity(tiled_shape.len());
        for &size in tiled_shape.iter().rev() {
            if offset >= 0 && size == canonical_tiled_shape[offset as usize] {
                removed_reversed.push(false);
                offset -= 1;
            } else {
                removed_reversed.push(true);
            }
        }
        if offset != -1 {
            return Err(value_error(
                "Canonical tiling is not a suffix of the layout",
            ));
        }
        removed_reversed.reverse();
        let mut dim_offsets = vec![0usize; removed_reversed.len()];
        let mut removed_after = 0usize;
        for index in (0..removed_reversed.len()).rev() {
            dim_offsets[index] = removed_after;
            if removed_reversed[index] {
                removed_after = removed_after
                    .checked_add(1)
                    .ok_or_else(|| value_error("Dimension offset exceeds host limits"))?;
            }
        }
        let map_dim = |dim: LayoutDim| -> Result<LayoutDim, CoreIrError> {
            match dim {
                LayoutDim::Dim(index) => {
                    let normalized = normalize_negative_dim(index, tiled_shape.len())?;
                    Ok(LayoutDim::Dim(
                        index
                            .checked_add(dim_offsets[normalized] as isize)
                            .ok_or_else(|| value_error("Layout dimension exceeds host limits"))?,
                    ))
                }
                other => Ok(other),
            }
        };
        let keep_dim = |dim: LayoutDim| -> Result<bool, CoreIrError> {
            match dim {
                LayoutDim::Dim(index) => {
                    let normalized = normalize_negative_dim(index, tiled_shape.len())?;
                    Ok(tiled_shape[normalized] != 1)
                }
                LayoutDim::Replicated(_) | LayoutDim::Unreduced(_) => Ok(true),
            }
        };
        let filter_dims = |dims: &[LayoutDim]| -> Result<Vec<LayoutDim>, CoreIrError> {
            dims.iter()
                .copied()
                .filter_map(|dim| match keep_dim(dim) {
                    Ok(true) => Some(map_dim(dim)),
                    Ok(false) => None,
                    Err(error) => Some(Err(error)),
                })
                .collect()
        };
        Ok(Self {
            tiling: canonical_tiling,
            warp_dims: filter_dims(&self.warp_dims)?,
            lane_dims: filter_dims(&self.lane_dims)?,
            vector_dim: match map_dim(LayoutDim::Dim(self.vector_dim))? {
                LayoutDim::Dim(index) => index,
                _ => unreachable!(),
            },
            unreduced_operation: self.unreduced_operation.clone(),
            check_canonical: false,
        })
    }

    /// Source `subdivide_tile`: insert a new tiling level after a negative
    /// tile index and duplicate affected partition dimensions.
    pub fn subdivide_tile(
        &self,
        tile_idx: isize,
        new_tile: Vec<usize>,
    ) -> Result<Self, CoreIrError> {
        if tile_idx >= -1 {
            if tile_idx != -1 {
                return Err(value_error("tile_idx must be negative"));
            }
        }
        let tile_count = self.tiling.tiles.len() as isize;
        let target = tile_count
            .checked_add(tile_idx)
            .ok_or_else(|| value_error("tile_idx is out of range"))?;
        if target < 0 || target >= tile_count {
            return Err(value_error("tile_idx is out of range"));
        }
        if new_tile.len() != self.tiling.tiles[target as usize].len() {
            return Err(value_error(
                "new_tile must have the same rank as the selected tile",
            ));
        }
        let stable_start = target as usize;
        let stable_dim_suffix: usize = self.tiling.tiles[stable_start..].iter().map(Vec::len).sum();
        let insertion = if tile_idx == -1 {
            self.tiling.tiles.len()
        } else {
            target as usize + 1
        };
        let mut new_tiles = self.tiling.tiles.clone();
        new_tiles.insert(insertion, new_tile.clone());
        let stable_boundary = -(stable_dim_suffix as isize);
        let split_boundary = stable_boundary + new_tile.len() as isize;
        if self.vector_dim < split_boundary {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::NotImplementedError,
                "Multiple vector dimensions not supported.",
            )));
        }
        let adjust = |dim: LayoutDim| -> Vec<LayoutDim> {
            match dim {
                LayoutDim::Dim(index) if index < stable_boundary => {
                    vec![LayoutDim::Dim(index - new_tile.len() as isize)]
                }
                LayoutDim::Dim(index) if index < split_boundary => vec![
                    LayoutDim::Dim(index - new_tile.len() as isize),
                    LayoutDim::Dim(index),
                ],
                other => vec![other],
            }
        };
        Ok(Self {
            tiling: Tiling::new(new_tiles)?,
            warp_dims: self.warp_dims.iter().copied().flat_map(adjust).collect(),
            lane_dims: self.lane_dims.iter().copied().flat_map(adjust).collect(),
            vector_dim: self.vector_dim,
            unreduced_operation: self.unreduced_operation.clone(),
            check_canonical: false,
        }
        .canonicalize()?)
    }
}

fn normalize_negative_dim(dim: isize, rank: usize) -> Result<usize, CoreIrError> {
    if dim >= 0 {
        return Err(value_error("All dimensions must be negative"));
    }
    let normalized = (rank as isize)
        .checked_add(dim)
        .ok_or_else(|| value_error("Dimension out of range"))?;
    if normalized < 0 {
        return Err(value_error("Dimension out of range"));
    }
    usize::try_from(normalized).map_err(|_| value_error("Dimension out of range"))
}

impl Tiling {
    /// Source `tile_nested_shape_strides`: fused tiling of nested shapes and
    /// strides.
    pub fn tile_nested_shape_strides(
        &self,
        shape: &[Vec<usize>],
        strides: &[Vec<usize>],
    ) -> Result<(Vec<Vec<usize>>, Vec<Vec<usize>>), CoreIrError> {
        if shape.len() != strides.len() {
            return Err(value_error(format!(
                "Shape {shape:?} and strides {strides:?} must have the same length"
            )));
        }
        let fail = |shape: &[Vec<usize>]| {
            value_error(format!(
                "Tiling {} does not apply to shape {shape:?}",
                self.tiles
                    .iter()
                    .map(|tile| format!("{tile:?}"))
                    .collect::<String>()
            ))
        };
        let mut shape = shape.to_vec();
        let mut strides = strides.to_vec();
        for tile in &self.tiles {
            if tile.len() > shape.len() {
                return Err(fail(&shape));
            }
            let untiled_shape = shape[..shape.len() - tile.len()].to_vec();
            let tiled_shape = &shape[shape.len() - tile.len()..];
            let untiled_strides = strides[..strides.len() - tile.len()].to_vec();
            let tiled_strides = &strides[strides.len() - tile.len()..];
            let mut major_dim_shapes: Vec<Vec<usize>> = Vec::new();
            let mut major_dim_strides: Vec<Vec<usize>> = Vec::new();
            let mut minor_dim_shapes: Vec<Vec<usize>> = Vec::new();
            let mut minor_dim_strides: Vec<Vec<usize>> = Vec::new();
            for ((tile_dim, dim_shape), dim_strides) in
                tile.iter().zip(tiled_shape).zip(tiled_strides)
            {
                let mut remaining = *tile_dim;
                let mut major_shape_rev: Vec<usize> = Vec::new();
                let mut major_stride_rev: Vec<usize> = Vec::new();
                let mut minor_shape_rev: Vec<usize> = Vec::new();
                let mut minor_stride_rev: Vec<usize> = Vec::new();
                for (&dim, &stride) in dim_shape.iter().rev().zip(dim_strides.iter().rev()) {
                    if dim < remaining {
                        if remaining % dim != 0 {
                            return Err(fail(&shape));
                        }
                        remaining /= dim;
                        minor_shape_rev.push(dim);
                        minor_stride_rev.push(stride);
                    } else if remaining != 1 {
                        if dim % remaining != 0 {
                            return Err(fail(&shape));
                        }
                        minor_shape_rev.push(remaining);
                        minor_stride_rev.push(stride);
                        if dim != remaining {
                            major_shape_rev.push(dim / remaining);
                            major_stride_rev.push(stride * remaining);
                        }
                        remaining = 1;
                    } else {
                        major_shape_rev.push(dim);
                        major_stride_rev.push(stride);
                    }
                }
                if remaining != 1 {
                    return Err(fail(&shape));
                }
                major_shape_rev.reverse();
                major_stride_rev.reverse();
                minor_shape_rev.reverse();
                minor_stride_rev.reverse();
                major_dim_shapes.push(major_shape_rev);
                major_dim_strides.push(major_stride_rev);
                minor_dim_shapes.push(minor_shape_rev);
                minor_dim_strides.push(minor_stride_rev);
            }
            let mut next_shape = untiled_shape;
            next_shape.extend(major_dim_shapes);
            next_shape.extend(minor_dim_shapes);
            shape = next_shape;
            let mut next_strides = untiled_strides;
            next_strides.extend(major_dim_strides);
            next_strides.extend(minor_dim_strides);
            strides = next_strides;
        }
        let normalize = |dims: Vec<Vec<usize>>| {
            dims.into_iter()
                .map(|dim| if dim.is_empty() { vec![1] } else { dim })
                .collect()
        };
        Ok((normalize(shape), normalize(strides)))
    }
}

/// Source `WARPGROUP_SIZE`.
pub const WARPGROUP_SIZE: usize = 128;

/// Source `WGSplatFragLayout`: a splat array (one register per thread).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WGSplatFragLayout {
    /// The logical shape.
    pub shape: Vec<usize>,
}

impl WGSplatFragLayout {
    /// Source `can_broadcast_to`.
    pub fn can_broadcast_to(&self, shape: &[usize]) -> bool {
        self.shape.len() <= shape.len()
            && self
                .shape
                .iter()
                .rev()
                .zip(shape.iter().rev())
                .all(|(&dim1, &dim2)| dim1 == dim2 || dim1 == 1)
    }

    /// Source `registers_shape`: a splat is a single scalar register.
    pub fn registers_shape(&self) -> Vec<usize> {
        Vec::new()
    }

    /// Source `shape_from_registers_shape`.
    pub fn shape_from_registers_shape(&self) -> Vec<usize> {
        self.shape.clone()
    }

    /// Source `thread_idxs`: asserts the shape and needs IR values.
    pub fn thread_idxs(&self, shape: &[usize]) -> CoreIrError {
        if shape != self.shape.as_slice() {
            return assertion_error("assert shape == self.shape");
        }
        CoreIrError::NotImplemented {
            method: "WGSplatFragLayout.thread_idxs",
        }
    }
}

/// Source `WGStridedFragLayout`: a 1-D sharding across the warpgroup.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WGStridedFragLayout {
    /// The logical shape.
    pub shape: Vec<usize>,
    /// The vector width.
    pub vec_size: usize,
}

impl WGStridedFragLayout {
    /// Source `__post_init__`.
    pub fn new(shape: Vec<usize>, vec_size: usize) -> Result<Self, CoreIrError> {
        let cardinality: usize = shape.iter().product();
        if !cardinality.is_multiple_of(vec_size * WARPGROUP_SIZE) {
            return Err(value_error(format!(
                "(WGStridedFragLayout {{ shape: {shape:?}, vec_size: {vec_size} }}, {WARPGROUP_SIZE})"
            )));
        }
        Ok(Self { shape, vec_size })
    }

    /// Source `from_shaped_type`: `None` when no strided layout applies.
    pub fn from_shaped_type(shape: &[usize], bitwidth: usize) -> Option<Self> {
        let size: usize = shape.iter().product();
        if bitwidth == 0 || !size.is_multiple_of(WARPGROUP_SIZE) {
            return None;
        }
        let max_vec_size = size / WARPGROUP_SIZE;
        let mut vec_size = (64 / bitwidth).min(max_vec_size);
        while vec_size > 0 && !size.is_multiple_of(vec_size * WARPGROUP_SIZE) {
            vec_size /= 2;
        }
        if vec_size == 0 || !(vec_size * bitwidth).is_multiple_of(8) {
            return None;
        }
        Self::new(shape.to_vec(), vec_size).ok()
    }

    /// Source `registers_shape`.
    pub fn registers_shape(&self, shape: &[usize]) -> Result<Vec<usize>, CoreIrError> {
        if shape != self.shape.as_slice() {
            return Err(value_error(format!(
                "Shape {shape:?} is not compatible with {self:?}"
            )));
        }
        let cardinality: usize = self.shape.iter().product();
        Ok(vec![cardinality / (WARPGROUP_SIZE * self.vec_size)])
    }

    /// Source `shape_from_registers_shape`.
    pub fn shape_from_registers_shape(&self) -> Vec<usize> {
        self.shape.clone()
    }
}
