//! Front-end translation of `jax/experimental/mosaic/gpu/constraints.py`.

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::experimental::mosaic::gpu::layouts::FragmentedLayout;

pub const MODULE_KIND: &str = "mosaic_gpu_constraints";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemorySpace {
    Reg,
    Smem,
    Tmem,
}

impl std::fmt::Display for MemorySpace {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::Reg => "REG",
            Self::Smem => "SMEM",
            Self::Tmem => "TMEM",
        })
    }
}

/// A symbolic layout-constraint variable.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Variable {
    pub key: String,
    pub shape: Vec<usize>,
    pub memory_space: MemorySpace,
}

impl Variable {
    pub fn new(key: impl Into<String>, shape: Vec<usize>, memory_space: MemorySpace) -> Self {
        Self {
            key: key.into(),
            shape,
            memory_space,
        }
    }
}

impl std::fmt::Display for Variable {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "V({})", self.key)
    }
}

/// A known register layout constant.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegisterLayout {
    pub value: FragmentedLayout,
}

/// A known TMEM layout descriptor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TmemLayout {
    pub value: FragmentedLayout,
}

/// Shared-memory transforms matching `SMEMTransforms`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SmemTransforms {
    pub tiling: Option<Vec<usize>>,
    pub swizzle: Option<usize>,
}

impl SmemTransforms {
    pub fn new(tiling: Option<Vec<usize>>, swizzle: Option<usize>) -> Result<Self, CoreIrError> {
        if let Some(s) = swizzle
            && !matches!(s, 32 | 64 | 128)
        {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                format!("Swizzle {s} is not supported. Only 32, 64 and 128 are accepted."),
            )));
        }
        Ok(Self { tiling, swizzle })
    }
}

impl std::fmt::Display for SmemTransforms {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "C({:?}, {:?})", self.tiling, self.swizzle)
    }
}

/// A layout constant assigned to a constraint variable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Constant {
    RegisterLayout(RegisterLayout),
    TmemLayout(TmemLayout),
    SmemTransforms(SmemTransforms),
}

/// A layout expression before constraint reduction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Expression {
    Variable(Variable),
    Constant(Constant),
    Reduce(Box<Reduce>),
    Reshape(Box<Reshape>),
    Transpose(Box<Transpose>),
    CollapseShape(Box<CollapseShape>),
}

/// A reduction expression over an input layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reduce {
    pub expression: Expression,
    pub axes: Vec<usize>,
    pub rank: usize,
    pub keep_dims: bool,
}

impl Reduce {
    pub fn new(
        expression: Expression,
        axes: Vec<usize>,
        rank: usize,
        keep_dims: bool,
    ) -> Result<Self, CoreIrError> {
        if axes.is_empty() || axes.windows(2).any(|pair| pair[0] > pair[1]) {
            return Err(value_error("Reduce axes must be non-empty and sorted"));
        }
        Ok(Self {
            expression,
            axes,
            rank,
            keep_dims,
        })
    }
}

/// A shape-preserving layout reshape.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reshape {
    pub expression: Expression,
    pub source_shape: Vec<usize>,
    pub target_shape: Vec<usize>,
}

impl Reshape {
    pub fn new(expression: Expression, source_shape: Vec<usize>, target_shape: Vec<usize>) -> Self {
        Self {
            expression,
            source_shape,
            target_shape,
        }
    }
}

/// A layout transpose.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Transpose {
    pub expression: Expression,
    pub permutation: Vec<usize>,
}

impl Transpose {
    pub fn new(expression: Expression, permutation: Vec<usize>) -> Result<Self, CoreIrError> {
        let mut sorted = permutation.clone();
        sorted.sort_unstable();
        if sorted != (0..permutation.len()).collect::<Vec<_>>() {
            return Err(value_error(format!("Invalid permutation {permutation:?}")));
        }
        Ok(Self {
            expression,
            permutation,
        })
    }
}

/// A contiguous reassociation of dimensions into a lower-rank shape.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CollapseShape {
    pub expression: Expression,
    pub source_shape: Vec<usize>,
    pub reassociation: Vec<usize>,
}

impl CollapseShape {
    pub fn new(
        expression: Expression,
        source_shape: Vec<usize>,
        reassociation: Vec<usize>,
    ) -> Result<Self, CoreIrError> {
        if reassociation.iter().any(|&count| count == 0)
            || reassociation.iter().sum::<usize>() != source_shape.len()
        {
            return Err(value_error(format!(
                "Invalid reassociation {reassociation:?} for source rank {}",
                source_shape.len()
            )));
        }
        Ok(Self {
            expression,
            source_shape,
            reassociation,
        })
    }
}

/// Result of reducing an expression against known variable assignments.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Unsatisfiable;

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn reduce_transpose(
    transpose: &Transpose,
    assignments: &std::collections::HashMap<Variable, Constant>,
) -> Result<Expression, Unsatisfiable> {
    let expression = reduce_expression(&transpose.expression, assignments)?;
    let Expression::Constant(Constant::SmemTransforms(transforms)) = &expression else {
        return Ok(Expression::Transpose(Box::new(Transpose {
            expression,
            permutation: transpose.permutation.clone(),
        })));
    };
    let Some(tiling) = &transforms.tiling else {
        return Ok(Expression::Constant(Constant::SmemTransforms(
            transforms.clone(),
        )));
    };
    if tiling.len() > transpose.permutation.len() {
        return Err(Unsatisfiable);
    }
    let offset = transpose.permutation.len() - tiling.len();
    let trailing = &transpose.permutation[transpose.permutation.len() - tiling.len()..];
    if trailing.iter().any(|&dim| dim < offset) {
        return Err(Unsatisfiable);
    }
    let new_tiling = trailing.iter().map(|&dim| tiling[dim - offset]).collect();
    Ok(Expression::Constant(Constant::SmemTransforms(
        SmemTransforms {
            tiling: Some(new_tiling),
            swizzle: transforms.swizzle,
        },
    )))
}

/// Reduce known variables while retaining unsupported layout operations for the
/// native lowering layer.
pub fn reduce_expression(
    expression: &Expression,
    assignments: &std::collections::HashMap<Variable, Constant>,
) -> Result<Expression, Unsatisfiable> {
    match expression {
        Expression::Variable(variable) => Ok(assignments.get(variable).cloned().map_or_else(
            || Expression::Variable(variable.clone()),
            Expression::Constant,
        )),
        Expression::Constant(constant) => Ok(Expression::Constant(constant.clone())),
        Expression::Transpose(transpose) => reduce_transpose(transpose, assignments),
        Expression::Reduce(reduce) => Ok(Expression::Reduce(Box::new(Reduce {
            expression: reduce_expression(&reduce.expression, assignments)?,
            axes: reduce.axes.clone(),
            rank: reduce.rank,
            keep_dims: reduce.keep_dims,
        }))),
        Expression::Reshape(reshape) => Ok(Expression::Reshape(Box::new(Reshape {
            expression: reduce_expression(&reshape.expression, assignments)?,
            source_shape: reshape.source_shape.clone(),
            target_shape: reshape.target_shape.clone(),
        }))),
        Expression::CollapseShape(collapse) => {
            Ok(Expression::CollapseShape(Box::new(CollapseShape {
                expression: reduce_expression(&collapse.expression, assignments)?,
                source_shape: collapse.source_shape.clone(),
                reassociation: collapse.reassociation.clone(),
            })))
        }
    }
}

/// A native-independent layout constraint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Constraint {
    AlwaysTrue,
    Equals {
        lhs: Expression,
        rhs: Expression,
    },
    Divides {
        expression: Expression,
        tiling_multiple: Vec<usize>,
    },
    MinorDimDivisibleBy {
        expression: Expression,
        divisor: usize,
    },
    OneOf {
        expression: Expression,
        allowed: Vec<Constant>,
    },
}

impl Constraint {
    /// Canonicalize identity and singleton constraints without solving them.
    pub fn canonicalize(self) -> Self {
        match self {
            Self::Equals { lhs, rhs } if lhs == rhs => Self::AlwaysTrue,
            Self::OneOf {
                expression,
                mut allowed,
            } => {
                let mut deduplicated = Vec::with_capacity(allowed.len());
                for constant in allowed.drain(..) {
                    if !deduplicated.contains(&constant) {
                        deduplicated.push(constant);
                    }
                }
                if deduplicated.len() == 1 {
                    Self::Equals {
                        lhs: expression,
                        rhs: Expression::Constant(deduplicated.remove(0)),
                    }
                    .canonicalize()
                } else {
                    Self::OneOf {
                        expression,
                        allowed: deduplicated,
                    }
                }
            }
            constraint => constraint,
        }
    }

    /// Evaluate a fully constant constraint; unknown expressions return `None`.
    pub fn holds(&self) -> Result<Option<bool>, CoreIrError> {
        match self {
            Self::AlwaysTrue => Ok(Some(true)),
            Self::Equals { lhs, rhs } => match (lhs, rhs) {
                (Expression::Constant(left), Expression::Constant(right)) => {
                    Ok(Some(left == right))
                }
                _ => Ok(None),
            },
            Self::Divides {
                expression,
                tiling_multiple,
            } => {
                let Some(constant) = expression.constant() else {
                    return Ok(None);
                };
                let Some(tiling) = constraint_tiling(constant)? else {
                    return Ok(Some(true));
                };
                if tiling.len() > tiling_multiple.len() {
                    return Ok(Some(false));
                }
                Ok(Some(
                    tiling
                        .iter()
                        .rev()
                        .zip(tiling_multiple.iter().rev())
                        .all(|(&size, &multiple)| size != 0 && multiple % size == 0),
                ))
            }
            Self::MinorDimDivisibleBy {
                expression,
                divisor,
            } => {
                if *divisor == 0 {
                    return Err(value_error("divisor must be non-zero"));
                }
                let Some(constant) = expression.constant() else {
                    return Ok(None);
                };
                let Some(tiling) = smem_tiling(constant)? else {
                    return Err(value_error("MinorDimDivisibleBy requires SMEM transforms"));
                };
                Ok(Some(tiling.last().map_or(true, |size| size % divisor == 0)))
            }
            Self::OneOf {
                expression,
                allowed,
            } => match expression {
                Expression::Constant(constant) => Ok(Some(allowed.contains(constant))),
                Expression::Variable(_) => Ok(None),
                _ => Ok(None),
            },
        }
    }
}

impl Expression {
    fn constant(&self) -> Option<&Constant> {
        match self {
            Self::Constant(constant) => Some(constant),
            _ => None,
        }
    }
}

fn smem_tiling(constant: &Constant) -> Result<Option<Vec<usize>>, CoreIrError> {
    match constant {
        Constant::SmemTransforms(transforms) => Ok(transforms.tiling.clone()),
        Constant::RegisterLayout(_) | Constant::TmemLayout(_) => Ok(None),
    }
}

fn constraint_tiling(constant: &Constant) -> Result<Option<Vec<usize>>, CoreIrError> {
    match constant {
        Constant::SmemTransforms(transforms) => Ok(transforms.tiling.clone()),
        Constant::RegisterLayout(layout) => layout_tiling(&layout.value),
        Constant::TmemLayout(layout) => layout_tiling(&layout.value),
    }
}

fn layout_tiling(layout: &FragmentedLayout) -> Result<Option<Vec<usize>>, CoreIrError> {
    let FragmentedLayout::TiledLayout { tiles, .. } = layout else {
        return Ok(None);
    };
    let Some(tile) = tiles.first() else {
        return Ok(Some(Vec::new()));
    };
    tile.iter()
        .map(|&size| {
            usize::try_from(size)
                .map_err(|_| value_error("layout tile dimensions must be non-negative"))
        })
        .collect::<Result<Vec<_>, _>>()
        .map(Some)
}

/// Reduce all expressions in a constraint against known assignments.
pub fn reduce_constraint(
    constraint: &Constraint,
    assignments: &std::collections::HashMap<Variable, Constant>,
) -> Result<Constraint, Unsatisfiable> {
    let reduced = match constraint {
        Constraint::AlwaysTrue => Constraint::AlwaysTrue,
        Constraint::Equals { lhs, rhs } => Constraint::Equals {
            lhs: reduce_expression(lhs, assignments)?,
            rhs: reduce_expression(rhs, assignments)?,
        },
        Constraint::Divides {
            expression,
            tiling_multiple,
        } => Constraint::Divides {
            expression: reduce_expression(expression, assignments)?,
            tiling_multiple: tiling_multiple.clone(),
        },
        Constraint::MinorDimDivisibleBy {
            expression,
            divisor,
        } => Constraint::MinorDimDivisibleBy {
            expression: reduce_expression(expression, assignments)?,
            divisor: *divisor,
        },
        Constraint::OneOf {
            expression,
            allowed,
        } => Constraint::OneOf {
            expression: reduce_expression(expression, assignments)?,
            allowed: allowed.clone(),
        },
    };
    Ok(reduced.canonicalize())
}

/// A constraint system containing variable assignments and residual rules.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConstraintSystem {
    pub assignments: std::collections::HashMap<Variable, Constant>,
    pub constraints: Vec<Constraint>,
}

impl ConstraintSystem {
    pub fn new(
        assignments: std::collections::HashMap<Variable, Constant>,
        constraints: Vec<Constraint>,
    ) -> Self {
        Self {
            assignments,
            constraints,
        }
    }

    /// Return free variables in first-seen constraint order.
    pub fn unknowns(&self) -> Vec<Variable> {
        let mut variables = Vec::new();
        for constraint in &self.constraints {
            constraint.variables(&mut variables);
        }
        variables
            .into_iter()
            .filter(|variable| !self.assignments.contains_key(variable))
            .collect()
    }

    /// Combine two systems, rejecting conflicting assignments.
    pub fn merge(self, other: Self) -> Result<Self, Unsatisfiable> {
        let mut assignments = self.assignments;
        for (variable, constant) in other.assignments {
            if let Some(existing) = assignments.get(&variable)
                && existing != &constant
            {
                return Err(Unsatisfiable);
            }
            assignments.insert(variable, constant);
        }
        let mut constraints = self.constraints;
        constraints.extend(other.constraints);
        Ok(Self {
            assignments,
            constraints,
        })
    }

    /// Reduce assignments and remove constraints that now hold.
    pub fn reduce(mut self) -> Result<Self, Unsatisfiable> {
        loop {
            let old_constraints = self.constraints.clone();
            let mut assignments = self.assignments.clone();
            let mut constraints = Vec::new();
            let mut changed = false;
            for original in &old_constraints {
                let reduced = reduce_constraint(original, &assignments)?;
                match reduced {
                    Constraint::Equals {
                        lhs: Expression::Variable(variable),
                        rhs: Expression::Constant(constant),
                    }
                    | Constraint::Equals {
                        lhs: Expression::Constant(constant),
                        rhs: Expression::Variable(variable),
                    } => {
                        if !is_valid_assignment(&variable, &constant) {
                            return Err(Unsatisfiable);
                        }
                        if let Some(existing) = assignments.get(&variable)
                            && existing != &constant
                        {
                            return Err(Unsatisfiable);
                        }
                        assignments.insert(variable, constant);
                        changed = true;
                    }
                    reduced => match reduced.holds() {
                        Ok(Some(true)) => changed = true,
                        Ok(Some(false)) | Err(_) => return Err(Unsatisfiable),
                        Ok(None) => {
                            changed |= reduced != *original;
                            constraints.push(reduced);
                        }
                    },
                }
            }
            if !changed {
                return Ok(Self {
                    assignments,
                    constraints,
                });
            }
            self = Self {
                assignments,
                constraints,
            };
        }
    }
}

impl Constraint {
    fn variables(&self, output: &mut Vec<Variable>) {
        let mut add_expression = |expression: &Expression| expression.variables(output);
        match self {
            Self::AlwaysTrue => {}
            Self::Equals { lhs, rhs } => {
                add_expression(lhs);
                add_expression(rhs);
            }
            Self::Divides { expression, .. }
            | Self::MinorDimDivisibleBy { expression, .. }
            | Self::OneOf { expression, .. } => add_expression(expression),
        }
    }
}

impl Expression {
    fn variables(&self, output: &mut Vec<Variable>) {
        match self {
            Self::Variable(variable) => {
                if !output.contains(variable) {
                    output.push(variable.clone());
                }
            }
            Self::Constant(_) => {}
            Self::Reduce(expression) => expression.expression.variables(output),
            Self::Reshape(expression) => expression.expression.variables(output),
            Self::Transpose(expression) => expression.expression.variables(output),
            Self::CollapseShape(expression) => expression.expression.variables(output),
        }
    }
}

/// Check whether a layout constant is compatible with a variable's memory and shape.
pub fn is_valid_assignment(variable: &Variable, constant: &Constant) -> bool {
    match (variable.memory_space, constant) {
        (MemorySpace::Reg, Constant::RegisterLayout(layout)) => match &layout.value {
            FragmentedLayout::WGSplatFragLayout { shape }
            | FragmentedLayout::WGStridedFragLayout { shape, .. } => {
                same_shape(&variable.shape, shape)
            }
            FragmentedLayout::TiledLayout { tiles, .. } => {
                tiled_shape_accepts(&variable.shape, tiles)
            }
            FragmentedLayout::Named(_) => false,
        },
        (MemorySpace::Smem, Constant::SmemTransforms(transforms)) => {
            transforms.tiling.as_ref().map_or(true, |tiling| {
                !tiling.is_empty()
                    && tiling.len() <= variable.shape.len()
                    && variable.shape[variable.shape.len() - tiling.len()..]
                        .iter()
                        .zip(tiling)
                        .all(|(&shape, &tile)| tile != 0 && shape % tile == 0)
            })
        }
        (MemorySpace::Tmem, Constant::TmemLayout(layout)) => match &layout.value {
            FragmentedLayout::TiledLayout { tiles, .. } => {
                tiled_shape_accepts(&variable.shape, tiles)
            }
            _ => false,
        },
        _ => false,
    }
}

fn same_shape(shape: &[usize], layout_shape: &[i64]) -> bool {
    shape.len() == layout_shape.len()
        && shape
            .iter()
            .zip(layout_shape)
            .all(|(&actual, &expected)| i64::try_from(actual).ok() == Some(expected))
}

fn tiled_shape_accepts(shape: &[usize], tiles: &[Vec<i64>]) -> bool {
    let Some(tile) = tiles.first() else {
        return false;
    };
    tile.len() <= shape.len()
        && shape[shape.len() - tile.len()..]
            .iter()
            .zip(tile)
            .all(|(&actual, &expected)| {
                usize::try_from(expected).is_ok_and(|tile| tile != 0 && actual % tile == 0)
            })
}
