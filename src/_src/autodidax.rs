//! Frontend contracts from `jax/docs/autodidax.py`.
//!
//! This tutorial module owns primitive metadata, abstract evaluation, Jaxpr
//! validation, and transformation descriptors.  Eager NumPy execution and
//! MLIR/XLA lowering stay behind the native/provider boundary.

use std::collections::{BTreeSet, HashSet};
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use num_bigint::BigInt;

use super::core::{CoreIrError, SourceError, SourceErrorClass};
use super::dtypes::DType;

fn error(class: SourceErrorClass, message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(class, message))
}

/// Source `Primitive(name)` metadata.  The tutorial's registry is closed and
/// only describes the primitives that cross this frontend boundary.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct Primitive(&'static str);

impl Primitive {
    pub const fn name(self) -> &'static str {
        self.0
    }
}

impl fmt::Display for Primitive {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.0)
    }
}

pub const ADD_P: Primitive = Primitive("add");
pub const MUL_P: Primitive = Primitive("mul");
pub const NEG_P: Primitive = Primitive("neg");
pub const SIN_P: Primitive = Primitive("sin");
pub const COS_P: Primitive = Primitive("cos");
pub const REDUCE_SUM_P: Primitive = Primitive("reduce_sum");
pub const GREATER_P: Primitive = Primitive("greater");
pub const LESS_P: Primitive = Primitive("less");
pub const TRANSPOSE_P: Primitive = Primitive("transpose");
pub const BROADCAST_P: Primitive = Primitive("broadcast");
pub const XLA_CALL_P: Primitive = Primitive("xla_call");
pub const COND_P: Primitive = Primitive("cond");

pub const PRIMITIVES: [Primitive; 12] = [
    ADD_P,
    MUL_P,
    NEG_P,
    SIN_P,
    COS_P,
    REDUCE_SUM_P,
    GREATER_P,
    LESS_P,
    TRANSPOSE_P,
    BROADCAST_P,
    XLA_CALL_P,
    COND_P,
];

pub fn primitive(name: &str) -> Option<Primitive> {
    PRIMITIVES.into_iter().find(|primitive| primitive.name() == name)
}

/// Source `ShapedArray(shape, dtype, weak_type)` used by abstract rules.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct ShapedArray {
    shape: Vec<BigInt>,
    dtype: DType,
    weak_type: bool,
}

impl ShapedArray {
    pub fn new<I, D>(shape: I, dtype: DType) -> Self
    where
        I: IntoIterator<Item = D>,
        D: Into<BigInt>,
    {
        Self {
            shape: shape.into_iter().map(Into::into).collect(),
            dtype: dtype.into(),
            weak_type: false,
        }
    }

    pub fn with_weak_type(mut self, weak_type: bool) -> Self {
        self.weak_type = weak_type;
        self
    }

    pub fn shape(&self) -> &[BigInt] {
        &self.shape
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn weak_type(&self) -> bool {
        self.weak_type
    }

    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    pub fn str_short(&self) -> String {
        let shape = self
            .shape
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(",");
        format!("{}[{shape}]", self.dtype.name())
    }

    pub fn bool_error(&self) -> CoreIrError {
        error(
            SourceErrorClass::TypeError,
            "ShapedArray can't be unambiguously converted to bool",
        )
    }
}

/// Keyword metadata passed to the source abstract-evaluation rules.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct PrimitiveParams {
    pub axis: Option<Vec<usize>>,
    pub permutation: Option<Vec<usize>>,
    pub shape: Option<Vec<BigInt>>,
    pub axes: Option<Vec<usize>>,
}

pub fn reduce_sum_params(axis: Option<&[usize]>, rank: usize) -> PrimitiveParams {
    PrimitiveParams {
        axis: Some(axis.map_or_else(|| (0..rank).collect(), ToOwned::to_owned)),
        ..PrimitiveParams::default()
    }
}

pub fn transpose_params(permutation: impl Into<Vec<usize>>) -> PrimitiveParams {
    PrimitiveParams {
        permutation: Some(permutation.into()),
        ..PrimitiveParams::default()
    }
}

pub fn broadcast_params(shape: impl Into<Vec<BigInt>>, axes: impl Into<Vec<usize>>) -> PrimitiveParams {
    PrimitiveParams {
        shape: Some(shape.into()),
        axes: Some(axes.into()),
        ..PrimitiveParams::default()
    }
}

fn arity(primitive: Primitive, inputs: &[ShapedArray], expected: usize) -> Result<(), CoreIrError> {
    if inputs.len() != expected {
        return Err(error(
            SourceErrorClass::TypeError,
            format!("{} expects {expected} inputs, got {}", primitive.name(), inputs.len()),
        ));
    }
    Ok(())
}

/// Apply a primitive's abstract rule without executing an eager kernel.
pub fn abstract_eval(
    primitive: Primitive,
    inputs: &[ShapedArray],
    params: &PrimitiveParams,
) -> Result<Vec<ShapedArray>, CoreIrError> {
    match primitive {
        ADD_P | MUL_P => {
            arity(primitive, inputs, 2)?;
            if inputs[0] != inputs[1] {
                return Err(error(
                    SourceErrorClass::TypeError,
                    "binary primitive inputs must have equal shaped types",
                ));
            }
            Ok(vec![inputs[0].clone()])
        }
        GREATER_P | LESS_P => {
            arity(primitive, inputs, 2)?;
            if inputs[0].shape != inputs[1].shape {
                return Err(error(
                    SourceErrorClass::TypeError,
                    "comparison primitive inputs must have equal shapes",
                ));
            }
            Ok(vec![ShapedArray::new(inputs[0].shape.clone(), DType::Bool)])
        }
        NEG_P | SIN_P | COS_P => {
            arity(primitive, inputs, 1)?;
            Ok(vec![inputs[0].clone()])
        }
        REDUCE_SUM_P => {
            arity(primitive, inputs, 1)?;
            let axes = params.axis.as_deref().unwrap_or(&[]);
            let axes = axes.iter().copied().collect::<BTreeSet<_>>();
            if axes.iter().any(|axis| *axis >= inputs[0].ndim()) {
                return Err(error(SourceErrorClass::IndexError, "reduce_sum axis out of bounds"));
            }
            Ok(vec![ShapedArray::new(
                inputs[0]
                    .shape
                    .iter()
                    .enumerate()
                    .filter(|(index, _)| !axes.contains(index))
                    .map(|(_, dim)| dim.clone())
                    .collect::<Vec<_>>(),
                inputs[0].dtype,
            )])
        }
        TRANSPOSE_P => {
            arity(primitive, inputs, 1)?;
            let Some(permutation) = params.permutation.as_deref() else {
                return Err(error(SourceErrorClass::TypeError, "transpose requires permutation"));
            };
            if permutation.len() != inputs[0].ndim()
                || permutation.iter().collect::<HashSet<_>>().len() != permutation.len()
                || permutation.iter().any(|axis| *axis >= inputs[0].ndim())
            {
                return Err(error(SourceErrorClass::ValueError, "invalid transpose permutation"));
            }
            Ok(vec![ShapedArray::new(
                permutation
                    .iter()
                    .map(|axis| inputs[0].shape[*axis].clone())
                    .collect::<Vec<_>>(),
                inputs[0].dtype,
            )])
        }
        BROADCAST_P => {
            arity(primitive, inputs, 1)?;
            let Some(shape) = params.shape.clone() else {
                return Err(error(SourceErrorClass::TypeError, "broadcast requires shape"));
            };
            Ok(vec![ShapedArray::new(shape, inputs[0].dtype)])
        }
        XLA_CALL_P | COND_P => Err(CoreIrError::UnsupportedProvider {
            operation: "autodidax higher-order abstract evaluation",
        }),
        _ => Err(error(SourceErrorClass::ValueError, "unknown autodidax primitive")),
    }
}

static NEXT_VAR: AtomicUsize = AtomicUsize::new(1);

/// Identity-bearing source `Var` with an abstract value.
#[derive(Clone, Debug)]
pub struct Var {
    id: usize,
    aval: ShapedArray,
}

impl Var {
    pub fn new(aval: ShapedArray) -> Self {
        Self {
            id: NEXT_VAR.fetch_add(1, Ordering::Relaxed),
            aval,
        }
    }

    pub fn aval(&self) -> &ShapedArray {
        &self.aval
    }

    pub fn allocation_id(&self) -> usize {
        self.id
    }
}

impl PartialEq for Var {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

impl Eq for Var {}

impl Hash for Var {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.id.hash(state);
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Lit {
    value_repr: String,
    aval: ShapedArray,
}

impl Lit {
    pub fn new(value_repr: impl Into<String>, aval: ShapedArray) -> Self {
        Self { value_repr: value_repr.into(), aval }
    }

    pub fn value_repr(&self) -> &str {
        &self.value_repr
    }

    pub fn aval(&self) -> &ShapedArray {
        &self.aval
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Atom {
    Var(Var),
    Lit(Lit),
}

impl Atom {
    pub fn aval(&self) -> &ShapedArray {
        match self {
            Self::Var(var) => var.aval(),
            Self::Lit(literal) => literal.aval(),
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct JaxprEqn {
    pub primitive: Primitive,
    pub inputs: Vec<Atom>,
    pub params: PrimitiveParams,
    pub out_binders: Vec<Var>,
}

struct JaxprInner {
    in_binders: Vec<Var>,
    eqns: Vec<JaxprEqn>,
    outs: Vec<Atom>,
}

/// Source Jaxpr term.  Cloning preserves source identity; construction makes
/// a fresh term, matching `Jaxpr.__eq__ = operator.is_`.
#[derive(Clone)]
pub struct Jaxpr(Arc<JaxprInner>);

impl fmt::Debug for Jaxpr {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.debug_struct("Jaxpr").field("id", &self.allocation_id()).finish()
    }
}

impl PartialEq for Jaxpr {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for Jaxpr {}

impl Jaxpr {
    pub fn new(in_binders: Vec<Var>, eqns: Vec<JaxprEqn>, outs: Vec<Atom>) -> Self {
        Self(Arc::new(JaxprInner { in_binders, eqns, outs }))
    }

    pub fn in_binders(&self) -> &[Var] {
        &self.0.in_binders
    }

    pub fn eqns(&self) -> &[JaxprEqn] {
        &self.0.eqns
    }

    pub fn outs(&self) -> &[Atom] {
        &self.0.outs
    }

    pub fn allocation_id(&self) -> usize {
        Arc::as_ptr(&self.0) as usize
    }

    pub fn typecheck(&self) -> Result<JaxprType, CoreIrError> {
        typecheck_jaxpr(self)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct JaxprType {
    pub in_types: Vec<ShapedArray>,
    pub out_types: Vec<ShapedArray>,
}

impl fmt::Display for JaxprType {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let input = self.in_types.iter().map(ShapedArray::str_short).collect::<Vec<_>>().join(", ");
        let output = self.out_types.iter().map(ShapedArray::str_short).collect::<Vec<_>>().join(", ");
        write!(formatter, "({input}) -> ({output})")
    }
}

fn typecheck_atom(env: &HashSet<Var>, atom: &Atom) -> Result<ShapedArray, CoreIrError> {
    match atom {
        Atom::Var(var) if env.contains(var) => Ok(var.aval().clone()),
        Atom::Var(_) => Err(error(SourceErrorClass::TypeError, "unbound variable")),
        Atom::Lit(literal) => Ok(literal.aval().clone()),
    }
}

/// Validate source single-assignment and abstract-evaluation invariants.
pub fn typecheck_jaxpr(jaxpr: &Jaxpr) -> Result<JaxprType, CoreIrError> {
    let mut env = HashSet::new();
    for var in jaxpr.in_binders() {
        if !env.insert(var.clone()) {
            return Err(error(SourceErrorClass::TypeError, "variable bound more than once"));
        }
    }

    for eqn in jaxpr.eqns() {
        let inputs = eqn
            .inputs
            .iter()
            .map(|atom| typecheck_atom(&env, atom))
            .collect::<Result<Vec<_>, _>>()?;
        let outputs = abstract_eval(eqn.primitive, &inputs, &eqn.params)?;
        if outputs.len() != eqn.out_binders.len() {
            return Err(error(SourceErrorClass::TypeError, "wrong number of equation outputs"));
        }
        for (actual, expected) in outputs.iter().zip(&eqn.out_binders) {
            if actual != expected.aval() {
                return Err(error(SourceErrorClass::TypeError, "equation output type mismatch"));
            }
        }
        for var in &eqn.out_binders {
            if !env.insert(var.clone()) {
                return Err(error(SourceErrorClass::TypeError, "variable bound more than once"));
            }
        }
    }

    let outs = jaxpr
        .outs()
        .iter()
        .map(|atom| typecheck_atom(&env, atom))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(JaxprType {
        in_types: jaxpr.in_binders().iter().map(|var| var.aval().clone()).collect(),
        out_types: outs,
    })
}

/// Small source-shaped builder used by the tutorial's tracing contract.
#[derive(Default)]
pub struct JaxprBuilder {
    eqns: Vec<JaxprEqn>,
}

impl JaxprBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_eqn(
        &mut self,
        primitive: Primitive,
        inputs: Vec<Atom>,
        params: PrimitiveParams,
    ) -> Result<Vec<Var>, CoreIrError> {
        let input_avals = inputs.iter().map(Atom::aval).cloned().collect::<Vec<_>>();
        let output_avals = abstract_eval(primitive, &input_avals, &params)?;
        let out_binders = output_avals.into_iter().map(Var::new).collect::<Vec<_>>();
        self.eqns.push(JaxprEqn { primitive, inputs, params, out_binders: out_binders.clone() });
        Ok(out_binders)
    }

    pub fn finish(self, in_binders: Vec<Var>, outs: Vec<Atom>) -> Result<Jaxpr, CoreIrError> {
        let jaxpr = Jaxpr::new(in_binders, self.eqns, outs);
        jaxpr.typecheck()?;
        Ok(jaxpr)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Transform {
    Jvp,
    Vjp,
    Vmap,
    Jit,
    Grad,
    Cond,
}

pub fn validate_jvp(primals: &[ShapedArray], tangents: &[ShapedArray]) -> Result<(), CoreIrError> {
    if primals.len() != tangents.len() {
        return Err(error(
            SourceErrorClass::TypeError,
            "primal and tangent rusttree structures must match",
        ));
    }
    if primals.iter().zip(tangents).any(|(primal, tangent)| primal != tangent) {
        return Err(error(SourceErrorClass::TypeError, "tangent type does not match primal type"));
    }
    Ok(())
}

pub fn validate_vjp(outputs: &[ShapedArray], cotangents: &[ShapedArray]) -> Result<(), CoreIrError> {
    if outputs.len() != cotangents.len() {
        return Err(error(
            SourceErrorClass::TypeError,
            "cotangent rusttree structure must match function output",
        ));
    }
    Ok(())
}

pub fn validate_grad(outputs: &[ShapedArray]) -> Result<(), CoreIrError> {
    if outputs.len() != 1 || outputs[0].ndim() != 0 {
        return Err(error(SourceErrorClass::TypeError, "grad requires a scalar-output function"));
    }
    Ok(())
}

pub fn validate_vmap(
    inputs: &[ShapedArray],
    in_axes: &[Option<usize>],
) -> Result<BigInt, CoreIrError> {
    if inputs.len() != in_axes.len() {
        return Err(error(SourceErrorClass::TypeError, "in_axes must match input structure"));
    }
    let mut axis_size = None;
    for (aval, axis) in inputs.iter().zip(in_axes) {
        let Some(axis) = axis else { continue };
        let Some(size) = aval.shape().get(*axis) else {
            return Err(error(SourceErrorClass::IndexError, "vmap axis out of bounds"));
        };
        if let Some(previous) = &axis_size {
            if previous != size {
                return Err(error(SourceErrorClass::ValueError, "vmap mapped axis sizes must agree"));
            }
        } else {
            axis_size = Some(size.clone());
        }
    }
    axis_size.ok_or_else(|| error(SourceErrorClass::ValueError, "vmap requires a mapped input"))
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NativeCallDescriptor {
    pub primitive: Primitive,
    pub input_types: Vec<ShapedArray>,
    pub output_types: Vec<ShapedArray>,
}

/// Build the `jit`/`xla_call` descriptor and stop at the native boundary.
pub fn jit_contract(jaxpr: &Jaxpr) -> Result<NativeCallDescriptor, CoreIrError> {
    let jaxpr_type = jaxpr.typecheck()?;
    Ok(NativeCallDescriptor {
        primitive: XLA_CALL_P,
        input_types: jaxpr_type.in_types,
        output_types: jaxpr_type.out_types,
    })
}

/// Validate both branches and operand types for the staged `cond` primitive.
pub fn validate_cond(
    predicate: &ShapedArray,
    true_jaxpr: &Jaxpr,
    false_jaxpr: &Jaxpr,
    operands: &[ShapedArray],
) -> Result<Vec<ShapedArray>, CoreIrError> {
    if predicate.ndim() != 0 || predicate.dtype() != DType::Bool {
        return Err(error(SourceErrorClass::TypeError, "cond predicate must be a scalar bool"));
    }
    let true_type = true_jaxpr.typecheck()?;
    let false_type = false_jaxpr.typecheck()?;
    if true_type != false_type || true_type.in_types != operands {
        return Err(error(SourceErrorClass::TypeError, "cond branches must have matching types"));
    }
    Ok(true_type.out_types)
}

/// Render a compact Jaxpr type contract without lowering or executing it.
pub fn jaxpr_type_repr(jaxpr: &Jaxpr) -> Result<String, CoreIrError> {
    Ok(jaxpr.typecheck()?.to_string())
}

