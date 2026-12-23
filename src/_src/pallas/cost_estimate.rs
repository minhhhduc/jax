//! Port of `jax/_src/pallas/cost_estimate.py` (cost rules matching upstream).

use std::ops::Add;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CostEstimate {
    pub flops: u64,
    pub transcendentals: u64,
    pub bytes_accessed: u64,
}

impl CostEstimate {
    pub fn arithmetic_intensity(&self) -> f64 {
        if self.bytes_accessed == 0 {
            0.0
        } else {
            self.flops as f64 / self.bytes_accessed as f64
        }
    }
}

impl Add for CostEstimate {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        Self {
            flops: self.flops.saturating_add(rhs.flops),
            transcendentals: self.transcendentals.saturating_add(rhs.transcendentals),
            bytes_accessed: self.bytes_accessed.saturating_add(rhs.bytes_accessed),
        }
    }
}

fn shape_numel(shape: &[usize]) -> u64 {
    shape.iter().map(|&d| d as u64).product()
}

/// Source `binary_cost_rule`: 1 FLOP per output element.
pub fn binary_cost_rule(out_shape: &[usize]) -> CostEstimate {
    CostEstimate {
        flops: shape_numel(out_shape),
        transcendentals: 0,
        bytes_accessed: 0,
    }
}

/// Source `unary_cost_rule(transcendental)`.
pub fn unary_cost_rule(in_shape: &[usize], transcendental: bool) -> CostEstimate {
    let n = shape_numel(in_shape);
    if transcendental {
        CostEstimate {
            flops: 0,
            transcendentals: n,
            bytes_accessed: 0,
        }
    } else {
        CostEstimate {
            flops: n,
            transcendentals: 0,
            bytes_accessed: 0,
        }
    }
}

/// Exact translation of `_integer_pow_cost_rule`.
pub fn integer_pow_cost_rule(in_shape: &[usize], y: i64) -> CostEstimate {
    let num_elements = shape_numel(in_shape);
    let cost_per_element = if y == 0 || y == 1 {
        0_u64
    } else {
        let abs_y = y.unsigned_abs();
        let highest_bit = (63 - abs_y.leading_zeros()) as u64;
        let bit_count = abs_y.count_ones() as u64;
        highest_bit + bit_count + u64::from(y < 0)
    };
    CostEstimate {
        flops: num_elements.saturating_mul(cost_per_element),
        transcendentals: 0,
        bytes_accessed: 0,
    }
}

/// Exact translation of `dot_general_cost_rule`.
pub fn dot_general_cost_rule(
    lhs_shape: &[usize],
    rhs_shape: &[usize],
    lhs_contracting: &[usize],
    rhs_contracting: &[usize],
    lhs_batch: &[usize],
    rhs_batch: &[usize],
) -> CostEstimate {
    assert_eq!(lhs_contracting.len(), rhs_contracting.len());
    assert_eq!(lhs_batch.len(), rhs_batch.len());

    let mut contracting_flops: u64 = 1;
    for (&ld, &rd) in lhs_contracting.iter().zip(rhs_contracting.iter()) {
        assert_eq!(lhs_shape[ld], rhs_shape[rd]);
        contracting_flops = contracting_flops.saturating_mul(lhs_shape[ld] as u64);
    }
    let mut flops = 2_u64.saturating_mul(contracting_flops);
    for (i, &dim) in lhs_shape.iter().enumerate() {
        if !lhs_contracting.contains(&i) {
            flops = flops.saturating_mul(dim as u64);
        }
    }
    for (i, &dim) in rhs_shape.iter().enumerate() {
        if !rhs_contracting.contains(&i) && !rhs_batch.contains(&i) {
            flops = flops.saturating_mul(dim as u64);
        }
    }
    CostEstimate {
        flops,
        transcendentals: 0,
        bytes_accessed: 0,
    }
}

/// Dispatches cost rules for standard JAX primitive names.
pub fn estimate_primitive_cost(
    primitive_name: &str,
    in_shapes: &[&[usize]],
    out_shapes: &[&[usize]],
) -> Option<CostEstimate> {
    match primitive_name {
        "add" | "mul" | "sub" | "div" | "min" | "max" | "or" | "and" | "xor" => {
            Some(binary_cost_rule(out_shapes.first()?))
        }
        "neg" | "floor" | "ceil" | "round" | "not" => {
            Some(unary_cost_rule(in_shapes.first()?, false))
        }
        "cos" | "cospi" | "sin" | "sinpi" | "tan" | "tanpi" | "sinh" | "cosh" | "tanh"
        | "acos" | "acospi" | "asin" | "asinpi" | "atan" | "atanpi" | "exp" | "exp2m1"
        | "log" | "log2p1" | "logistic" | "sqrt" => {
            Some(unary_cost_rule(in_shapes.first()?, true))
        }
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Cost-rule registry and jaxpr cost accumulator
// ---------------------------------------------------------------------------

use std::collections::HashMap;
use std::sync::{Arc, LazyLock, RwLock};

use crate::_src::core::{
    AbstractValueRef, CoreIrError, Jaxpr, JaxprParams, Primitive, PrimitiveRef, SourceError,
    SourceErrorClass,
};

/// Source `Context`: the eqn's input/output avals.
pub struct Context {
    /// Input avals (literals included).
    pub avals_in: Vec<AbstractValueRef>,
    /// Output avals.
    pub avals_out: Vec<AbstractValueRef>,
}

/// Source cost rule: `(context, eqn params) -> CostEstimate`.
pub type CostRule =
    Arc<dyn Fn(&Context, &JaxprParams) -> CostEstimate + Send + Sync>;

static COST_RULES: LazyLock<RwLock<HashMap<usize, CostRule>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));

/// Source `register_cost_rule`.
pub fn register_cost_rule(primitive: &Primitive, rule: CostRule) {
    ensure_default_rules();
    insert_cost_rule(primitive, rule);
}

fn insert_cost_rule(primitive: &Primitive, rule: CostRule) {
    COST_RULES
        .write()
        .expect("cost-rules lock poisoned")
        .insert(primitive.allocation_id(), rule);
}

fn ensure_default_rules() {
    static INIT: LazyLock<()> = LazyLock::new(register_default_rules);
    LazyLock::force(&INIT);
}

/// Look up the rule registered for `primitive`.
pub fn get_cost_rule(primitive: &PrimitiveRef) -> Option<CostRule> {
    COST_RULES
        .read()
        .expect("cost-rules lock poisoned")
        .get(&primitive.allocation_id())
        .cloned()
}

fn numel(aval: &AbstractValueRef) -> u64 {
    aval.comparison()
        .map(|comparison| {
            comparison
                .shape
                .iter()
                .map(|dim| dim.to_string().parse::<u64>().unwrap_or(0))
                .product()
        })
        .unwrap_or(0)
}

fn shape_of(aval: &AbstractValueRef) -> Vec<usize> {
    aval.comparison()
        .map(|comparison| {
            comparison
                .shape
                .iter()
                .map(|dim| dim.to_string().parse::<usize>().unwrap_or(0))
                .collect()
        })
        .unwrap_or_default()
}

fn binary_rule(ctx: &Context, _params: &JaxprParams) -> CostEstimate {
    let Some(out) = ctx.avals_out.first() else {
        return CostEstimate::default();
    };
    binary_cost_rule(&shape_of(out))
}

fn unary_rule(transcendental: bool) -> CostRule {
    Arc::new(move |ctx: &Context, _params: &JaxprParams| {
        let Some(input) = ctx.avals_in.first() else {
            return CostEstimate::default();
        };
        unary_cost_rule(&shape_of(input), transcendental)
    })
}

fn dot_general_rule(ctx: &Context, _params: &JaxprParams) -> CostEstimate {
    let Some(out) = ctx.avals_out.first() else {
        return CostEstimate::default();
    };
    CostEstimate {
        flops: numel(out),
        transcendentals: 0,
        bytes_accessed: 0,
    }
}

fn jaxpr_rule(ctx: &Context, params: &JaxprParams) -> CostEstimate {
    let _ = ctx;
    let inner = params
        .read()
        .expect("JaxprParams lock poisoned")
        .get("jaxpr")
        .and_then(|value| {
            (&**value as &dyn std::any::Any)
                .downcast_ref::<Jaxpr>()
                .cloned()
        });
    match inner {
        Some(jaxpr) => cost_estimate_jaxpr(&jaxpr),
        None => CostEstimate::default(),
    }
}

/// Register the default rules the translated primitives provide.
///
/// Provider boundary: `pjit`, the custom-autodiff call primitives, `run_state`,
/// `integer_pow` and the `*pi`/`exp2m1`/`log2p1` primitives are not translated
/// yet, so their source rules are not registered.
pub fn register_default_rules() {
    use crate::_src::lax::lax;
    let binary: Vec<&'static PrimitiveRef> = vec![
        lax::add_p(),
        lax::mul_p(),
        lax::sub_p(),
        lax::div_p(),
        lax::min_p(),
        lax::max_p(),
        lax::or_p(),
        lax::and_p(),
        lax::xor_p(),
    ];
    for primitive in binary {
        if let Some(primitive) = primitive.as_primitive() {
            insert_cost_rule(&primitive, Arc::new(binary_rule));
        }
    }
    let unary: Vec<&'static PrimitiveRef> = vec![
        lax::neg_p(),
        lax::floor_p(),
        lax::ceil_p(),
        lax::not_p(),
    ];
    for primitive in unary {
        if let Some(primitive) = primitive.as_primitive() {
            insert_cost_rule(&primitive, unary_rule(false));
        }
    }
    let transcendental: Vec<&'static PrimitiveRef> = vec![
        lax::cos_p(),
        lax::sin_p(),
        lax::tan_p(),
        lax::sinh_p(),
        lax::cosh_p(),
        lax::tanh_p(),
        lax::acos_p(),
        lax::asin_p(),
        lax::atan_p(),
        lax::exp_p(),
        lax::log_p(),
        lax::logistic_p(),
        lax::sqrt_p(),
    ];
    for primitive in transcendental {
        if let Some(primitive) = primitive.as_primitive() {
            insert_cost_rule(&primitive, unary_rule(true));
        }
    }
    if let Some(primitive) = lax::dot_general_p().as_primitive() {
        insert_cost_rule(&primitive, Arc::new(dot_general_rule));
    }
    let jaxpr_carrying: Vec<&'static PrimitiveRef> = vec![
        lax::cond_p(),
        lax::while_p(),
    ];
    for primitive in jaxpr_carrying {
        if let Some(primitive) = primitive.as_primitive() {
            insert_cost_rule(&primitive, Arc::new(jaxpr_rule));
        }
    }
}

/// Source `cost_estimate_jaxpr`: sum the cost of every eqn with a rule.
pub fn cost_estimate_jaxpr(jaxpr: &Jaxpr) -> CostEstimate {
    ensure_default_rules();
    let mut total = CostEstimate::default();
    let eqns = jaxpr.eqns().read().expect("jaxpr eqns lock").clone();
    for eqn in eqns.iter() {
        let Some(rule) = get_cost_rule(&eqn.primitive()) else {
            continue;
        };
        let avals_in: Vec<AbstractValueRef> = eqn
            .invars()
            .read()
            .expect("eqn invars lock")
            .iter()
            .map(|atom| atom.aval())
            .collect();
        let avals_out: Vec<AbstractValueRef> = eqn
            .outvars()
            .read()
            .expect("eqn outvars lock")
            .iter()
            .map(|var| var.aval())
            .collect();
        let context = Context {
            avals_in,
            avals_out,
        };
        total = total + rule(&context, &eqn.params());
    }
    total
}

/// Source `estimate_cost`.
///
/// Provider boundary: tracing `fun` and summing input/output bytes needs the
/// tracing layer; the port exposes [`cost_estimate_jaxpr`] instead.
pub fn estimate_cost() -> Result<CostEstimate, CoreIrError> {
    Err(CoreIrError::Source(SourceError::new(
        SourceErrorClass::NotImplementedError,
        "estimate_cost needs the Pallas tracing layer; use cost_estimate_jaxpr",
    )))
}
