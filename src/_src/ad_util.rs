//! Automatic differentiation zero/tangent utilities from `jax._src.ad_util`.

use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, LazyLock, Once, RwLock};

use super::core::{
    self, AbstractValueRef, CoreIrError, CoreIrValue, JaxprParams, Primitive, PrimitiveCallback,
    PrimitiveRef, SourceError, SourceErrorClass,
};
use super::traceback_util;
use super::tree_util::{self, RustTreeAuxValue};

static REGISTER_EXCLUSION_ONCE: Once = Once::new();
static REGISTER_ZERO_RUSTTREE_ONCE: Once = Once::new();

pub type RawJaxvalAdder =
    Arc<dyn Fn(&CoreIrValue, &CoreIrValue) -> Result<CoreIrValue, CoreIrError> + Send + Sync>;
pub type AvalLiker =
    Arc<dyn Fn(&AbstractValueRef) -> Result<CoreIrValue, CoreIrError> + Send + Sync>;

static RAW_JAXVAL_ADDERS: LazyLock<RwLock<HashMap<TypeId, RawJaxvalAdder>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));
static AVAL_ZEROS_LIKERS: LazyLock<RwLock<HashMap<TypeId, AvalLiker>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));
static AVAL_EMPTY_LIKERS: LazyLock<RwLock<HashMap<TypeId, AvalLiker>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));

/// The positional arguments retained by source `assert typematch(x, y),
/// (x, y)`.  Keeping the original handles matters when a provider supplies
/// identity-bearing abstract values; rendering is an explicit operation on
/// the returned [`SourceError`], rather than a replacement for its arguments.
type AddAbstractErrorArguments = (AbstractValueRef, AbstractValueRef);

fn source_error_from_core(error: CoreIrError) -> SourceError {
    match error {
        CoreIrError::Source(source) => source,
        other => {
            let class = other.source_class().unwrap_or(SourceErrorClass::TypeError);
            SourceError::new(class, other.to_string())
        }
    }
}

/// Provider seam for host-value abstractification, resharding, and HiType hooks.
pub trait AdUtilProvider: Send + Sync {
    fn typeof_val(&self, val: &CoreIrValue) -> Result<AbstractValueRef, CoreIrError>;
    fn valid_jaxtype(&self, val: &CoreIrValue) -> bool;

    fn auto_insert_reshard(
        &self,
        x: CoreIrValue,
        y: CoreIrValue,
    ) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
        Ok((x, y))
    }

    fn bind_add_jaxvals(&self, x: CoreIrValue, y: CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
        add_jaxvals_p().call_impl(&[x, y], &JaxprParams::default())
    }

    fn is_high_type(&self, aval: &AbstractValueRef) -> bool {
        aval.is_high()
    }

    fn vspace_zero(&self, _aval: &AbstractValueRef) -> Result<CoreIrValue, CoreIrError> {
        Err(CoreIrError::NotImplemented {
            method: "vspace_zero",
        })
    }
}

pub fn register_raw_jaxval_adder(type_id: TypeId, adder: RawJaxvalAdder) {
    let old = {
        let mut map = RAW_JAXVAL_ADDERS
            .write()
            .expect("raw_jaxval_adders lock poisoned");
        map.insert(type_id, adder)
    };
    drop(old);
}

pub fn register_aval_zeros_liker(type_id: TypeId, liker: AvalLiker) {
    let old = {
        let mut map = AVAL_ZEROS_LIKERS
            .write()
            .expect("aval_zeros_likers lock poisoned");
        map.insert(type_id, liker)
    };
    drop(old);
}

pub fn register_aval_empty_liker(type_id: TypeId, liker: AvalLiker) {
    let old = {
        let mut map = AVAL_EMPTY_LIKERS
            .write()
            .expect("aval_empty_likers lock poisoned");
        map.insert(type_id, liker)
    };
    drop(old);
}

static ADD_JAXVALS_P: LazyLock<Primitive> = LazyLock::new(|| {
    REGISTER_EXCLUSION_ONCE.call_once(|| {
        traceback_util::register_exclusion(file!());
    });
    let prim = Primitive::new("add_any");
    let impl_cb: PrimitiveCallback = Arc::new(|args, _| {
        if args.len() != 2 {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                "add_any expects 2 arguments",
            )));
        }
        let type_id = (&*args[0] as &dyn Any).type_id();
        let adder = RAW_JAXVAL_ADDERS
            .read()
            .expect("raw_jaxval_adders lock poisoned")
            .get(&type_id)
            .cloned()
            .ok_or_else(|| {
                CoreIrError::Source(SourceError::new(
                    SourceErrorClass::KeyError,
                    format!("missing raw_jaxval_adders entry for {:?}", type_id),
                ))
            })?;
        adder(&args[0], &args[1])
    });
    let abstract_cb: PrimitiveCallback = Arc::new(|args, _| {
        if args.len() != 2 {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                "add_any abstract_eval expects 2 arguments",
            )));
        }
        let a0 = args[0].downcast_ref::<AbstractValueRef>().ok_or_else(|| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                "expected AbstractValueRef in add_any abstract_eval",
            ))
        })?;
        let a1 = args[1].downcast_ref::<AbstractValueRef>().ok_or_else(|| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                "expected AbstractValueRef in add_any abstract_eval",
            ))
        })?;
        add_abstract(a0, a1)?;
        Ok(Arc::clone(&args[0]))
    });
    prim.def_impl(impl_cb);
    prim.def_abstract_eval(abstract_cb);
    prim
});

/// Source `ad_util.add_abstract`: validate matching abstract values and return
/// the original left abstract-value handle.
pub fn add_abstract(
    x: &AbstractValueRef,
    y: &AbstractValueRef,
) -> Result<AbstractValueRef, CoreIrError> {
    if !core::typematch(x, y, false) {
        return Err(CoreIrError::Source(SourceError::with_arguments(
            SourceErrorClass::AssertionError,
            "<deferred add_abstract assertion arguments>",
            (x.clone(), y.clone()) as AddAbstractErrorArguments,
        )));
    }
    Ok(x.clone())
}

pub fn add_jaxvals_p() -> &'static Primitive {
    &ADD_JAXVALS_P
}

pub fn add_any_p() -> &'static Primitive {
    &ADD_JAXVALS_P
}

static STOP_GRADIENT_P: LazyLock<Primitive> = LazyLock::new(|| {
    let prim = Primitive::new("stop_gradient");
    let impl_cb: PrimitiveCallback = Arc::new(|args, _| {
        if args.len() != 1 {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                "stop_gradient expects 1 argument",
            )));
        }
        Ok(Arc::clone(&args[0]))
    });
    let abstract_cb: PrimitiveCallback = Arc::new(|args, _| {
        if args.len() != 1 {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                "stop_gradient abstract_eval expects 1 argument",
            )));
        }
        Ok(Arc::clone(&args[0]))
    });
    prim.def_impl(impl_cb);
    prim.def_abstract_eval(abstract_cb);
    prim
});

pub fn stop_gradient_p() -> &'static Primitive {
    &STOP_GRADIENT_P
}

static STOP_GRADIENT_PRIM: LazyLock<PrimitiveRef> =
    LazyLock::new(|| PrimitiveRef::new(STOP_GRADIENT_P.clone()));

/// Shared `PrimitiveRef` handle for `stop_gradient_p` (`jax._src.ad_util.stop_gradient_p`).
pub fn stop_gradient_prim() -> &'static PrimitiveRef {
    &STOP_GRADIENT_PRIM
}

static ZEROS_LIKE_P: LazyLock<Primitive> = LazyLock::new(|| Primitive::new("zeros_like"));

pub fn zeros_like_p() -> &'static Primitive {
    &ZEROS_LIKE_P
}

pub fn stop_gradient_impl(
    x: CoreIrValue,
    provider: &dyn AdUtilProvider,
) -> Result<CoreIrValue, CoreIrError> {
    if !provider.valid_jaxtype(&x) {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            "stop_gradient only works on valid JAX arrays",
        )));
    }
    Ok(x)
}

pub fn add_jaxvals(
    x: CoreIrValue,
    y: CoreIrValue,
    provider: &dyn AdUtilProvider,
) -> Result<CoreIrValue, CoreIrError> {
    let ty = provider.typeof_val(&x)?;
    if provider.is_high_type(&ty) {
        return ty.vspace_add(x, y);
    }
    let (x, y) = provider.auto_insert_reshard(x, y)?;
    provider.bind_add_jaxvals(x, y)
}

pub fn zeros_like_aval(
    aval: &AbstractValueRef,
    provider: &dyn AdUtilProvider,
) -> Result<CoreIrValue, CoreIrError> {
    if provider.is_high_type(aval) {
        return provider.vspace_zero(aval);
    }
    let type_id = aval.concrete_type_id().ok_or_else(|| {
        CoreIrError::Source(SourceError::new(
            SourceErrorClass::KeyError,
            "AbstractValue does not expose concrete_type_id for zeros_like_aval",
        ))
    })?;
    let liker = AVAL_ZEROS_LIKERS
        .read()
        .expect("aval_zeros_likers lock poisoned")
        .get(&type_id)
        .cloned()
        .ok_or_else(|| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::KeyError,
                format!("missing aval_zeros_likers entry for {:?}", type_id),
            ))
        })?;
    liker(aval)
}

pub fn zeros_like_jaxval(
    val: &CoreIrValue,
    provider: &dyn AdUtilProvider,
) -> Result<CoreIrValue, CoreIrError> {
    let aval = provider.typeof_val(val)?;
    zeros_like_aval(&aval, provider)
}

pub fn empty_like_aval(
    aval: &AbstractValueRef,
    provider: &dyn AdUtilProvider,
) -> Result<CoreIrValue, CoreIrError> {
    if provider.is_high_type(aval) {
        let lo_tys = aval.lo_ty();
        let mut lowered = Vec::with_capacity(lo_tys.len());
        for lo in &lo_tys {
            lowered.push(empty_like_aval(lo, provider)?);
        }
        return aval.raise_val(&lowered);
    }
    let type_id = aval.concrete_type_id().ok_or_else(|| {
        CoreIrError::Source(SourceError::new(
            SourceErrorClass::KeyError,
            "AbstractValue does not expose concrete_type_id for empty_like_aval",
        ))
    })?;
    let liker = AVAL_EMPTY_LIKERS
        .read()
        .expect("aval_empty_likers lock poisoned")
        .get(&type_id)
        .cloned()
        .ok_or_else(|| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::KeyError,
                format!("missing aval_empty_likers entry for {:?}", type_id),
            ))
        })?;
    liker(aval)
}

/// Internal AD zero placeholder carrying its abstract value.
#[derive(Clone, Debug)]
pub struct Zero {
    pub aval: AbstractValueRef,
}

impl Zero {
    pub fn new(aval: AbstractValueRef) -> Self {
        register_zero_rusttree();
        Self { aval }
    }

    pub fn try_repr(&self) -> Result<String, SourceError> {
        Ok(format!("Zero({})", self.aval.str_short(false, false)?))
    }

    pub fn instantiate(&self, provider: &dyn AdUtilProvider) -> Result<CoreIrValue, CoreIrError> {
        zeros_like_aval(&self.aval, provider)
    }
}

/// Wrapper storing an [`AbstractValueRef`] by allocation identity for `RustTreeAuxValue`.
#[derive(Clone)]
pub struct ZeroAuxKey(pub AbstractValueRef);

impl PartialEq for ZeroAuxKey {
    fn eq(&self, other: &Self) -> bool {
        self.0.ptr_eq(&other.0)
    }
}

impl Eq for ZeroAuxKey {}

impl Hash for ZeroAuxKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.allocation_id().hash(state);
    }
}

impl fmt::Debug for ZeroAuxKey {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(
            &self
                .0
                .str_short(false, false)
                .unwrap_or_else(|_| "aval".to_owned()),
        )
    }
}

/// Register `Zero` as a 0-child custom RustTree node in all RustTree registries.
pub fn register_zero_rusttree() {
    REGISTER_ZERO_RUSTTREE_ONCE.call_once(|| {
        tree_util::register_rusttree_node(
            TypeId::of::<Zero>(),
            "Zero",
            Arc::new(|val| {
                let zero = (&**val as &dyn Any).downcast_ref::<Zero>().ok_or_else(|| {
                    SourceError::new(SourceErrorClass::TypeError, "expected Zero")
                })?;
                Ok((
                    Vec::new(),
                    RustTreeAuxValue::new(ZeroAuxKey(zero.aval.clone())),
                ))
            }),
            Arc::new(|aux, children| {
                if !children.is_empty() {
                    return Err(SourceError::new(
                        SourceErrorClass::ValueError,
                        "Zero RustTree node expects zero children",
                    ));
                }
                let key = aux.downcast_ref::<ZeroAuxKey>().ok_or_else(|| {
                    SourceError::new(SourceErrorClass::TypeError, "missing ZeroAuxKey")
                })?;
                Ok(Arc::new(Zero {
                    aval: key.0.clone(),
                }))
            }),
            None,
        )
        .expect("rusttree registration must be unique");
    });
}

pub fn instantiate(
    z: CoreIrValue,
    provider: &dyn AdUtilProvider,
) -> Result<CoreIrValue, CoreIrError> {
    if let Some(zero) = (&*z as &dyn Any).downcast_ref::<Zero>() {
        zeros_like_aval(&zero.aval, provider)
    } else {
        Ok(z)
    }
}

pub fn p2tz(
    primal_value: &CoreIrValue,
    provider: &dyn AdUtilProvider,
) -> Result<Zero, CoreIrError> {
    let aval = provider.typeof_val(primal_value)?.to_tangent_aval()?;
    Ok(Zero::new(aval))
}

pub fn p2cz(
    primal_value: &CoreIrValue,
    provider: &dyn AdUtilProvider,
) -> Result<Zero, CoreIrError> {
    let aval = provider.typeof_val(primal_value)?.to_ct_aval()?;
    Ok(Zero::new(aval))
}

pub fn a2tz(primal_aval: &AbstractValueRef) -> Result<Zero, CoreIrError> {
    Ok(Zero::new(primal_aval.to_tangent_aval()?))
}

/// User-facing symbolic zero wrapper (`SymbolicZero`).
#[derive(Clone, Debug)]
pub struct SymbolicZero {
    pub aval: AbstractValueRef,
}

impl SymbolicZero {
    pub fn new(aval: AbstractValueRef) -> Self {
        Self { aval }
    }

    pub fn repr(&self) -> &'static str {
        "SymbolicZero"
    }

    pub fn from_primal_value(
        val: &CoreIrValue,
        provider: &dyn AdUtilProvider,
    ) -> Result<Self, CoreIrError> {
        let aval = provider.typeof_val(val)?.to_tangent_aval()?;
        Ok(Self::new(aval))
    }
}

pub fn zero_from_primal(
    val: &CoreIrValue,
    symbolic_zeros: bool,
    provider: &dyn AdUtilProvider,
) -> Result<CoreIrValue, CoreIrError> {
    tree_util::tree_map(
        |args| {
            let leaf = &args[0];
            let t_aval = provider
                .typeof_val(leaf)
                .map_err(source_error_from_core)?
                .to_tangent_aval()
                .map_err(source_error_from_core)?;
            if symbolic_zeros {
                Ok(Arc::new(SymbolicZero::new(t_aval)) as CoreIrValue)
            } else {
                zeros_like_aval(&t_aval, provider).map_err(source_error_from_core)
            }
        },
        val,
        &[],
        None,
    )
    .map_err(CoreIrError::Source)
}

pub fn replace_internal_symbolic_zeros(x: CoreIrValue) -> CoreIrValue {
    if let Some(zero) = (&*x as &dyn Any).downcast_ref::<Zero>() {
        Arc::new(SymbolicZero::new(zero.aval.clone()))
    } else {
        x
    }
}

pub fn replace_rule_output_symbolic_zeros(x: CoreIrValue) -> CoreIrValue {
    if let Some(sym) = (&*x as &dyn Any).downcast_ref::<SymbolicZero>() {
        Arc::new(Zero::new(sym.aval.clone()))
    } else {
        x
    }
}
