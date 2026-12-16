//! Source `jax._src.reduction_order`: the reduction-order DSL used by
//! `lax.reduce`, `psum` and the ring/tile order combinators.
//!
//! The port keeps the source validation and error text. `Cast::new` takes an
//! already-canonical [`DType`]; resolving dtype-like inputs (`np.dtype(...)`)
//! belongs to the dtypes slice.
//!
//! The enum `__repr__` (member names) is [`NamedEnum::name`]/`Display`. The
//! dataclass combinators (`Tile`, `Pad`, `Cast`, `Ring`, `Intrinsic`,
//! `Unordered`) expose their fields and derive Rust `Debug`, which is the
//! port's structural rendering rather than the source dataclass `repr`.

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, LazyLock, Mutex};

use super::core::{CoreIrValue, SourceError, SourceErrorClass};
use super::dtypes::DType;

fn err(class: SourceErrorClass, message: impl Into<String>) -> SourceError {
    SourceError::new(class, message)
}

/// Python `repr` for a string value.
fn str_repr(value: &str) -> String {
    format!("'{value}'")
}

/// Source `_NamedEnum`: `repr` is the member name.
pub trait NamedEnum {
    fn name(self) -> &'static str;
}

/// Source `ReductionOrder`.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum ReductionOrder {
    Unordered,
    Linear,
    Unreduced,
}

impl NamedEnum for ReductionOrder {
    fn name(self) -> &'static str {
        match self {
            Self::Unordered => "unordered",
            Self::Linear => "linear",
            Self::Unreduced => "unreduced",
        }
    }
}

/// Source `Split`.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum Split {
    Block,
    Strided,
}

impl NamedEnum for Split {
    fn name(self) -> &'static str {
        match self {
            Self::Block => "block",
            Self::Strided => "strided",
        }
    }
}

/// Source `PadVal`.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum PadVal {
    Zero,
    Absent,
}

impl NamedEnum for PadVal {
    fn name(self) -> &'static str {
        match self {
            Self::Zero => "zero",
            Self::Absent => "absent",
        }
    }
}

/// Source `RingDir`.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum RingDir {
    Asc,
    Desc,
    Bidir,
}

impl NamedEnum for RingDir {
    fn name(self) -> &'static str {
        match self {
            Self::Asc => "asc",
            Self::Desc => "desc",
            Self::Bidir => "bidir",
        }
    }
}

/// Source `Intrinsic`.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct Intrinsic {
    pub name: String,
}

impl Intrinsic {
    /// Source `Intrinsic.__post_init__`.
    pub fn new(name: impl Into<String>) -> Result<Self, SourceError> {
        let name = name.into();
        if name.is_empty() {
            return Err(err(
                SourceErrorClass::ValueError,
                format!(
                    "Intrinsic.name must be a non-empty str, got {}",
                    str_repr(&name)
                ),
            ));
        }
        Ok(Self { name })
    }
}

/// Source `Unordered`.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct Unordered {
    pub scope: Option<String>,
}

impl Unordered {
    /// Source `Unordered.__post_init__`.
    pub fn new(scope: Option<String>) -> Result<Self, SourceError> {
        if let Some(scope) = scope.as_deref()
            && scope.is_empty()
        {
            return Err(err(
                SourceErrorClass::ValueError,
                format!(
                    "Unordered.scope must be None or non-empty str, got {}",
                    str_repr(scope)
                ),
            ));
        }
        Ok(Self { scope })
    }
}

/// A normalized member of `LeafOrder | Tile | Pad | Cast | Ring | None`.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub enum Order {
    None,
    Reduction(ReductionOrder),
    Intrinsic(Intrinsic),
    Unordered(Unordered),
    Tile(Box<Tile>),
    Pad(Box<Pad>),
    Cast(Box<Cast>),
    Ring(Box<Ring>),
}

/// An order as supplied by a caller: a normalized order or a source name.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum OrderInput {
    Order(Order),
    Name(String),
}

impl From<ReductionOrder> for OrderInput {
    fn from(order: ReductionOrder) -> Self {
        Self::Order(Order::Reduction(order))
    }
}

impl From<Order> for OrderInput {
    fn from(order: Order) -> Self {
        Self::Order(order)
    }
}

/// Source `SplitKind` input: `block`, `lanes`/`strided`, or the enum.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SplitInput {
    Value(Split),
    Name(String),
}

/// Source `PadMode` input: `None`, `zero`/`absent`, or the enum.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PadModeInput {
    None,
    Value(PadVal),
    Name(String),
}

/// Source `RingDirection` input: `asc`/`desc`/`bidir`/`bidi`, or the enum.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RingDirectionInput {
    Value(RingDir),
    Name(String),
}

fn coerce_split(input: SplitInput) -> Result<Split, SourceError> {
    match input {
        SplitInput::Value(split) => Ok(split),
        SplitInput::Name(name) => match name.as_str() {
            "block" => Ok(Split::Block),
            "strided" | "lanes" => Ok(Split::Strided),
            other => Err(err(
                SourceErrorClass::ValueError,
                format!("Invalid split={}.", str_repr(other)),
            )),
        },
    }
}

fn coerce_pad(input: PadModeInput) -> Result<Option<PadVal>, SourceError> {
    match input {
        PadModeInput::None => Ok(None),
        PadModeInput::Value(pad) => Ok(Some(pad)),
        PadModeInput::Name(name) => match name.as_str() {
            "zero" => Ok(Some(PadVal::Zero)),
            "absent" => Ok(Some(PadVal::Absent)),
            other => Err(err(
                SourceErrorClass::ValueError,
                format!("Invalid pad={}.", str_repr(other)),
            )),
        },
    }
}

fn coerce_ring_dir(input: RingDirectionInput) -> Result<RingDir, SourceError> {
    match input {
        RingDirectionInput::Value(direction) => Ok(direction),
        RingDirectionInput::Name(name) => match name.as_str() {
            "asc" => Ok(RingDir::Asc),
            "desc" => Ok(RingDir::Desc),
            "bidir" | "bidi" => Ok(RingDir::Bidir),
            other => Err(err(
                SourceErrorClass::ValueError,
                format!("Invalid direction={}.", str_repr(other)),
            )),
        },
    }
}

/// Source `normalize_order`.
pub fn normalize_order(input: OrderInput) -> Result<Order, SourceError> {
    match input {
        OrderInput::Order(order) => Ok(order),
        OrderInput::Name(name) => match name.as_str() {
            "unordered" => Ok(Order::Reduction(ReductionOrder::Unordered)),
            "linear" => Ok(Order::Reduction(ReductionOrder::Linear)),
            "unreduced" => Ok(Order::Reduction(ReductionOrder::Unreduced)),
            other => Err(err(
                SourceErrorClass::ValueError,
                format!("Invalid reduction order: {}", str_repr(other)),
            )),
        },
    }
}

/// Source `is_leaf_order`.
pub fn is_leaf_order(order: &Order) -> bool {
    match order {
        Order::None | Order::Intrinsic(_) | Order::Unordered(_) => true,
        Order::Reduction(ReductionOrder::Unordered | ReductionOrder::Linear) => true,
        Order::Reduction(ReductionOrder::Unreduced)
        | Order::Tile(_)
        | Order::Pad(_)
        | Order::Cast(_)
        | Order::Ring(_) => false,
    }
}

/// Source `Tile`.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct Tile {
    pub tile: usize,
    pub inner: Order,
    pub outer: Order,
    pub split: Split,
    pub pad: Option<PadVal>,
}

impl Tile {
    /// Source `Tile.__post_init__`; defaults are `linear`/`linear`,
    /// `block` and `zero`.
    pub fn new(
        tile: usize,
        inner: OrderInput,
        outer: OrderInput,
        split: SplitInput,
        pad: PadModeInput,
    ) -> Result<Self, SourceError> {
        // Source `Tile.__post_init__` validates split, pad, inner, then outer.
        let split = coerce_split(split)?;
        let pad = coerce_pad(pad)?;
        let inner = normalize_order(inner)?;
        let outer = normalize_order(outer)?;
        Ok(Self {
            tile,
            inner,
            outer,
            split,
            pad,
        })
    }
}

/// Source `Pad`.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct Pad {
    pub multiple: usize,
    pub order: Order,
    pub pad: PadVal,
}

impl Pad {
    /// Source `Pad.__post_init__`; the pad mode cannot be `None` here.
    pub fn new(multiple: usize, order: OrderInput, pad: PadModeInput) -> Result<Self, SourceError> {
        let pad = coerce_pad(pad)?
            .ok_or_else(|| err(SourceErrorClass::ValueError, "Invalid pad=None.".to_owned()))?;
        Ok(Self {
            multiple,
            order: normalize_order(order)?,
            pad,
        })
    }
}

/// Source `Cast`.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct Cast {
    pub dtype: DType,
    pub order: Order,
}

impl Cast {
    /// Source `Cast.__post_init__` with an already-canonical dtype.
    pub fn new(dtype: DType, order: OrderInput) -> Result<Self, SourceError> {
        Ok(Self {
            dtype,
            order: normalize_order(order)?,
        })
    }
}

/// Source `Ring`.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct Ring {
    pub direction: RingDir,
    pub split_axis: Option<usize>,
}

impl Ring {
    /// Source `Ring.__post_init__`; the default direction is `bidir`.
    pub fn new(
        direction: RingDirectionInput,
        split_axis: Option<usize>,
    ) -> Result<Self, SourceError> {
        Ok(Self {
            direction: coerce_ring_dir(direction)?,
            split_axis,
        })
    }
}

/// Source `xlane`.
pub fn xlane(
    lane_order: OrderInput,
    cross_lane_order: OrderInput,
    num_lanes: usize,
    pad: PadModeInput,
) -> Result<Tile, SourceError> {
    Tile::new(
        num_lanes,
        lane_order,
        cross_lane_order,
        SplitInput::Value(Split::Strided),
        pad,
    )
}

/// Source `register_intrinsic`'s implementation signature.
pub type IntrinsicImpl =
    Arc<dyn Fn(&[CoreIrValue]) -> Result<CoreIrValue, SourceError> + Send + Sync>;

static INTRINSIC_IMPLS: LazyLock<Mutex<HashMap<String, IntrinsicImpl>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// Source `register_intrinsic`; the name is validated before registration.
pub fn register_intrinsic(name: impl Into<String>, imp: IntrinsicImpl) -> Result<(), SourceError> {
    let intrinsic = Intrinsic::new(name)?;
    INTRINSIC_IMPLS
        .lock()
        .expect("intrinsic registry lock poisoned")
        .insert(intrinsic.name, imp);
    Ok(())
}

/// Look up a registered intrinsic implementation.
pub fn get_intrinsic(name: &str) -> Option<IntrinsicImpl> {
    INTRINSIC_IMPLS
        .lock()
        .expect("intrinsic registry lock poisoned")
        .get(name)
        .cloned()
}

impl fmt::Display for ReductionOrder {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

impl fmt::Display for Split {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

impl fmt::Display for PadVal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

impl fmt::Display for RingDir {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

impl fmt::Display for Intrinsic {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.name)
    }
}
