//! Source `jax._src.partition_spec`: `PartitionSpec` (`P`) and the unreduced
//! axis metadata.
//!
//! Native `_jax.canonicalize_partition(s)` is not part of this port, so the
//! canonical form is implemented here from the pinned
//! `jaxlib/partition_spec.cc` rules: a falsy partition is `None`, a
//! single-element tuple unwraps to its element, a list becomes a tuple, and a
//! multi-element tuple stays a tuple of axis names.
//!
//! Mesh axis names are represented as `String`, matching the ported mesh
//! contract (`AxisData::explicit_mesh_axis`, `mesh_utils`). Python also accepts
//! other hashable names; that narrowing is recorded here and not guessed at
//! runtime.
//!
//! Python's `UnconstrainedSingleton`, pickle hooks (`__reduce__`,
//! `__getnewargs_ex__`) and `__init_subclass__` prohibition have no Rust
//! counterparts: the sentinel is [`Partition::Unconstrained`], pickling does not
//! exist, and the type cannot be subclassed. `new_args_ex` exposes the
//! constructor arguments the pickle hook carries.

use std::collections::{BTreeSet, HashMap};
use std::sync::{Arc, Mutex, Weak};

use super::core::{SourceError, SourceErrorClass};

/// One canonical partition entry.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub enum Partition {
    /// No sharding constraint for this dimension.
    None,
    /// The source `PartitionSpec.UNCONSTRAINED` sentinel.
    Unconstrained,
    /// A single mesh axis.
    Axis(String),
    /// Two or more mesh axes; the canonical form of a length-one tuple is
    /// [`Partition::Axis`].
    Axes(Vec<String>),
}

/// A partition entry as supplied by a caller.
pub enum PartitionInput {
    None,
    Unconstrained,
    /// A single axis name (or a falsy value, canonicalized to `None`).
    Axis(String),
    /// A tuple/list of axis names.
    Axes(Vec<String>),
}

/// Source `UnreducedKind`.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[repr(u8)]
pub enum UnreducedKind {
    Sum = 1,
    Max = 2,
    Min = 3,
}

impl UnreducedKind {
    /// Source `UnreducedKind.sum`.
    #[allow(non_upper_case_globals)]
    pub const sum: Self = Self::Sum;

    /// Source `UnreducedKind.max`.
    #[allow(non_upper_case_globals)]
    pub const max: Self = Self::Max;

    /// Source `UnreducedKind.min`.
    #[allow(non_upper_case_globals)]
    pub const min: Self = Self::Min;

    /// Source `enum.value`.
    pub const fn value(self) -> u8 {
        self as u8
    }

    /// Source `enum.name`.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Sum => "sum",
            Self::Max => "max",
            Self::Min => "min",
        }
    }
}

/// Source `_jax.canonicalize_partition`.
pub fn canonicalize_partition(input: PartitionInput) -> Partition {
    match input {
        PartitionInput::None => Partition::None,
        PartitionInput::Unconstrained => Partition::Unconstrained,
        PartitionInput::Axis(name) => {
            if name.is_empty() {
                // The native helper canonicalizes falsy partitions to None.
                Partition::None
            } else {
                Partition::Axis(name)
            }
        }
        PartitionInput::Axes(names) => match names.len() {
            0 => Partition::None,
            // The native helper returns the element unchanged, so a falsy
            // single element is not re-canonicalized.
            1 => Partition::Axis(names.into_iter().next().expect("length checked")),
            _ => Partition::Axes(names),
        },
    }
}

/// Source `_jax.canonicalize_partitions`.
pub fn canonicalize_partitions(inputs: Vec<PartitionInput>) -> Vec<Partition> {
    inputs.into_iter().map(canonicalize_partition).collect()
}

fn axis_names(partition: &Partition) -> Vec<String> {
    match partition {
        Partition::None | Partition::Unconstrained => Vec::new(),
        Partition::Axis(name) => vec![name.clone()],
        Partition::Axes(names) => names.clone(),
    }
}

/// Source Python `repr` for one partition entry.
fn partition_repr(partition: &Partition) -> String {
    match partition {
        Partition::None => "None".to_owned(),
        Partition::Unconstrained => "UNCONSTRAINED".to_owned(),
        Partition::Axis(name) => format!("'{name}'"),
        Partition::Axes(names) => {
            let items: Vec<String> = names.iter().map(|name| format!("'{name}'")).collect();
            format!("({})", items.join(", "))
        }
    }
}

/// Source `repr` of the canonical partitions tuple, without the outer parens
/// used by `P.__repr__`.
fn partitions_inner_repr(partitions: &[Partition]) -> String {
    let items: Vec<String> = partitions.iter().map(partition_repr).collect();
    if items.len() == 1 {
        format!("{},", items[0])
    } else {
        items.join(", ")
    }
}

/// Python `tuple` repr for axis-name lists.
fn tuple_repr(names: &[String]) -> String {
    let items: Vec<String> = names.iter().map(|name| format!("'{name}'")).collect();
    format!("({})", items.join(", "))
}

/// Source tuple repr for the canonical partitions sequence.
fn partitions_tuple_repr(partitions: &[Partition]) -> String {
    let items: Vec<String> = partitions.iter().map(partition_repr).collect();
    if items.len() == 1 {
        format!("({},)", items[0])
    } else {
        format!("({})", items.join(", "))
    }
}

/// Python `set` repr for a deterministic, sorted rendering.
fn set_repr(values: &BTreeSet<String>) -> String {
    if values.is_empty() {
        return "set()".to_owned();
    }
    let items: Vec<String> = values.iter().map(|value| format!("'{value}'")).collect();
    format!("{{{}}}", items.join(", "))
}

fn err(class: SourceErrorClass, message: impl Into<String>) -> SourceError {
    SourceError::new(class, message)
}

/// Source `_get_ur_str`.
fn ur_str(unreduced: &BTreeSet<String>, reduced: &BTreeSet<String>) -> String {
    match (unreduced.is_empty(), reduced.is_empty()) {
        (false, false) => format!(
            "unreduced={}, reduced={}",
            set_repr(unreduced),
            set_repr(reduced)
        ),
        (false, true) => format!("unreduced={}", set_repr(unreduced)),
        (true, false) => format!("reduced={}", set_repr(reduced)),
        (true, true) => String::new(),
    }
}

/// Source `update` distinguishes an omitted `unreduced_kind` from an explicit
/// `None`.
#[derive(Clone, Copy, Debug)]
pub enum KindUpdate {
    Keep,
    Set(Option<UnreducedKind>),
}

type InternKey = (
    Vec<Partition>,
    BTreeSet<String>,
    BTreeSet<String>,
    Option<UnreducedKind>,
);

static INTERNED: Mutex<Option<HashMap<InternKey, Weak<PartitionSpec>>>> = Mutex::new(None);

/// Source `jax.P` (`PartitionSpec`): how to partition an array across a mesh.
#[derive(Debug, Eq, Hash, PartialEq)]
pub struct PartitionSpec {
    partitions: Vec<Partition>,
    unreduced: BTreeSet<String>,
    reduced: BTreeSet<String>,
    unreduced_kind: Option<UnreducedKind>,
}

impl PartitionSpec {
    /// Source `P(...)`, interned like the source `weak_value_interner`.
    pub fn new(
        partitions: Vec<PartitionInput>,
        unreduced: BTreeSet<String>,
        reduced: BTreeSet<String>,
        unreduced_kind: Option<UnreducedKind>,
    ) -> Result<Arc<Self>, SourceError> {
        Self::create(
            canonicalize_partitions(partitions),
            unreduced,
            reduced,
            unreduced_kind,
        )
    }

    /// Source `P._create`, including `_check` and interning.
    pub fn create(
        partitions: Vec<Partition>,
        unreduced: BTreeSet<String>,
        reduced: BTreeSet<String>,
        unreduced_kind: Option<UnreducedKind>,
    ) -> Result<Arc<Self>, SourceError> {
        check(&partitions, &unreduced, &reduced, unreduced_kind)?;
        let unreduced_kind = if !unreduced.is_empty() && unreduced_kind.is_none() {
            Some(UnreducedKind::Sum)
        } else {
            unreduced_kind
        };
        let key = (partitions, unreduced, reduced, unreduced_kind);
        let mut guard = INTERNED
            .lock()
            .expect("partition_spec interner lock poisoned");
        let table = guard.get_or_insert_with(HashMap::new);
        if let Some(existing) = table.get(&key).and_then(Weak::upgrade) {
            return Ok(existing);
        }
        let spec = Arc::new(Self {
            partitions: key.0.clone(),
            unreduced: key.1.clone(),
            reduced: key.2.clone(),
            unreduced_kind: key.3,
        });
        table.insert(key, Arc::downgrade(&spec));
        Ok(spec)
    }

    /// Source `P.UNCONSTRAINED`: the sentinel partition entry.
    pub const fn unconstrained() -> PartitionInput {
        PartitionInput::Unconstrained
    }

    /// Source `__getnewargs_ex__`: the constructor arguments, without the
    /// Python pickle machinery.
    pub fn new_args_ex(
        &self,
    ) -> (
        Vec<Partition>,
        BTreeSet<String>,
        BTreeSet<String>,
        Option<UnreducedKind>,
    ) {
        (
            self.partitions.clone(),
            self.unreduced.clone(),
            self.reduced.clone(),
            self.unreduced_kind,
        )
    }

    pub fn partitions(&self) -> &[Partition] {
        &self.partitions
    }

    pub fn unreduced(&self) -> &BTreeSet<String> {
        &self.unreduced
    }

    pub fn reduced(&self) -> &BTreeSet<String> {
        &self.reduced
    }

    pub fn unreduced_kind(&self) -> Option<UnreducedKind> {
        self.unreduced_kind
    }

    /// Source `__len__`.
    pub fn len(&self) -> usize {
        self.partitions.len()
    }

    pub fn is_empty(&self) -> bool {
        self.partitions.is_empty()
    }

    /// Source `__repr__`.
    pub fn repr(&self) -> String {
        let pr = partitions_inner_repr(&self.partitions);
        if self.unreduced.is_empty() && self.reduced.is_empty() {
            return format!("P({pr})");
        }
        let ur = ur_str(&self.unreduced, &self.reduced);
        let pr = if pr.is_empty() {
            String::new()
        } else if pr.ends_with(',') {
            format!("{pr} ")
        } else {
            format!("{pr}, ")
        };
        let kind = self
            .unreduced_kind
            .map(|kind| format!(", unreduced_kind={}", kind.name()))
            .unwrap_or_default();
        format!("P({pr}{ur}{kind})")
    }

    /// Source `__getitem__`; `None` is the source `None` index result.
    pub fn get(&self, index: usize) -> Result<Option<&Partition>, SourceError> {
        self.require_plain_indexing()?;
        Ok(self.partitions.get(index))
    }

    /// Source `__iter__`.
    pub fn iter(&self) -> Result<std::slice::Iter<'_, Partition>, SourceError> {
        self.require_plain_indexing()?;
        Ok(self.partitions.iter())
    }

    fn require_plain_indexing(&self) -> Result<(), SourceError> {
        if !self.reduced.is_empty() || !self.unreduced.is_empty() {
            return Err(err(
                SourceErrorClass::ValueError,
                "Using pspec[...] is dangerous when PartitionSpec has non-empty \
                 unreduced/reduced set. Please use spec.partitions[...]",
            ));
        }
        Ok(())
    }

    /// Source `__add__` for the `PartitionSpec` branch.
    pub fn add_spec(&self, other: &Arc<PartitionSpec>) -> Result<Arc<PartitionSpec>, SourceError> {
        if self.unreduced_kind != other.unreduced_kind {
            return Err(err(
                SourceErrorClass::TypeError,
                format!(
                    "PartitionSpec can't be added if the unreduced_kind differs in self and other. \
                     Got self={} and other={}",
                    self.repr(),
                    other.repr()
                ),
            ));
        }
        let mut partitions: Vec<PartitionInput> = Vec::new();
        partitions.extend(self.partitions.iter().map(partition_to_input));
        partitions.extend(other.partitions.iter().map(partition_to_input));
        let unreduced = self.unreduced.union(&other.unreduced).cloned().collect();
        let reduced = self.reduced.union(&other.reduced).cloned().collect();
        Self::new(partitions, unreduced, reduced, self.unreduced_kind)
    }

    /// Source `__add__`/`__radd__` for the tuple branch; `left` selects which
    /// side the tuple is on.
    pub fn add_axis_names(
        &self,
        names: &[String],
        left: bool,
    ) -> Result<Arc<PartitionSpec>, SourceError> {
        if !self.unreduced.is_empty() {
            return Err(err(
                SourceErrorClass::TypeError,
                format!(
                    "other {} cannot be of instance `tuple` when self {} has unreduced in \
                     `{}` of PartitionSpec.",
                    tuple_repr(names),
                    self.repr(),
                    if left { "__radd__" } else { "__add__" }
                ),
            ));
        }
        if !self.reduced.is_empty() {
            return Err(err(
                SourceErrorClass::TypeError,
                format!(
                    "other {} cannot be of instance `tuple` when self {} has reduced in \
                     `{}` of PartitionSpec.",
                    tuple_repr(names),
                    self.repr(),
                    if left { "__radd__" } else { "__add__" }
                ),
            ));
        }
        let mut partitions: Vec<PartitionInput> = Vec::new();
        if left {
            partitions.extend(names.iter().map(|name| PartitionInput::Axis(name.clone())));
            partitions.extend(self.partitions.iter().map(partition_to_input));
        } else {
            partitions.extend(self.partitions.iter().map(partition_to_input));
            partitions.extend(names.iter().map(|name| PartitionInput::Axis(name.clone())));
        }
        Self::new(
            partitions,
            BTreeSet::new(),
            BTreeSet::new(),
            self.unreduced_kind,
        )
    }

    /// Source `index`.
    pub fn index(&self, value: PartitionInput) -> Result<usize, SourceError> {
        let target = canonicalize_partition(value);
        self.partitions
            .iter()
            .position(|p| p == &target)
            .ok_or_else(|| {
                err(
                    SourceErrorClass::ValueError,
                    "tuple.index(x): x not in tuple",
                )
            })
    }

    /// Source `count`.
    pub fn count(&self, value: PartitionInput) -> usize {
        let target = canonicalize_partition(value);
        self.partitions.iter().filter(|p| *p == &target).count()
    }

    /// Source `update`; `None` keeps the current field.
    pub fn update(
        &self,
        partitions: Option<Vec<PartitionInput>>,
        unreduced: Option<BTreeSet<String>>,
        reduced: Option<BTreeSet<String>>,
        unreduced_kind: KindUpdate,
    ) -> Result<Arc<PartitionSpec>, SourceError> {
        let partitions =
            partitions.unwrap_or_else(|| self.partitions.iter().map(partition_to_input).collect());
        let unreduced = unreduced.unwrap_or_else(|| self.unreduced.clone());
        let reduced = reduced.unwrap_or_else(|| self.reduced.clone());
        let kind = match unreduced_kind {
            KindUpdate::Keep => self.unreduced_kind,
            KindUpdate::Set(kind) => kind,
        };
        Self::new(partitions, unreduced, reduced, kind)
    }

    /// Source `to_lo`.
    pub fn to_lo(self: &Arc<Self>) -> Vec<Arc<PartitionSpec>> {
        vec![Arc::clone(self)]
    }

    /// Source `to_tangent_spec`.
    pub fn to_tangent_spec(self: &Arc<Self>) -> Arc<PartitionSpec> {
        Arc::clone(self)
    }

    /// Source `to_ct_spec`.
    pub fn to_ct_spec(self: &Arc<Self>) -> Result<Arc<PartitionSpec>, SourceError> {
        if !matches!(self.unreduced_kind, None | Some(UnreducedKind::Sum)) {
            return Err(err(SourceErrorClass::AssertionError, ""));
        }
        let kind = if self.reduced.is_empty() {
            None
        } else {
            Some(UnreducedKind::Sum)
        };
        self.update(
            None,
            Some(self.reduced.clone()),
            Some(self.unreduced.clone()),
            KindUpdate::Set(kind),
        )
    }

    /// Source `_normalized_spec_for_aval`.
    pub fn normalized_spec_for_aval(
        self: &Arc<Self>,
        ndim: usize,
    ) -> Result<Arc<PartitionSpec>, SourceError> {
        let mut partitions: Vec<PartitionInput> = self
            .partitions
            .iter()
            .map(|partition| match partition {
                Partition::Unconstrained => PartitionInput::None,
                other => partition_to_input(other),
            })
            .collect();
        while partitions.len() < ndim {
            partitions.push(PartitionInput::None);
        }
        self.update(Some(partitions), None, None, KindUpdate::Keep)
    }

    /// Source `_check_compatible_wrt_shape`.
    pub fn check_compatible_wrt_shape(&self, shape: &[usize]) -> Result<(), SourceError> {
        if shape.len() < self.partitions.len() {
            let extra = if shape.is_empty() {
                " For scalars the PartitionSpec should be P()"
            } else {
                ""
            };
            return Err(err(
                SourceErrorClass::ValueError,
                format!(
                    "PartitionSpec {} is only valid for values of rank at least {}, but was applied to a value of rank {}.{extra}",
                    self.repr(),
                    self.partitions.len(),
                    shape.len()
                ),
            ));
        }
        Ok(())
    }
}

/// Source `_check`.
fn check(
    partitions: &[Partition],
    unreduced: &BTreeSet<String>,
    reduced: &BTreeSet<String>,
    unreduced_kind: Option<UnreducedKind>,
) -> Result<(), SourceError> {
    if !unreduced.is_disjoint(reduced) {
        return Err(err(
            SourceErrorClass::ValueError,
            format!(
                "`unreduced` and `reduced` argument to PartitionSpec cannot overlap. Got unreduced: {} and reduced: {}",
                set_repr(unreduced),
                set_repr(reduced)
            ),
        ));
    }
    if unreduced.is_empty() && unreduced_kind.is_some() {
        return Err(err(
            SourceErrorClass::ValueError,
            format!(
                "`unreduced_kind` should be `None` when `unreduced` is an empty set. Got unreduced_kind={:?} and unreduced={}",
                unreduced_kind.map(UnreducedKind::name),
                set_repr(unreduced)
            ),
        ));
    }
    let partitions_repr = partitions_tuple_repr(partitions);
    for partition in partitions {
        for axis in axis_names(partition) {
            if unreduced.contains(&axis) {
                return Err(err(
                    SourceErrorClass::ValueError,
                    format!(
                        "partitions cannot overlap with unreduced axes passed to PartitionSpec. Got partitions: {partitions_repr} and unreduced axes: {}",
                        set_repr(unreduced)
                    ),
                ));
            }
            if reduced.contains(&axis) {
                return Err(err(
                    SourceErrorClass::ValueError,
                    format!(
                        "partitions cannot overlap with reduced axes passed to PartitionSpec. Got partitions: {partitions_repr} and reduced axes: {}",
                        set_repr(reduced)
                    ),
                ));
            }
        }
    }
    Ok(())
}

/// Rebuild a canonical entry as an input, preserving its canonical shape.
fn partition_to_input(partition: &Partition) -> PartitionInput {
    match partition {
        Partition::None => PartitionInput::None,
        Partition::Unconstrained => PartitionInput::Unconstrained,
        Partition::Axis(name) => PartitionInput::Axis(name.clone()),
        Partition::Axes(names) => PartitionInput::Axes(names.clone()),
    }
}
