//! Compilation stages (`Traced`, `Lowered`, `Compiled`) and backend traits
//! from `jax._src.stages`.

use std::error::Error;
use std::fmt;
use std::sync::Arc;

use indexmap::IndexMap;

use super::core::{AbstractValueRef, CoreIrValue, Jaxpr, SourceError, SourceErrorClass};
use super::tree_util::{PyTreeDef, PyTreeValue, tracing_registry, treedef_children};

/// Compiler options mapping passed into [`Lowering::compile`].
pub type CompilerOptions = IndexMap<String, CoreIrValue>;

/// Input parameter descriptor carrying abstract value and buffer donation bit.
#[derive(Clone, Debug)]
pub struct ArgInfo {
    pub aval: AbstractValueRef,
    pub donated: bool,
}

impl ArgInfo {
    pub fn new(aval: AbstractValueRef, donated: bool) -> Self {
        Self { aval, donated }
    }
}

/// Source `make_args_info`: build per-leaf [`ArgInfo`] entries from `in_tree`,
/// `in_avals`, and donated top-level argument indices.
pub fn make_args_info(
    in_tree: &PyTreeDef,
    in_avals: &[AbstractValueRef],
    donate_argnums: &[usize],
) -> Result<Vec<ArgInfo>, SourceError> {
    let expected = in_tree.num_leaves();
    if expected != in_avals.len() {
        return Err(SourceError::new(
            SourceErrorClass::ValueError,
            format!(
                "make_args_info expected {} avals for in_tree, got {}",
                expected,
                in_avals.len()
            ),
        ));
    }
    let children = treedef_children(in_tree);
    if children.is_empty() {
        let donated = donate_argnums.contains(&0);
        return Ok(in_avals
            .iter()
            .cloned()
            .map(|aval| ArgInfo::new(aval, donated))
            .collect());
    }
    let mut out = Vec::with_capacity(in_avals.len());
    let mut offset = 0usize;
    for (arg_idx, child_td) in children.into_iter().enumerate() {
        let donated = donate_argnums.contains(&arg_idx);
        let n = child_td.num_leaves();
        for aval in &in_avals[offset..offset + n] {
            out.push(ArgInfo::new(aval.clone(), donated));
        }
        offset += n;
    }
    Ok(out)
}

/// Reason category for device-assignment mismatches across staged inputs/outputs.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum MismatchType {
    ArgSharding,
    OutSharding,
    ContextDevices,
    DeviceTransfer,
}

/// Description of one conflicting device assignment during staging or lowering.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DeviceAssignmentMismatch {
    pub mismatch_type: MismatchType,
    pub description: String,
}

impl DeviceAssignmentMismatch {
    pub fn new(mismatch_type: MismatchType, description: impl Into<String>) -> Self {
        Self {
            mismatch_type,
            description: description.into(),
        }
    }
}

/// Error returned when staged/lowered values carry incompatible device assignments.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DeviceAssignmentMismatchError {
    pub message: String,
    pub mismatches: Vec<DeviceAssignmentMismatch>,
}

impl DeviceAssignmentMismatchError {
    pub fn new(message: impl Into<String>, mismatches: Vec<DeviceAssignmentMismatch>) -> Self {
        Self {
            message: message.into(),
            mismatches,
        }
    }
}

impl fmt::Display for DeviceAssignmentMismatchError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl Error for DeviceAssignmentMismatchError {}

/// Internal compiled executable interface backing [`Compiled`].
pub trait Executable: Send + Sync {
    fn call(&self, args_flat: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, SourceError>;
    fn as_text(&self) -> Result<String, SourceError>;

    fn cost_analysis(&self) -> Result<Option<IndexMap<String, CoreIrValue>>, SourceError> {
        Ok(None)
    }

    fn memory_analysis(&self) -> Result<Option<IndexMap<String, CoreIrValue>>, SourceError> {
        Ok(None)
    }
}

/// Internal lowered program interface backing [`Lowered`].
pub trait Lowering: Send + Sync {
    fn compile(
        &self,
        options: Option<&CompilerOptions>,
    ) -> Result<Arc<dyn Executable>, SourceError>;
    fn as_text(&self, dialect: Option<&str>) -> Result<String, SourceError>;

    fn cost_analysis(&self) -> Result<Option<IndexMap<String, CoreIrValue>>, SourceError> {
        Ok(None)
    }
}

/// Explicit lowering backend boundary invoked by [`Traced::lower`].
pub trait LoweringBackend: Send + Sync {
    fn lower(&self, traced: &Traced) -> Result<Arc<dyn Lowering>, SourceError>;
}

/// Source `Traced`: Jaxpr-staged computation prior to backend lowering.
#[derive(Clone)]
pub struct Traced {
    pub jaxpr: Jaxpr,
    pub consts: Vec<CoreIrValue>,
    pub in_tree: PyTreeDef,
    pub out_tree: PyTreeDef,
    pub args_info: Vec<ArgInfo>,
    pub out_info: PyTreeValue,
}

impl Traced {
    pub fn lower(&self, backend: &dyn LoweringBackend) -> Result<Lowered, SourceError> {
        let lowering = backend.lower(self)?;
        Ok(Lowered {
            lowering,
            args_info: self.args_info.clone(),
            in_tree: self.in_tree.clone(),
            out_tree: self.out_tree.clone(),
            out_info: Arc::clone(&self.out_info),
        })
    }
}

/// Source `Lowered`: backend-lowered IR ready for compilation.
#[derive(Clone)]
pub struct Lowered {
    lowering: Arc<dyn Lowering>,
    pub args_info: Vec<ArgInfo>,
    pub in_tree: PyTreeDef,
    pub out_tree: PyTreeDef,
    pub out_info: PyTreeValue,
}

impl Lowered {
    pub fn new(
        lowering: Arc<dyn Lowering>,
        args_info: Vec<ArgInfo>,
        in_tree: PyTreeDef,
        out_tree: PyTreeDef,
        out_info: PyTreeValue,
    ) -> Self {
        Self {
            lowering,
            args_info,
            in_tree,
            out_tree,
            out_info,
        }
    }

    pub fn compile(&self, options: Option<&CompilerOptions>) -> Result<Compiled, SourceError> {
        let executable = self.lowering.compile(options)?;
        Ok(Compiled {
            executable,
            args_info: self.args_info.clone(),
            in_tree: self.in_tree.clone(),
            out_tree: self.out_tree.clone(),
            out_info: Arc::clone(&self.out_info),
        })
    }

    pub fn as_text(&self, dialect: Option<&str>) -> Result<String, SourceError> {
        self.lowering.as_text(dialect)
    }

    pub fn cost_analysis(&self) -> Result<Option<IndexMap<String, CoreIrValue>>, SourceError> {
        self.lowering.cost_analysis()
    }
}

/// Source `Compiled`: backend-compiled executable paired with PyTree I/O metadata.
#[derive(Clone)]
pub struct Compiled {
    executable: Arc<dyn Executable>,
    pub args_info: Vec<ArgInfo>,
    pub in_tree: PyTreeDef,
    pub out_tree: PyTreeDef,
    pub out_info: PyTreeValue,
}

impl Compiled {
    pub fn call_flat(&self, args_flat: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, SourceError> {
        let expected = self.in_tree.num_leaves();
        if args_flat.len() != expected {
            return Err(SourceError::new(
                SourceErrorClass::TypeError,
                format!(
                    "Compiled function expected {expected} flat inputs, got {}",
                    args_flat.len()
                ),
            ));
        }
        self.executable.call(args_flat)
    }

    pub fn call(&self, args: &PyTreeValue) -> Result<PyTreeValue, SourceError> {
        let (leaves, treedef) = tracing_registry().flatten(args, None)?;
        if treedef != self.in_tree {
            return Err(SourceError::new(
                SourceErrorClass::TypeError,
                "Input PyTree structure does not match Compiled input tree",
            ));
        }
        let out_flat = self.executable.call(&leaves)?;
        self.out_tree.unflatten(out_flat)
    }

    pub fn call_args(&self, args: &[PyTreeValue]) -> Result<PyTreeValue, SourceError> {
        let reg = tracing_registry();
        let mut flat = Vec::new();
        let mut child_tds = Vec::with_capacity(args.len());
        for arg in args {
            let (leaves, td) = reg.flatten(arg, None)?;
            flat.extend(leaves);
            child_tds.push(td);
        }
        let tuple_td = PyTreeDef::tuple(reg, &child_tds);
        if tuple_td != self.in_tree {
            return Err(SourceError::new(
                SourceErrorClass::TypeError,
                "Positional argument PyTree structure does not match Compiled input tree",
            ));
        }
        let out_flat = self.executable.call(&flat)?;
        self.out_tree.unflatten(out_flat)
    }

    pub fn as_text(&self) -> Result<String, SourceError> {
        self.executable.as_text()
    }

    pub fn cost_analysis(&self) -> Result<Option<IndexMap<String, CoreIrValue>>, SourceError> {
        self.executable.cost_analysis()
    }

    pub fn memory_analysis(&self) -> Result<Option<IndexMap<String, CoreIrValue>>, SourceError> {
        self.executable.memory_analysis()
    }
}
