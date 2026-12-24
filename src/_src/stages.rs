//! Staged compilation pipeline (`Wrapped` -> `Lowered` -> `Compiled`)
//! following upstream `jax/_src/stages.py`.

use num_bigint::BigInt;

use jaxlib::pjrt_client::{PjrtClient, PjrtDevice};
use jaxlib::pjrt_executable::PjrtLoadedExecutable;

use crate::_src::array::Array;
use crate::_src::compiler::{
    CompileOptions, CompilerError, compile_stablehlo, compile_stablehlo_with_options,
};
use crate::_src::core::{CoreIrError, Jaxpr, SourceError, SourceErrorClass};
use crate::_src::dispatch::execute_compiled;
use crate::_src::interpreters::mlir::lower_jaxpr_to_stablehlo;

fn type_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::TypeError, message))
}

/// Source `ArgInfo`: the aval and donation bit carried by a staged argument.
#[derive(Clone, Debug)]
pub struct ArgInfo {
    aval: crate::_src::core::AbstractValueRef,
    donated: bool,
}

impl ArgInfo {
    pub fn new(aval: crate::_src::core::AbstractValueRef, donated: bool) -> Self {
        Self { aval, donated }
    }

    pub fn aval(&self) -> &crate::_src::core::AbstractValueRef {
        &self.aval
    }

    pub fn donated(&self) -> bool {
        self.donated
    }

    /// Return the source-shaped argument shape, or the source TypeError when
    /// a provider aval has no shape metadata.
    pub fn shape(&self) -> Result<Vec<BigInt>, CoreIrError> {
        self.aval.comparison().map(|comparison| comparison.shape).ok_or_else(|| {
            type_error("No shape attribute with aval of type AbstractValue")
        })
    }

    /// Return the source-shaped argument dtype, or the source TypeError when
    /// a provider aval has no dtype metadata.
    pub fn dtype(&self) -> Result<crate::_src::dtypes::DType, CoreIrError> {
        self.aval.comparison().map(|comparison| comparison.dtype).ok_or_else(|| {
            type_error("No dtype attribute with aval of type AbstractValue")
        })
    }
}

/// Build flat stage argument metadata, matching `make_args_info` after the
/// Rust boundary has already flattened the input RustTree.
pub fn make_args_info(
    avals: &[crate::_src::core::AbstractValueRef],
    donate_argnums: &[usize],
) -> Vec<ArgInfo> {
    avals
        .iter()
        .enumerate()
        .map(|(index, aval)| ArgInfo::new(aval.clone(), donate_argnums.contains(&index)))
        .collect()
}

/// Common metadata exposed by the source `Stage` protocol.
pub trait Stage {
    fn args_info(&self) -> &[ArgInfo];

    fn in_avals(&self) -> Vec<crate::_src::core::AbstractValueRef> {
        self.args_info().iter().map(|info| info.aval.clone()).collect()
    }

    fn donate_argnums(&self) -> Vec<usize> {
        self.args_info()
            .iter()
            .enumerate()
            .filter_map(|(index, info)| info.donated.then_some(index))
            .collect()
    }
}

/// Validate flat PJRT call arguments against the staged aval contract before
/// dispatch crosses into the native executable.
pub fn validate_stage_call_args(
    args_info: &[ArgInfo],
    args: &[&Array],
) -> Result<(), CoreIrError> {
    if args_info.is_empty() {
        return Ok(());
    }
    if args.len() != args_info.len() {
        return Err(type_error(format!(
            "compiled function expected {} arguments, got {}",
            args_info.len(),
            args.len()
        )));
    }
    for (index, (array, info)) in args.iter().zip(args_info).enumerate() {
        let Some(comparison) = info.aval.comparison() else {
            continue;
        };
        let expected_shape = comparison.shape;
        let actual_shape = array
            .shape()
            .iter()
            .map(|&dim| BigInt::from(dim))
            .collect::<Vec<_>>();
        if actual_shape != expected_shape {
            return Err(type_error(format!(
                "compiled argument {index} has shape {actual_shape:?}, expected {expected_shape:?}"
            )));
        }
        if array.dtype() != comparison.dtype {
            return Err(type_error(format!(
                "compiled argument {index} has dtype {}, expected {}",
                array.dtype(),
                comparison.dtype
            )));
        }
    }
    Ok(())
}

/// A lowered StableHLO computation ready to be inspected or compiled.
#[derive(Clone, Debug)]
pub struct Lowered {
    module_name: String,
    mlir_text: String,
    args_info: Vec<ArgInfo>,
    out_avals: Vec<crate::_src::core::AbstractValueRef>,
}

impl Lowered {
    /// Lower `jaxpr` to a [`Lowered`] StableHLO stage.
    pub fn from_jaxpr(module_name: impl Into<String>, jaxpr: &Jaxpr) -> Result<Self, CoreIrError> {
        let name = module_name.into();
        let mlir_text = lower_jaxpr_to_stablehlo(&name, jaxpr)?;
        let in_avals = jaxpr
            .invars()
            .read()
            .expect("jaxpr invars lock poisoned")
            .iter()
            .map(|var| var.aval())
            .collect::<Vec<_>>();
        let out_avals = jaxpr
            .outvars()
            .read()
            .expect("jaxpr outvars lock poisoned")
            .iter()
            .map(|atom| atom.aval())
            .collect::<Vec<_>>();
        Ok(Self {
            module_name: name,
            mlir_text,
            args_info: make_args_info(&in_avals, &[]),
            out_avals,
        })
    }

    /// Construct a [`Lowered`] stage directly from textual StableHLO MLIR.
    pub fn from_mlir_text(module_name: impl Into<String>, mlir_text: impl Into<String>) -> Self {
        Self {
            module_name: module_name.into(),
            mlir_text: mlir_text.into(),
            args_info: Vec::new(),
            out_avals: Vec::new(),
        }
    }

    /// Return the lowered module name.
    pub fn module_name(&self) -> &str {
        &self.module_name
    }

    /// Return the textual StableHLO IR (source `Lowered.as_text()`).
    pub fn as_text(&self) -> &str {
        &self.mlir_text
    }

    pub fn args_info(&self) -> &[ArgInfo] {
        &self.args_info
    }

    pub fn in_avals(&self) -> Vec<crate::_src::core::AbstractValueRef> {
        self.args_info.iter().map(|info| info.aval.clone()).collect()
    }

    pub fn out_avals(&self) -> &[crate::_src::core::AbstractValueRef] {
        &self.out_avals
    }

    pub fn donate_argnums(&self) -> Vec<usize> {
        self.args_info
            .iter()
            .enumerate()
            .filter_map(|(index, info)| info.donated.then_some(index))
            .collect()
    }

    /// Return compiler IR for a requested dialect.
    pub fn compiler_ir(&self, dialect: Option<&str>) -> Result<String, CoreIrError> {
        match dialect.unwrap_or("stablehlo") {
            "stablehlo" => Ok(self.mlir_text.clone()),
            "hlo" => Err(CoreIrError::UnsupportedProvider {
                operation: "lowered compiler_ir hlo dialect",
            }),
            dialect => Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                format!("unknown dialect: {dialect}"),
            ))),
        }
    }

    /// Compile this lowered StableHLO module on `client`.
    pub fn compile(
        &self,
        client: &PjrtClient,
        compile_options: &[u8],
    ) -> Result<Compiled, CompilerError> {
        let executable = compile_stablehlo(client, &self.mlir_text, compile_options)?;
        Ok(Compiled {
            executable,
            args_info: self.args_info.clone(),
            out_avals: self.out_avals.clone(),
        })
    }

    /// Compile this lowered module with front-end topology options.
    pub fn compile_with_options(
        &self,
        client: &PjrtClient,
        options: CompileOptions,
    ) -> Result<Compiled, CompilerError> {
        let executable = compile_stablehlo_with_options(client, &self.mlir_text, options)?;
        Ok(Compiled {
            executable,
            args_info: self.args_info.clone(),
            out_avals: self.out_avals.clone(),
        })
    }
}

impl Stage for Lowered {
    fn args_info(&self) -> &[ArgInfo] {
        &self.args_info
    }
}

/// A compiled computation backed by a real PJRT loaded executable.
pub struct Compiled {
    executable: PjrtLoadedExecutable,
    args_info: Vec<ArgInfo>,
    out_avals: Vec<crate::_src::core::AbstractValueRef>,
}

impl Compiled {
    /// Return a reference to the backing [`PjrtLoadedExecutable`].
    pub fn executable(&self) -> &PjrtLoadedExecutable {
        &self.executable
    }

    pub fn args_info(&self) -> &[ArgInfo] {
        &self.args_info
    }

    pub fn out_avals(&self) -> &[crate::_src::core::AbstractValueRef] {
        &self.out_avals
    }

    pub fn validate_call_args(&self, args: &[&Array]) -> Result<(), CoreIrError> {
        validate_stage_call_args(&self.args_info, args)
    }

    /// Return the replica count reported by the native executable.
    pub fn num_replicas(&self) -> Result<usize, CompilerError> {
        Ok(self.executable.get_executable()?.num_replicas()?)
    }

    /// Return the partition count reported by the native executable.
    pub fn num_partitions(&self) -> Result<usize, CompilerError> {
        Ok(self.executable.get_executable()?.num_partitions()?)
    }

    /// Return output dimensions copied from the native executable metadata.
    pub fn output_dimensions(&self) -> Result<Vec<Vec<i64>>, CompilerError> {
        Ok(self.executable.get_executable()?.output_dimensions()?)
    }

    /// Execute the compiled program on device-backed [`Array`] arguments.
    pub fn call(
        &self,
        args: &[&Array],
        device: Option<&PjrtDevice>,
    ) -> Result<Vec<Array>, CoreIrError> {
        self.validate_call_args(args)?;
        execute_compiled(&self.executable, args, device)
    }
}

impl Stage for Compiled {
    fn args_info(&self) -> &[ArgInfo] {
        &self.args_info
    }
}

/// A wrapped `Jaxpr` stage exposing `.lower()` (source `Wrapped`).
#[derive(Clone, Debug)]
pub struct Wrapped {
    module_name: String,
    jaxpr: Jaxpr,
}

impl Wrapped {
    /// Wrap a `Jaxpr` as a staged compilation entrypoint.
    pub fn new(module_name: impl Into<String>, jaxpr: Jaxpr) -> Self {
        Self {
            module_name: module_name.into(),
            jaxpr,
        }
    }

    /// Return the wrapped module name.
    pub fn module_name(&self) -> &str {
        &self.module_name
    }

    /// Lower the wrapped `Jaxpr` to StableHLO.
    pub fn lower(&self) -> Result<Lowered, CoreIrError> {
        Lowered::from_jaxpr(self.module_name.clone(), &self.jaxpr)
    }
}
