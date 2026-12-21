//! Staged compilation pipeline (`Wrapped` -> `Lowered` -> `Compiled`)
//! following upstream `jax/_src/stages.py`.

use jaxlib::pjrt_client::{PjrtClient, PjrtDevice};
use jaxlib::pjrt_executable::PjrtLoadedExecutable;

use crate::_src::array::Array;
use crate::_src::compiler::{
    CompileOptions, CompilerError, compile_stablehlo, compile_stablehlo_with_options,
};
use crate::_src::core::{CoreIrError, Jaxpr, SourceError, SourceErrorClass};
use crate::_src::dispatch::execute_compiled;
use crate::_src::interpreters::mlir::lower_jaxpr_to_stablehlo;

/// A lowered StableHLO computation ready to be inspected or compiled.
#[derive(Clone, Debug)]
pub struct Lowered {
    module_name: String,
    mlir_text: String,
}

impl Lowered {
    /// Lower `jaxpr` to a [`Lowered`] StableHLO stage.
    pub fn from_jaxpr(module_name: impl Into<String>, jaxpr: &Jaxpr) -> Result<Self, CoreIrError> {
        let name = module_name.into();
        let mlir_text = lower_jaxpr_to_stablehlo(&name, jaxpr)?;
        Ok(Self {
            module_name: name,
            mlir_text,
        })
    }

    /// Construct a [`Lowered`] stage directly from textual StableHLO MLIR.
    pub fn from_mlir_text(module_name: impl Into<String>, mlir_text: impl Into<String>) -> Self {
        Self {
            module_name: module_name.into(),
            mlir_text: mlir_text.into(),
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
        Ok(Compiled { executable })
    }

    /// Compile this lowered module with front-end topology options.
    pub fn compile_with_options(
        &self,
        client: &PjrtClient,
        options: CompileOptions,
    ) -> Result<Compiled, CompilerError> {
        let executable = compile_stablehlo_with_options(client, &self.mlir_text, options)?;
        Ok(Compiled { executable })
    }
}

/// A compiled computation backed by a real PJRT loaded executable.
pub struct Compiled {
    executable: PjrtLoadedExecutable,
}

impl Compiled {
    /// Return a reference to the backing [`PjrtLoadedExecutable`].
    pub fn executable(&self) -> &PjrtLoadedExecutable {
        &self.executable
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
        execute_compiled(&self.executable, args, device)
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
