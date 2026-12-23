//! Front-end compatibility-test contracts from `export_back_compat_test_util.py`.
//!
//! Array execution, serialization, and PJRT interpretation remain provider
//! operations. This module keeps their validated test-data descriptors here.

use std::collections::BTreeMap;

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

pub const CURRENT_TESTDATA_VERSION: u32 = 1;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CompatArray {
    pub shape: Vec<usize>,
    pub dtype: String,
}

impl CompatArray {
    pub fn new(shape: impl Into<Vec<usize>>, dtype: impl Into<String>) -> Self {
        Self {
            shape: shape.into(),
            dtype: dtype.into(),
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CompatTestData {
    pub testdata_version: u32,
    pub platform: String,
    pub custom_call_targets: Vec<String>,
    pub serialized_date: String,
    pub inputs: Vec<CompatArray>,
    pub expected_outputs: Vec<CompatArray>,
    pub mlir_module_text: String,
    pub mlir_module_serialized: Vec<u8>,
    pub xla_call_module_version: u32,
    pub nr_devices: usize,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CompatSerializationFixture {
    pub serialization_version: u32,
    pub exported_serialized: Vec<u8>,
}

impl CompatSerializationFixture {
    pub fn new(serialization_version: u32) -> Self {
        Self {
            serialization_version,
            // The native serialized artifact is owned by the provider boundary.
            exported_serialized: Vec::new(),
        }
    }
}

impl CompatTestData {
    pub fn validate(&self) -> Result<(), CoreIrError> {
        if self.testdata_version != CURRENT_TESTDATA_VERSION {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::NotImplementedError,
                format!(
                    "testdata_version not recognized: {}",
                    self.testdata_version
                ),
            )));
        }
        Ok(())
    }

    pub fn dummy() -> Self {
        Self {
            testdata_version: CURRENT_TESTDATA_VERSION,
            platform: "cpu".to_owned(),
            custom_call_targets: Vec::new(),
            serialized_date: "2023-03-15".to_owned(),
            inputs: vec![CompatArray::new([], "float32")],
            expected_outputs: vec![CompatArray::new([], "float32")],
            mlir_module_text: "module @jit_sin { stablehlo.sine }".to_owned(),
            mlir_module_serialized: Vec::new(),
            xla_call_module_version: 4,
            nr_devices: 1,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CompatDataNest {
    Data(CompatTestData),
    Map(BTreeMap<String, Self>),
    List(Vec<Self>),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CompatSerializationRequest {
    pub platform: String,
    pub input_count: usize,
    pub polymorphic_shapes: Vec<String>,
    pub allow_unstable_custom_call_targets: Vec<String>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CompatTestBase {
    backend: String,
}

impl Default for CompatTestBase {
    fn default() -> Self {
        Self::new("cpu")
    }
}

impl CompatTestBase {
    pub fn new(backend: impl Into<String>) -> Self {
        Self {
            backend: backend.into(),
        }
    }

    pub fn default_jax_backend(&self) -> &str {
        &self.backend
    }

    pub fn starter_data(&self, inputs: Vec<CompatArray>) -> CompatTestData {
        let mut data = CompatTestData::dummy();
        data.inputs = inputs;
        data.platform = self.backend.clone();
        data
    }

    pub fn load_testdata(&self, data: CompatTestData) -> Result<CompatTestData, CoreIrError> {
        data.validate()?;
        Ok(data)
    }

    pub fn load_testdata_nested(
        &self,
        nest: &CompatDataNest,
    ) -> Result<Vec<CompatTestData>, CoreIrError> {
        match nest {
            CompatDataNest::Data(data) => Ok(vec![self.load_testdata(data.clone())?]),
            CompatDataNest::Map(values) => values.values().try_fold(Vec::new(), |mut all, value| {
                all.extend(self.load_testdata_nested(value)?);
                Ok(all)
            }),
            CompatDataNest::List(values) => values.iter().try_fold(Vec::new(), |mut all, value| {
                all.extend(self.load_testdata_nested(value)?);
                Ok(all)
            }),
        }
    }

    pub fn should_run(&self, data: &CompatTestData) -> Result<bool, CoreIrError> {
        data.validate()?;
        Ok(self.default_jax_backend() == data.platform)
    }

    pub fn serialize(
        &self,
        data: &CompatTestData,
        polymorphic_shapes: &[String],
        allow_unstable_custom_call_targets: &[String],
    ) -> Result<CompatSerializationRequest, CoreIrError> {
        data.validate()?;
        if !self.should_run(data)? {
            return Err(CoreIrError::ValueError {
                message: format!(
                    "test enabled only for {}; active backend is {}",
                    data.platform, self.backend
                ),
            });
        }
        Ok(CompatSerializationRequest {
            platform: self.backend.clone(),
            input_count: data.inputs.len(),
            polymorphic_shapes: polymorphic_shapes.to_vec(),
            allow_unstable_custom_call_targets: allow_unstable_custom_call_targets.to_vec(),
        })
    }

    pub fn run_one_test(&self, data: &CompatTestData) -> Result<(), CoreIrError> {
        let _request = self.serialize(data, &[], &[])?;
        Err(CoreIrError::UnsupportedProvider {
            operation: "export compatibility test execution",
        })
    }

    pub fn run_current(&self, data: &CompatTestData) -> Result<(), CoreIrError> {
        data.validate()?;
        Err(CoreIrError::UnsupportedProvider {
            operation: "export compatibility current-version execution",
        })
    }

    pub fn run_serialized(&self, data: &CompatTestData) -> Result<(), CoreIrError> {
        data.validate()?;
        Err(CoreIrError::UnsupportedProvider {
            operation: "export compatibility serialized execution",
        })
    }
}

pub const EXPORT_BACK_COMPAT_TEST_UTIL_PUBLIC_EXPORTS: &[&str] = &[
    "CompatArray",
    "CompatTestData",
    "CompatTestBase",
    "CURRENT_TESTDATA_VERSION",
];
