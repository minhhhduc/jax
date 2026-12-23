//! Metadata for tf_call_tf_function.data_2023_07_29.

pub const TESTDATA_VERSION: u32 = 1;
pub const PLATFORM: &str = "cpu";
pub const CUSTOM_CALL_TARGETS: &[&str] = &["tf.call_tf_function"];
pub const SERIALIZED_DATE: (u16, u8, u8) = (2023, 7, 29);
pub const XLA_CALL_MODULE_VERSION: u32 = 6;
pub const INPUT_SHAPE: &[usize] = &[2];
pub const EXPECTED_OUTPUTS: &[f32] = &[0.88726, 0.79956985];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FixtureContract {
    pub testdata_version: u32,
    pub platform: &'static str,
    pub xla_call_module_version: u32,
    pub input_shape: &'static [usize],
    pub expected_output_len: usize,
}

pub const fn fixture() -> FixtureContract {
    FixtureContract {
        testdata_version: TESTDATA_VERSION,
        platform: PLATFORM,
        xla_call_module_version: XLA_CALL_MODULE_VERSION,
        input_shape: INPUT_SHAPE,
        expected_output_len: EXPECTED_OUTPUTS.len(),
    }
}
