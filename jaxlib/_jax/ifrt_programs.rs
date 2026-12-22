//! Contract descriptors for `jaxlib._jax.ifrt_programs`.

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Program {
    pub kind: String,
    pub payload: Vec<u8>,
    pub name: Option<String>,
    pub device_count: usize,
    pub input_aval_count: usize,
    pub output_aval_count: usize,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CompileOptions {
    pub kind: String,
    pub executable_device_count: usize,
    pub host_callback_count: usize,
}

pub trait ProgramInput {
    fn into_bytes(self) -> Vec<u8>;
}

impl ProgramInput for &[u8] {
    fn into_bytes(self) -> Vec<u8> {
        self.to_vec()
    }
}

impl ProgramInput for Vec<u8> {
    fn into_bytes(self) -> Vec<u8> {
        self
    }
}

impl ProgramInput for &str {
    fn into_bytes(self) -> Vec<u8> {
        self.as_bytes().to_vec()
    }
}

impl ProgramInput for String {
    fn into_bytes(self) -> Vec<u8> {
        self.into_bytes()
    }
}

pub fn make_hlo_program<T: ProgramInput>(mlir_module: T) -> Program {
    Program {
        kind: "hlo".to_owned(),
        payload: mlir_module.into_bytes(),
        name: None,
        device_count: 0,
        input_aval_count: 0,
        output_aval_count: 0,
    }
}

pub fn make_colocated_python_program(
    name: impl Into<String>,
    picked_function: &[u8],
    devices: &[u64],
    input_avals: &[String],
    output_avals: &[String],
) -> Program {
    Program {
        kind: "colocated_python".to_owned(),
        payload: picked_function.to_vec(),
        name: Some(name.into()),
        device_count: devices.len(),
        input_aval_count: input_avals.len(),
        output_aval_count: output_avals.len(),
    }
}

pub fn make_plugin_program<T: ProgramInput>(data: T) -> Program {
    Program {
        kind: "plugin".to_owned(),
        payload: data.into_bytes(),
        name: None,
        device_count: 0,
        input_aval_count: 0,
        output_aval_count: 0,
    }
}

pub fn make_xla_compile_options(
    _options: &[u8],
    executable_devices: &[u64],
    host_callbacks: &[usize],
) -> CompileOptions {
    CompileOptions {
        kind: "xla".to_owned(),
        executable_device_count: executable_devices.len(),
        host_callback_count: host_callbacks.len(),
    }
}

pub fn make_colocated_python_compile_options() -> CompileOptions {
    CompileOptions {
        kind: "colocated_python".to_owned(),
        executable_device_count: 0,
        host_callback_count: 0,
    }
}

pub fn make_plugin_compile_options() -> CompileOptions {
    CompileOptions {
        kind: "plugin".to_owned(),
        executable_device_count: 0,
        host_callback_count: 0,
    }
}
