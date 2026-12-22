//! Shared benchmark frontend contracts.

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BenchmarkSpec {
    pub name: &'static str,
    pub required_devices: usize,
    pub unit: &'static str,
}

impl BenchmarkSpec {
    pub const fn new(name: &'static str, required_devices: usize, unit: &'static str) -> Self {
        Self { name, required_devices, unit }
    }
}

pub fn validate(specs: &[BenchmarkSpec]) -> Result<(), &'static str> {
    for (index, spec) in specs.iter().enumerate() {
        if spec.name.is_empty() || spec.required_devices == 0 { return Err("invalid benchmark specification"); }
        if specs[index + 1..].iter().any(|other| other.name == spec.name) { return Err("duplicate benchmark name"); }
    }
    Ok(())
}
