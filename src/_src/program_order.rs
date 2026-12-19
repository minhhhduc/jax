//! Port of `jax/_src/program_order.py` (program-order validation options).

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProgramOrderOptions {
    pub enforce: bool,
    pub strict_in: bool,
    pub strict_out: bool,
    pub exclude_argnames: Vec<String>,
}

impl ProgramOrderOptions {
    pub fn new(
        enforce: bool,
        strict_in: bool,
        strict_out: bool,
        exclude_argnames: Vec<String>,
    ) -> Result<Self, &'static str> {
        if enforce && !exclude_argnames.is_empty() {
            return Err("exclude_argnames cannot be used with enforce=true.");
        }
        if !enforce && (strict_in || strict_out) {
            return Err("strict_in_out=true cannot be used with enforce=false.");
        }
        Ok(Self {
            enforce,
            strict_in,
            strict_out,
            exclude_argnames,
        })
    }
}
