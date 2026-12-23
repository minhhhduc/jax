//! Port allocation contract from `jax/docs/sphinxext/jax_portpicker.py`.

use std::collections::BTreeSet;
use std::fmt;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PortPlan {
    pub shell_port: u16,
    pub iopub_port: u16,
    pub stdin_port: u16,
    pub heartbeat_port: u16,
    pub control_port: u16,
    pub ports_cached: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PortpickerError;

impl fmt::Display for PortpickerError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("portpicker could not allocate five distinct ports")
    }
}

impl std::error::Error for PortpickerError {}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PortpickerProvisioner;

impl PortpickerProvisioner {
    pub fn pre_launch<F>(&self, mut pick_unused_port: F) -> Result<PortPlan, PortpickerError>
    where
        F: FnMut() -> Option<u16>,
    {
        let mut ports = Vec::with_capacity(5);
        let mut seen = BTreeSet::new();
        for _ in 0..5 {
            let port = pick_unused_port().ok_or(PortpickerError)?;
            if !seen.insert(port) {
                return Err(PortpickerError);
            }
            ports.push(port);
        }
        Ok(PortPlan {
            shell_port: ports[0],
            iopub_port: ports[1],
            stdin_port: ports[2],
            heartbeat_port: ports[3],
            control_port: ports[4],
            ports_cached: true,
        })
    }
}
