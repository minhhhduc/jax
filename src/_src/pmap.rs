//! Port of `jax/_src/pmap.py` (`pmap` configuration options).

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PmapOptions {
    pub axis_name: Option<String>,
    pub in_axes: Option<usize>,
    pub out_axes: Option<usize>,
    pub static_broadcasted_argnums: Vec<usize>,
    pub donate_argnums: Vec<usize>,
}

impl Default for PmapOptions {
    fn default() -> Self {
        Self {
            axis_name: None,
            in_axes: Some(0),
            out_axes: Some(0),
            static_broadcasted_argnums: Vec::new(),
            donate_argnums: Vec::new(),
        }
    }
}
