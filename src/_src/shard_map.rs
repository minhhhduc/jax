//! Port of `jax/_src/shard_map.py` (`shard_map` configuration options).

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardMapOptions {
    pub check_rep: bool,
    pub auto_axes: Vec<String>,
}

impl Default for ShardMapOptions {
    fn default() -> Self {
        Self {
            check_rep: true,
            auto_axes: Vec::new(),
        }
    }
}
