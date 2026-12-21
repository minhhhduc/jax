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

impl ShardMapOptions {
    pub fn new<I, S>(check_rep: bool, auto_axes: I) -> Result<Self, String>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let auto_axes = auto_axes.into_iter().map(Into::into).collect::<Vec<_>>();
        if auto_axes.iter().any(|axis| axis.is_empty()) {
            return Err("shard_map auto axis names must be non-empty".into());
        }
        Ok(Self {
            check_rep,
            auto_axes,
        })
    }
}

/// Deprecated `experimental.shard_map` callable boundary.
#[derive(Debug, Clone)]
pub struct ShardMap<F> {
    function: F,
    options: ShardMapOptions,
}

impl<F> ShardMap<F> {
    pub fn options(&self) -> &ShardMapOptions {
        &self.options
    }
}

impl<F> ShardMap<F> {
    pub fn apply<T, U>(&self, input: T) -> U
    where
        F: Fn(T) -> U,
    {
        (self.function)(input)
    }
}

pub fn shard_map<F>(function: F, options: ShardMapOptions) -> ShardMap<F> {
    ShardMap { function, options }
}
