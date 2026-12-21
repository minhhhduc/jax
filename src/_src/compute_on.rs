//! Port of `jax/_src/compute_on.py` (scoped compute placement context).

use std::cell::RefCell;

thread_local! {
    static COMPUTE_TYPE: RefCell<Option<String>> = const { RefCell::new(None) };
}

pub fn check_valid_compute_type(c_type: &str) -> Result<(), String> {
    if matches!(c_type, "device_host" | "device" | "tpu_sparsecore")
        || c_type.starts_with("gpu_stream:")
    {
        Ok(())
    } else {
        Err(format!(
            "Invalid compute type {c_type}. Current supported values are `device_host`, `device`, `tpu_sparsecore`, and `gpu_stream:#`."
        ))
    }
}

pub fn current_compute_type() -> Option<String> {
    COMPUTE_TYPE.with(|cell| cell.borrow().clone())
}

pub struct ComputeTypeGuard {
    prev: Option<String>,
    restore: bool,
}

impl Drop for ComputeTypeGuard {
    fn drop(&mut self) {
        if self.restore {
            let prev = self.prev.take();
            COMPUTE_TYPE.with(|cell| {
                *cell.borrow_mut() = prev;
            });
        }
    }
}

pub fn extend_compute_type(c_type: Option<&str>) -> Result<ComputeTypeGuard, String> {
    let Some(ct) = c_type else {
        return Ok(ComputeTypeGuard {
            prev: None,
            restore: false,
        });
    };
    check_valid_compute_type(ct)?;
    let prev = COMPUTE_TYPE.with(|cell| cell.borrow_mut().replace(ct.to_owned()));
    Ok(ComputeTypeGuard {
        prev,
        restore: true,
    })
}

/// Front-end options carried by the `experimental.compute_on` decorator.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComputeOnOptions {
    pub compute_type: String,
    pub out_memory_spaces: Vec<String>,
    pub compiler_options: Option<String>,
}

impl ComputeOnOptions {
    pub fn new<I, S>(compute_type: impl Into<String>, out_memory_spaces: I) -> Result<Self, String>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let compute_type = compute_type.into();
        check_valid_compute_type(&compute_type)?;
        Ok(Self {
            compute_type,
            out_memory_spaces: out_memory_spaces.into_iter().map(Into::into).collect(),
            compiler_options: None,
        })
    }

    pub fn with_compiler_options(mut self, compiler_options: impl Into<String>) -> Self {
        self.compiler_options = Some(compiler_options.into());
        self
    }
}

/// A validated callable wrapper for the host-side `compute_on` contract.
#[derive(Debug, Clone)]
pub struct ComputeOn<F> {
    function: F,
    options: ComputeOnOptions,
}

impl<F> ComputeOn<F> {
    pub fn options(&self) -> &ComputeOnOptions {
        &self.options
    }
}

impl<F> ComputeOn<F> {
    pub fn apply<T, U>(&self, input: T) -> U
    where
        F: Fn(T) -> U,
    {
        let _guard = extend_compute_type(Some(&self.options.compute_type))
            .expect("ComputeOnOptions validates compute_type");
        (self.function)(input)
    }
}

pub fn compute_on<F>(function: F, options: ComputeOnOptions) -> ComputeOn<F> {
    ComputeOn { function, options }
}
