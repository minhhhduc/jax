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
