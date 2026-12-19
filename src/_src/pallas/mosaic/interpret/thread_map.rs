//! Source translation of `jax/_src/pallas/mosaic/interpret/thread_map.py`.

pub const MODULE_NAME: &str = "thread_map";
pub const TOP_LEVEL_TOKEN_VALUE: i32 = 42;
pub const NESTED_TOKEN_VALUE: i32 = 1337;

/// Executes `f(thread_id, token)` across `num_threads` threads using `std::thread::scope`.
///
/// Mirrors the upstream control flow:
/// - `num_threads == 1`: executes inline with the caller's `token`.
/// - `num_threads > 1`: executes concurrently with `NESTED_TOKEN_VALUE`, collecting
///   the first error (if any) and returning the caller's `token` on success.
pub fn thread_map<F, E>(num_threads: usize, token: i32, f: F) -> Result<i32, E>
where
    F: Fn(i32, i32) -> Result<(), E> + Sync,
    E: Send,
{
    if num_threads <= 1 {
        f(0, token)?;
        return Ok(token);
    }

    let results: Vec<Result<(), E>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..num_threads)
            .map(|i| {
                let f_ref = &f;
                scope.spawn(move || f_ref(i as i32, NESTED_TOKEN_VALUE))
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("thread_map worker panicked"))
            .collect()
    });

    for res in results {
        res?;
    }
    Ok(token)
}
