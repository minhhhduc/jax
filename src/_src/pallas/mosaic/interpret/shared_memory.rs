//! Source translation of `jax/_src/pallas/mosaic/interpret/shared_memory.py`
//! (`Semaphore` with condvar signaling, counts, and vector-clock happens-before).

use std::sync::{Condvar, Mutex};

use crate::_src::pallas::mosaic::interpret::vector_clock::NpVectorClock;

#[derive(Debug)]
struct SemaphoreState {
    count_by_core: Vec<i32>,
    clocks: Vec<Option<NpVectorClock>>,
}

/// Thread-safe interpreter semaphore with optional vector-clock synchronization.
#[derive(Debug)]
pub struct Semaphore {
    pub id: usize,
    pub detect_races: bool,
    lock: Mutex<SemaphoreState>,
    cv: Condvar,
}

impl Semaphore {
    pub fn new(id: usize, num_cores: usize, detect_races: bool) -> Self {
        Self {
            id,
            detect_races,
            lock: Mutex::new(SemaphoreState {
                count_by_core: vec![0; num_cores],
                clocks: vec![None; num_cores],
            }),
            cv: Condvar::new(),
        }
    }

    pub fn num_cores(&self) -> usize {
        self.lock.lock().unwrap().count_by_core.len()
    }

    /// Increments the semaphore count on `global_core_id` by `inc` and updates
    /// its recorded vector clock when race detection is enabled.
    pub fn signal(&self, inc: i32, global_core_id: usize, clock: Option<&NpVectorClock>) {
        let mut state = self.lock.lock().unwrap();
        state.count_by_core[global_core_id] += inc;
        if self.detect_races {
            if let Some(c) = clock {
                match &mut state.clocks[global_core_id] {
                    Some(existing) => existing.update(c),
                    None => state.clocks[global_core_id] = Some(c.clone()),
                }
            }
        }
        self.cv.notify_all();
    }

    pub fn read(&self, global_core_id: usize) -> i32 {
        self.lock.lock().unwrap().count_by_core[global_core_id]
    }

    /// Blocks until `count_by_core[global_core_id] >= value`, decrements it by
    /// `value`, and returns the joined vector clock if race detection is enabled.
    pub fn wait(&self, value: i32, global_core_id: usize) -> Option<NpVectorClock> {
        let mut state = self.lock.lock().unwrap();
        while state.count_by_core[global_core_id] < value {
            state = self.cv.wait(state).unwrap();
        }
        state.count_by_core[global_core_id] -= value;
        if self.detect_races {
            state.clocks[global_core_id].clone()
        } else {
            None
        }
    }
}
