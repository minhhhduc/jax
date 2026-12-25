//! Source translation of `jax/_src/pallas/mosaic/interpret/race_detection_state.py`.

use std::collections::HashMap;
use std::sync::Mutex;

use super::params::OnRace;
use super::utils::RangeEntry;
use super::vector_clock::NpVectorClock;

pub const MODULE_NAME: &str = "race_detection_state";

fn range_entry_to_bounds(entry: RangeEntry) -> (isize, isize) {
    match entry {
        RangeEntry::Index(i) => (i, i + 1),
        RangeEntry::Slice { start, stop, step } => {
            assert!(step.is_none() || step == Some(1));
            (start, stop)
        }
    }
}

pub fn slices_overlap(a: RangeEntry, b: RangeEntry) -> bool {
    if matches!(a, RangeEntry::Slice { start, stop, .. } if start >= stop)
        || matches!(b, RangeEntry::Slice { start, stop, .. } if start >= stop)
    {
        return false;
    }
    let (a0, a1) = range_entry_to_bounds(a);
    let (b0, b1) = range_entry_to_bounds(b);
    (a0 <= b0 && b0 < a1) || (b0 <= a0 && a0 < b1)
}

pub fn ranges_overlap(r1: &[RangeEntry], r2: &[RangeEntry]) -> bool {
    let dimensions = r1.len().max(r2.len());
    (0..dimensions).all(|axis| match (r1.get(axis).copied(), r2.get(axis).copied()) {
        (Some(a), Some(b)) => slices_overlap(a, b),
        (Some(RangeEntry::Slice { start, stop, .. }), None)
        | (None, Some(RangeEntry::Slice { start, stop, .. })) => start < stop,
        _ => false,
    })
}

#[derive(Debug, Clone)]
struct AccessRecord {
    thread: String,
    clock: NpVectorClock,
    range: Vec<RangeEntry>,
    frame: String,
}

/// Thread-safe happens-before data race detector matching `RaceDetectionState`.
#[derive(Debug)]
pub struct RaceDetectionState {
    pub on_race: OnRace,
    reads: Mutex<HashMap<String, Vec<AccessRecord>>>,
    writes: Mutex<HashMap<String, Vec<AccessRecord>>>,
    races_found: Mutex<bool>,
}

impl Default for RaceDetectionState {
    fn default() -> Self {
        Self::new(OnRace::Raise)
    }
}

impl RaceDetectionState {
    pub fn new(on_race: OnRace) -> Self {
        Self {
            on_race,
            reads: Mutex::new(HashMap::new()),
            writes: Mutex::new(HashMap::new()),
            races_found: Mutex::new(false),
        }
    }

    pub fn races_found(&self) -> bool {
        *self.races_found.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn check_read(
        &self,
        thread: &str,
        clock: &NpVectorClock,
        buffer_key: &str,
        range: &[RangeEntry],
        user_frame: Option<&str>,
    ) -> Result<(), String> {
        let frame = user_frame.unwrap_or("pallas_call").to_owned();
        let writes_snapshot = {
            let writes = self.writes.lock().unwrap_or_else(|e| e.into_inner());
            let snap = writes.get(buffer_key).cloned().unwrap_or_default();
            let mut reads = self.reads.lock().unwrap_or_else(|e| e.into_inner());
            reads
                .entry(buffer_key.to_owned())
                .or_default()
                .push(AccessRecord {
                    thread: thread.to_owned(),
                    clock: clock.clone(),
                    range: range.to_vec(),
                    frame: frame.clone(),
                });
            snap
        };

        for w in &writes_snapshot {
            if w.clock.ordered(clock) || !ranges_overlap(range, &w.range) {
                continue;
            }
            let msg = format!(
                "RACE DETECTED\n  read of {buffer_key}[{range:?}] from {thread}, {frame}\n  clock: {:?}\n  write of {buffer_key}[{:?}] from {}, {}\n  clock: {:?}\n",
                clock.clock, w.range, w.thread, w.frame, w.clock.clock
            );
            *self.races_found.lock().unwrap_or_else(|e| e.into_inner()) = true;
            if self.on_race == OnRace::Raise {
                return Err(msg);
            }
            return Ok(());
        }
        Ok(())
    }

    pub fn check_write(
        &self,
        thread: &str,
        clock: &NpVectorClock,
        buffer_key: &str,
        range: &[RangeEntry],
        user_frame: Option<&str>,
    ) -> Result<(), String> {
        let frame = user_frame.unwrap_or("pallas_call").to_owned();
        let (reads_snap, writes_snap) = {
            let reads = self.reads.lock().unwrap_or_else(|e| e.into_inner());
            let rs = reads.get(buffer_key).cloned().unwrap_or_default();
            let mut writes = self.writes.lock().unwrap_or_else(|e| e.into_inner());
            let ws = writes.get(buffer_key).cloned().unwrap_or_default();
            writes
                .entry(buffer_key.to_owned())
                .or_default()
                .push(AccessRecord {
                    thread: thread.to_owned(),
                    clock: clock.clone(),
                    range: range.to_vec(),
                    frame: frame.clone(),
                });
            (rs, ws)
        };

        for prev in reads_snap.iter().chain(writes_snap.iter()) {
            if prev.clock.ordered(clock) || !ranges_overlap(range, &prev.range) {
                continue;
            }
            let msg = format!(
                "RACE DETECTED\n  write of {buffer_key}[{range:?}] from {thread}, {frame}\n  clock: {:?}\n  conflict on {buffer_key}[{:?}] from {}, {}\n  clock: {:?}\n",
                clock.clock, prev.range, prev.thread, prev.frame, prev.clock.clock
            );
            *self.races_found.lock().unwrap_or_else(|e| e.into_inner()) = true;
            if self.on_race == OnRace::Raise {
                return Err(msg);
            }
            return Ok(());
        }
        Ok(())
    }
}
