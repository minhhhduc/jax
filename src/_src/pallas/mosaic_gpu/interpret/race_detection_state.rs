//! Source translation of `jax/_src/pallas/mosaic_gpu/interpret/race_detection_state.py`.

use std::collections::HashMap;
use std::sync::Mutex;

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::pallas::mosaic::interpret::params::OnRace;
use crate::_src::pallas::mosaic::interpret::vector_clock::NpVectorClock;

#[derive(Clone, Debug)]
struct UnionAccess {
    thread: String,
    clock: NpVectorClock,
    alias_group: usize,
    is_write: bool,
    user_frame: String,
}

/// GPU race detector extending `RefUnion` alias-group happens-before checks.
#[derive(Debug)]
pub struct GPURaceDetectionState {
    pub on_race: OnRace,
    lock: Mutex<Inner>,
}

#[derive(Debug, Default)]
struct Inner {
    ref_union_members: HashMap<String, (String, usize)>,
    union_accesses: HashMap<String, Vec<UnionAccess>>,
    races_found: bool,
}

impl GPURaceDetectionState {
    pub fn new(on_race: OnRace) -> Self {
        Self {
            on_race,
            lock: Mutex::new(Inner::default()),
        }
    }

    pub fn races_found(&self) -> bool {
        self.lock.lock().unwrap().races_found
    }

    pub fn reset(&self) {
        *self.lock.lock().unwrap() = Inner::default();
    }

    pub fn tag_ref_union_member(
        &self,
        key: impl Into<String>,
        union: impl Into<String>,
        alias_group: usize,
    ) {
        self.lock
            .lock()
            .unwrap()
            .ref_union_members
            .insert(key.into(), (union.into(), alias_group));
    }

    pub fn check_ref_union(
        &self,
        thread: &str,
        clock: &NpVectorClock,
        buffer_key: &str,
        is_write: bool,
        source_info: Option<&str>,
    ) -> Result<(), CoreIrError> {
        let membership = {
            self.lock
                .lock()
                .unwrap()
                .ref_union_members
                .get(buffer_key)
                .cloned()
        };
        let Some((union, group)) = membership else {
            return Ok(());
        };
        let user_frame = source_info.unwrap_or("pallas_call").to_owned();

        let prior = {
            let mut inner = self.lock.lock().unwrap();
            let accesses = inner.union_accesses.entry(union).or_default();
            let prior = accesses.clone();
            accesses.push(UnionAccess {
                thread: thread.to_owned(),
                clock: clock.clone(),
                alias_group: group,
                is_write,
                user_frame: user_frame.clone(),
            });
            prior
        };

        let describe = |writing: bool, in_group: usize, frame: &str| {
            let kind = if writing { "write" } else { "read" };
            format!("{kind} of alias group {in_group}, {frame}")
        };

        let last_write = prior.iter().rposition(|a| a.is_write);
        for (i, other) in prior.iter().enumerate() {
            if other.alias_group == group || !(is_write || other.is_write) {
                continue;
            }
            if other.clock.ordered(clock) {
                if is_write || Some(i) != last_write {
                    continue;
                }
                return Err(CoreIrError::Source(SourceError::new(
                    SourceErrorClass::ValueError,
                    format!(
                        "Reading `{buffer_key}` through alias group {group}, which was last written through alias group {} ({}). Per `RefUnion`: ref unions are only safe to use when the groups of refs that we intend to alias have disjoint lifetimes (i.e. one should never attempt to read data using a different ref than the one that was used to write the data).",
                        other.alias_group, other.user_frame
                    ),
                )));
            }
            let msg = format!(
                "RACE DETECTED\n  {} from {thread}\n  clock: {clock:?}\n  {} from {}\n  clock: {:?}\n",
                describe(is_write, group, &user_frame),
                describe(other.is_write, other.alias_group, &other.user_frame),
                other.thread,
                other.clock
            );
            self.lock.lock().unwrap().races_found = true;
            if self.on_race == OnRace::Raise {
                return Err(CoreIrError::Source(SourceError::new(
                    SourceErrorClass::RuntimeError,
                    msg,
                )));
            }
            return Ok(());
        }
        Ok(())
    }

    pub fn check_read(
        &self,
        thread: &str,
        clock: &NpVectorClock,
        buffer_key: &str,
        source_info: Option<&str>,
    ) -> Result<(), CoreIrError> {
        self.check_ref_union(thread, clock, buffer_key, false, source_info)
    }

    pub fn check_write(
        &self,
        thread: &str,
        clock: &NpVectorClock,
        buffer_key: &str,
        source_info: Option<&str>,
    ) -> Result<(), CoreIrError> {
        self.check_ref_union(thread, clock, buffer_key, true, source_info)
    }
}
