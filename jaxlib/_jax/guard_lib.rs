//! Python-free contract for `jaxlib._jax.guard_lib`.

use std::sync::{Arc, Mutex, OnceLock};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum TransferGuardLevel {
    Allow = 0,
    Log = 1,
    Disallow = 2,
    LogExplicit = 3,
    DisallowExplicit = 4,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum GarbageCollectionGuardLevel {
    Allow = 0,
    Log = 1,
    Fatal = 2,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
struct Values {
    host_to_device: Option<TransferGuardLevel>,
    device_to_device: Option<TransferGuardLevel>,
    device_to_host: Option<TransferGuardLevel>,
    explicit_device_put: bool,
    explicit_device_get: bool,
    garbage_collect_array: Option<GarbageCollectionGuardLevel>,
}

#[derive(Clone, Default)]
pub struct GuardState {
    values: Arc<Mutex<Values>>,
}

impl GuardState {
    fn read<R>(&self, f: impl FnOnce(&Values) -> R) -> R {
        f(&self
            .values
            .lock()
            .unwrap_or_else(|error| error.into_inner()))
    }

    fn update(&self, f: impl FnOnce(&mut Values)) {
        f(&mut self
            .values
            .lock()
            .unwrap_or_else(|error| error.into_inner()));
    }

    pub fn host_to_device(&self) -> Option<TransferGuardLevel> {
        self.read(|values| values.host_to_device)
    }

    pub fn set_host_to_device(&self, value: Option<TransferGuardLevel>) {
        self.update(|values| values.host_to_device = value);
    }

    pub fn device_to_device(&self) -> Option<TransferGuardLevel> {
        self.read(|values| values.device_to_device)
    }

    pub fn set_device_to_device(&self, value: Option<TransferGuardLevel>) {
        self.update(|values| values.device_to_device = value);
    }

    pub fn device_to_host(&self) -> Option<TransferGuardLevel> {
        self.read(|values| values.device_to_host)
    }

    pub fn set_device_to_host(&self, value: Option<TransferGuardLevel>) {
        self.update(|values| values.device_to_host = value);
    }

    pub fn explicit_device_put(&self) -> bool {
        self.read(|values| values.explicit_device_put)
    }

    pub fn set_explicit_device_put(&self, value: bool) {
        self.update(|values| values.explicit_device_put = value);
    }

    pub fn explicit_device_get(&self) -> bool {
        self.read(|values| values.explicit_device_get)
    }

    pub fn set_explicit_device_get(&self, value: bool) {
        self.update(|values| values.explicit_device_get = value);
    }

    pub fn garbage_collect_array(&self) -> Option<GarbageCollectionGuardLevel> {
        self.read(|values| values.garbage_collect_array)
    }

    pub fn set_garbage_collect_array(&self, value: Option<GarbageCollectionGuardLevel>) {
        self.update(|values| values.garbage_collect_array = value);
    }
}

static GLOBAL_STATE: OnceLock<GuardState> = OnceLock::new();

thread_local! {
    static THREAD_LOCAL_STATE: GuardState = GuardState::default();
}

pub fn global_state() -> GuardState {
    GLOBAL_STATE.get_or_init(GuardState::default).clone()
}

pub fn thread_local_state() -> GuardState {
    THREAD_LOCAL_STATE.with(Clone::clone)
}

pub fn update_thread_guard_global_state(_enabled: bool) {}
