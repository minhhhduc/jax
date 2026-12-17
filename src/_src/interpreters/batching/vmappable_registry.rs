use std::any::{Any, TypeId};
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, LazyLock, RwLock};

use super::{
    BatchProvider, BatchTrace, CoreIrError, CoreIrValue, Infer, OutAxisDest, Sum, TraceRef,
};

pub type ToEltContinuation = Arc<
    dyn Fn(
            &dyn BatchProvider,
            &TraceRef<BatchTrace>,
            &CoreIrValue,
            Option<isize>,
        ) -> Result<CoreIrValue, CoreIrError>
        + Send
        + Sync,
>;

pub type ToEltHandler = Arc<
    dyn Fn(
            &ToEltContinuation,
            &dyn BatchProvider,
            &TraceRef<BatchTrace>,
            &CoreIrValue,
            Option<isize>,
        ) -> Result<CoreIrValue, CoreIrError>
        + Send
        + Sync,
>;

pub type FromEltContinuation = Arc<
    dyn Fn(
            &dyn BatchProvider,
            &TraceRef<BatchTrace>,
            usize,
            bool,
            usize,
            CoreIrValue,
            &OutAxisDest,
        ) -> Result<CoreIrValue, CoreIrError>
        + Send
        + Sync,
>;

pub type FromEltHandler = Arc<
    dyn Fn(
            &FromEltContinuation,
            &dyn BatchProvider,
            &TraceRef<BatchTrace>,
            usize,
            bool,
            usize,
            CoreIrValue,
            &OutAxisDest,
        ) -> Result<CoreIrValue, CoreIrError>
        + Send
        + Sync,
>;

/// Source `MakeIotaHandler`: receives the axis-size value, not a converted
/// integer, so custom axis-size types keep their identity.
pub type MakeIotaHandler =
    Arc<dyn Fn(&dyn BatchProvider, &CoreIrValue) -> Result<CoreIrValue, CoreIrError> + Send + Sync>;

struct VmappableEntry {
    // Keep the source tuple `(spec_type, axis_size_type)` alongside the
    // handlers. Rust's TypeId registry has no dynamic class lookup, but the
    // identities still matter to callers that inspect or extend the entry.
    _spec_type: TypeId,
    _axis_size_type: TypeId,
}

static VMAPPABLES: LazyLock<RwLock<HashMap<TypeId, VmappableEntry>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));
static SPEC_TYPES: LazyLock<RwLock<HashSet<TypeId>>> = LazyLock::new(|| {
    let mut set = HashSet::new();
    // Source initialization adds the built-in `Sum` and `Infer` marker
    // classes before any vmappable registration occurs.
    set.insert(TypeId::of::<Sum>());
    set.insert(TypeId::of::<Infer>());
    RwLock::new(set)
});
static TO_ELT_HANDLERS: LazyLock<RwLock<HashMap<TypeId, ToEltHandler>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));
static FROM_ELT_HANDLERS: LazyLock<RwLock<HashMap<TypeId, FromEltHandler>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));
static MAKE_IOTA_HANDLERS: LazyLock<RwLock<HashMap<TypeId, MakeIotaHandler>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));

pub(super) fn register(
    data_type: TypeId,
    spec_type: TypeId,
    axis_size_type: TypeId,
    to_elt_handler: ToEltHandler,
    from_elt_handler: FromEltHandler,
    make_iota_handler: Option<MakeIotaHandler>,
) {
    {
        let mut map = VMAPPABLES.write().expect("vmappables lock poisoned");
        map.insert(
            data_type,
            VmappableEntry {
                _spec_type: spec_type,
                _axis_size_type: axis_size_type,
            },
        );
    }
    {
        let mut set = SPEC_TYPES.write().expect("spec_types lock poisoned");
        set.insert(spec_type);
    }
    let old_to_elt = {
        let mut map = TO_ELT_HANDLERS
            .write()
            .expect("to_elt_handlers lock poisoned");
        map.insert(data_type, to_elt_handler)
    };
    drop(old_to_elt);
    let old_from_elt = {
        let mut map = FROM_ELT_HANDLERS
            .write()
            .expect("from_elt_handlers lock poisoned");
        map.insert(data_type, from_elt_handler)
    };
    drop(old_from_elt);
    if let Some(iota) = make_iota_handler {
        let old_iota = {
            let mut map = MAKE_IOTA_HANDLERS
                .write()
                .expect("make_iota_handlers lock poisoned");
            map.insert(axis_size_type, iota)
        };
        drop(old_iota);
    }
}

pub(super) fn unregister(_data_type: TypeId) {}

pub(super) fn make_iota_handler(type_id: TypeId) -> Option<MakeIotaHandler> {
    MAKE_IOTA_HANDLERS
        .read()
        .expect("make_iota_handlers lock poisoned")
        .get(&type_id)
        .map(Arc::clone)
}

pub(super) fn to_elt_handler(type_id: TypeId) -> Option<ToEltHandler> {
    TO_ELT_HANDLERS
        .read()
        .expect("to_elt_handlers lock poisoned")
        .get(&type_id)
        .map(Arc::clone)
}

pub(super) fn from_elt_handler(type_id: TypeId) -> Option<FromEltHandler> {
    FROM_ELT_HANDLERS
        .read()
        .expect("from_elt_handlers lock poisoned")
        .get(&type_id)
        .map(Arc::clone)
}

pub(super) fn is_vmappable(value: &CoreIrValue) -> bool {
    let type_id = (&**value as &dyn Any).type_id();
    VMAPPABLES
        .read()
        .expect("vmappables lock poisoned")
        .contains_key(&type_id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    struct Data;
    struct OldSpec;
    struct NewSpec;
    struct OldAxis;
    struct NewAxis;

    #[derive(Debug, PartialEq, Eq)]
    struct Observation {
        phase: &'static str,
        metadata_is_new: bool,
        spec_is_new: bool,
        reentrant_lookup: bool,
        to_is_new: bool,
        from_is_new: bool,
    }

    struct DropState {
        data_type: TypeId,
        new_spec: TypeId,
        new_axis: TypeId,
        new_to: Mutex<Option<ToEltHandler>>,
        new_from: Mutex<Option<FromEltHandler>>,
        observations: Mutex<Vec<Observation>>,
    }

    struct DropProbe {
        state: Arc<DropState>,
        phase: &'static str,
    }

    impl Drop for DropProbe {
        fn drop(&mut self) {
            let metadata_is_new = VMAPPABLES
                .read()
                .expect("vmappables lock poisoned")
                .get(&self.state.data_type)
                .map(|entry| {
                    entry._spec_type == self.state.new_spec
                        && entry._axis_size_type == self.state.new_axis
                })
                .unwrap_or(false);
            let spec_is_new = SPEC_TYPES
                .read()
                .expect("spec_types lock poisoned")
                .contains(&self.state.new_spec);
            let value: CoreIrValue = Arc::new(Data);
            let reentrant_lookup = is_vmappable(&value);
            let current_to = TO_ELT_HANDLERS
                .read()
                .expect("to_elt_handlers lock poisoned")
                .get(&self.state.data_type)
                .map(Arc::clone);
            let current_from = FROM_ELT_HANDLERS
                .read()
                .expect("from_elt_handlers lock poisoned")
                .get(&self.state.data_type)
                .map(Arc::clone);
            let to_is_new = self
                .state
                .new_to
                .lock()
                .expect("new_to lock poisoned")
                .as_ref()
                .zip(current_to.as_ref())
                .is_some_and(|(expected, current)| Arc::ptr_eq(expected, current));
            let from_is_new = self
                .state
                .new_from
                .lock()
                .expect("new_from lock poisoned")
                .as_ref()
                .zip(current_from.as_ref())
                .is_some_and(|(expected, current)| Arc::ptr_eq(expected, current));
            self.state
                .observations
                .lock()
                .expect("observations lock poisoned")
                .push(Observation {
                    phase: self.phase,
                    metadata_is_new,
                    spec_is_new,
                    reentrant_lookup,
                    to_is_new,
                    from_is_new,
                });
        }
    }

    #[test]
    fn registration_replaces_source_tables_in_order() {
        assert!(
            SPEC_TYPES
                .read()
                .expect("spec_types lock poisoned")
                .contains(&TypeId::of::<Sum>())
        );
        assert!(
            SPEC_TYPES
                .read()
                .expect("spec_types lock poisoned")
                .contains(&TypeId::of::<Infer>())
        );
        let state = Arc::new(DropState {
            data_type: TypeId::of::<Data>(),
            new_spec: TypeId::of::<NewSpec>(),
            new_axis: TypeId::of::<NewAxis>(),
            new_to: Mutex::new(None),
            new_from: Mutex::new(None),
            observations: Mutex::new(Vec::new()),
        });
        register(
            TypeId::of::<Data>(),
            TypeId::of::<OldSpec>(),
            TypeId::of::<OldAxis>(),
            Arc::new(|_, _, _, value, _| Ok(Arc::clone(value))),
            Arc::new(|_, _, _, _, _, _, value, _| Ok(value)),
            None,
        );

        let old_to: ToEltHandler = {
            let probe = DropProbe {
                state: Arc::clone(&state),
                phase: "to",
            };
            Arc::new(move |_, _, _, value, _| {
                let _ = &probe;
                Ok(Arc::clone(value))
            })
        };
        let old_from: FromEltHandler = {
            let probe = DropProbe {
                state: Arc::clone(&state),
                phase: "from",
            };
            Arc::new(move |_, _, _, _, _, _, value, _| {
                let _ = &probe;
                Ok(value)
            })
        };
        register(
            TypeId::of::<Data>(),
            TypeId::of::<OldSpec>(),
            TypeId::of::<OldAxis>(),
            old_to,
            old_from,
            None,
        );

        let new_to: ToEltHandler = Arc::new(|_, _, _, value, _| Ok(Arc::clone(value)));
        let new_from: FromEltHandler = Arc::new(|_, _, _, _, _, _, value, _| Ok(value));
        *state.new_to.lock().expect("new_to lock poisoned") = Some(Arc::clone(&new_to));
        *state.new_from.lock().expect("new_from lock poisoned") = Some(Arc::clone(&new_from));
        register(
            TypeId::of::<Data>(),
            TypeId::of::<NewSpec>(),
            TypeId::of::<NewAxis>(),
            new_to,
            new_from,
            None,
        );

        assert_eq!(
            *state
                .observations
                .lock()
                .expect("observations lock poisoned"),
            vec![
                Observation {
                    phase: "to",
                    metadata_is_new: true,
                    spec_is_new: true,
                    reentrant_lookup: true,
                    to_is_new: true,
                    from_is_new: false,
                },
                Observation {
                    phase: "from",
                    metadata_is_new: true,
                    spec_is_new: true,
                    reentrant_lookup: true,
                    to_is_new: true,
                    from_is_new: true,
                },
            ]
        );

        VMAPPABLES
            .write()
            .expect("vmappables lock poisoned")
            .remove(&TypeId::of::<Data>());
        TO_ELT_HANDLERS
            .write()
            .expect("to_elt_handlers lock poisoned")
            .remove(&TypeId::of::<Data>());
        FROM_ELT_HANDLERS
            .write()
            .expect("from_elt_handlers lock poisoned")
            .remove(&TypeId::of::<Data>());
    }
}
