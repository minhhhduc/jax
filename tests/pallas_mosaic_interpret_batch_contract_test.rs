use jax::_src::core::{CoreIrError, SourceError};
use jax::_src::pallas::mosaic::interpret::{
    interpret_pallas_call::{
        DMA, DmaState, MemoryAccess, PallasCallContract, current_tpu_interpret_mode,
        force_tpu_interpret_mode, get, get_barrier_semaphore, ordering_barrier,
        reset_tpu_interpret_mode_state, set_tpu_interpret_mode,
    },
    params::InterpretParams,
    shared_memory::{Buffer, Semaphore, SharedMemory},
    utils::RangeEntry,
    vector_clock::NpVectorClock,
};

fn source_error(error: CoreIrError) -> SourceError {
    match error {
        CoreIrError::Source(error) => error,
        other => panic!("expected source error, got {other:?}"),
    }
}

#[test]
fn shared_memory_buffer_contract_preserves_shape_and_refcount_checks() {
    let mut buffer = Buffer::new(vec![4, 8], "f32", 4, 2, Some(vec![3, 8])).unwrap();
    assert_eq!(buffer.size(), 4 * 8 * 4);
    assert_eq!(buffer.logical_shape, vec![3, 8]);
    assert!(!buffer.has_zero_ref_count());
    buffer.decrease_ref_count().unwrap();
    buffer.decrease_ref_count().unwrap();
    assert!(buffer.has_zero_ref_count());

    let error = source_error(Buffer::new(vec![2], "f32", 4, 1, Some(vec![3])).unwrap_err());
    assert!(error.message.contains("cannot be bigger"));
}

#[test]
fn semaphore_and_shared_memory_ids_match_source_contract() {
    let params = InterpretParams::default();
    let memory = SharedMemory::new(2, 2, &params).unwrap();
    assert_eq!(memory.num_cores(), 4);
    assert_eq!(memory.get_global_core_id(1, 1), 3);
    assert_eq!(memory.global_core_id_to_thread(2), (1, 0));
    assert_eq!(memory.allocate_semaphores((0, 0), 2), 2000);
    memory.guarantee_semaphore_with_fixed_id(9);
    let (semaphores, clock) = memory
        .get_semaphores_and_increment_clock(&[Some(2000), Some(9), None], 0)
        .unwrap();
    assert!(semaphores[0].is_some());
    assert!(semaphores[1].is_some());
    assert!(semaphores[2].is_none());
    assert!(clock.is_none());

    let sem = Semaphore::new(1, 2, true);
    let clock = NpVectorClock { clock: vec![1, 0] };
    sem.signal(3, 1, Some(&clock));
    assert_eq!(sem.wait(3, 1), Some(clock));
}

#[test]
fn interpret_state_descriptors_and_native_boundaries_are_explicit() {
    reset_tpu_interpret_mode_state();
    set_tpu_interpret_mode(None);
    assert!(current_tpu_interpret_mode().is_none());
    let params = InterpretParams::default();
    assert_eq!(
        force_tpu_interpret_mode(params.clone(), current_tpu_interpret_mode),
        Some(params)
    );
    assert_eq!(ordering_barrier(42), 42);
    assert_eq!(get_barrier_semaphore(7, 0, 12).unwrap(), (7, 12));

    let access = MemoryAccess {
        device_id: 0,
        local_core_id: 0,
        memory_space: 1,
        buffer_id: 2,
        transforms: vec![RangeEntry::Slice {
            start: 0,
            stop: 4,
            step: None,
        }],
    };
    assert!(matches!(
        get(0, &access),
        Err(CoreIrError::UnsupportedProvider { .. })
    ));
    assert!(matches!(
        jax::_src::pallas::mosaic::interpret::interpret_pallas_call::interpret_pallas_call(
            &PallasCallContract::default()
        ),
        Err(CoreIrError::UnsupportedProvider { .. })
    ));

    let dma = DMA {
        id: 1,
        src_device_id: 0,
        src_local_core_id: 1,
        src_memory_space: 0,
        src_buffer_id: 2,
        src_transforms: Vec::new(),
        dst_device_id: 1,
        dst_local_core_id: 0,
        dst_memory_space: 0,
        dst_buffer_id: 3,
        dst_transforms: Vec::new(),
        src_sem_id: None,
        dst_sem_id: 4,
        virtual_device_id: 5,
        clock: None,
        num_cores_per_device: 2,
        detect_races: false,
        data_size_bytes: Some(16),
        state: DmaState::STARTED,
    };
    assert_eq!(dma.data_size().unwrap(), 16);
    assert_eq!(dma.src_global_core_id(), 1);
    assert_eq!(dma.dst_global_core_id(), 2);
}
