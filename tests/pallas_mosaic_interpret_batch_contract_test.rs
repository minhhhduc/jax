use jax::_src::core::{CoreIrError, SourceError};
use jax::_src::pallas::mosaic::interpret::{
    interpret_pallas_call::{
        DMA, DmaRequest, DmaState, MemoryAccess, PallasCallContract, SemaphoreRequest,
        current_tpu_interpret_mode, dma_start, dma_wait, force_tpu_interpret_mode, get,
        get_barrier_semaphore, ordering_barrier, reset_tpu_interpret_mode_state,
        semaphore_signal, semaphore_wait, set_tpu_interpret_mode, store, swap,
    },
    params::{InterpretParams, SharedInterpretParams},
    shared_memory::{Buffer, Semaphore, SharedMemory},
    utils::{RangeEntry, TpuLoggingInfo, clip_range_to_shape, get_indices, get_next_indices,
        is_range_out_of_bounds_for_shape},
    vector_clock::NpVectorClock,
};
use jax::_src::pallas::mosaic::interpret::thread_map::{
    thread_map, NESTED_TOKEN_VALUE, TOP_LEVEL_TOKEN_VALUE,
};
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Arc, Barrier};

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

#[test]
fn interpret_params_ranges_and_logging_match_source_contracts() {
    let params = SharedInterpretParams::default();
    assert_eq!(params.get_vector_clock_size(2).unwrap(), 4);
    let mut invalid = params.clone();
    invalid.num_cores_or_threads = 0;
    assert!(invalid.validate().is_err());
    invalid.num_cores_or_threads = 2;
    invalid.vector_clock_size = Some(4);
    assert!(invalid.get_vector_clock_size(2).is_err());
    assert_eq!(InterpretParams::default().num_cores_per_device(), 1);

    let range = [RangeEntry::Slice {
        start: 1,
        stop: 5,
        step: None,
    }];
    assert!(is_range_out_of_bounds_for_shape(&range, &[4]));
    assert_eq!(
        clip_range_to_shape(&range, &[4]),
        Some(vec![RangeEntry::Slice {
            start: 1,
            stop: 4,
            step: None,
        }])
    );
    assert_eq!(get_indices(&[2, 3], 4).unwrap(), vec![1, 1]);
    assert_eq!(get_next_indices(&[2, 3], &[1, 2]), vec![0, 0]);

    let info = TpuLoggingInfo {
        device_id: 1,
        local_core_id: 2,
    };
    assert_eq!(
        info.format(" first \n second ", Some("trace")),
        "Device 1, core 2: trace -- first\nDevice 1, core 2: trace -- second"
    );
}

#[test]
fn interpret_dma_and_semaphore_callbacks_remain_provider_boundaries() {
    let access = MemoryAccess {
        device_id: 0,
        local_core_id: 0,
        memory_space: 0,
        buffer_id: 1,
        transforms: Vec::new(),
    };
    let request = DmaRequest {
        source: access.clone(),
        destination: access.clone(),
        dst_sem_id: 2,
        src_sem_id: None,
    };
    assert!(matches!(
        dma_start(0, &request),
        Err(CoreIrError::UnsupportedProvider { .. })
    ));
    assert!(matches!(
        dma_wait(0, 0, 0, 2, 16),
        Err(CoreIrError::UnsupportedProvider { .. })
    ));
    let semaphore = SemaphoreRequest {
        device_id: 0,
        local_core_id: 0,
        sem_id: 2,
        value: 1,
        target_device_id: None,
        target_local_core_id: None,
    };
    assert!(matches!(
        semaphore_signal(0, &semaphore),
        Err(CoreIrError::UnsupportedProvider { .. })
    ));
    assert!(matches!(
        semaphore_wait(0, &semaphore),
        Err(CoreIrError::UnsupportedProvider { .. })
    ));
    assert!(matches!(
        store(0, &access, &jax::_src::pallas::mosaic::interpret::interpret_pallas_call::MemoryValueDescriptor {
            shape: vec![1],
            dtype: "f32".to_owned(),
        }),
        Err(CoreIrError::UnsupportedProvider { .. })
    ));
    assert!(matches!(
        swap(
            0,
            &access,
            &jax::_src::pallas::mosaic::interpret::interpret_pallas_call::MemoryValueDescriptor {
                shape: vec![1],
                dtype: "f32".to_owned(),
            },
            None,
        ),
        Err(CoreIrError::UnsupportedProvider { .. })
    ));
}

#[test]
fn distributed_interpret_modes_preserve_dma_and_race_contracts() {
    for mode in [
        jax::_src::pallas::mosaic::interpret::params::DmaExecutionMode::Eager,
        jax::_src::pallas::mosaic::interpret::params::DmaExecutionMode::OnWait,
    ] {
        let params = InterpretParams {
            shared: SharedInterpretParams {
                detect_races: true,
                num_cores_or_threads: 2,
                ..SharedInterpretParams::default()
            },
            dma_execution_mode: mode,
            ..InterpretParams::default()
        };
        assert!(params.shared.validate().is_ok());
        assert_eq!(params.num_cores_per_device(), 2);
        assert_eq!(params.shared.get_vector_clock_size(4).unwrap(), 16);
        assert_eq!(params.dma_execution_mode, mode);
    }

    let mut params = SharedInterpretParams::default();
    params.num_cores_or_threads = 2;
    params.vector_clock_size = Some(9);
    assert_eq!(params.get_vector_clock_size(4).unwrap(), 9);
    params.vector_clock_size = Some(8);
    let error = params.get_vector_clock_size(4).unwrap_err();
    assert!(source_error(error)
        .message
        .contains("must be greater than the total number of cores/threads"));
}

#[test]
fn interpret_thread_map_waits_for_workers_and_preserves_token_contract() {
    let barrier = Arc::new(Barrier::new(4));
    let ids = Arc::new(AtomicI32::new(0));
    let token = thread_map(4, TOP_LEVEL_TOKEN_VALUE, {
        let barrier = Arc::clone(&barrier);
        let ids = Arc::clone(&ids);
        move |thread_id, token| -> Result<(), &'static str> {
            assert_eq!(token, NESTED_TOKEN_VALUE);
            ids.fetch_add(thread_id + 1, Ordering::SeqCst);
            barrier.wait();
            Ok(())
        }
    })
    .unwrap();
    assert_eq!(token, TOP_LEVEL_TOKEN_VALUE);
    assert_eq!(ids.load(Ordering::SeqCst), 10);

    let inline = thread_map(1, 7, |thread_id, token| {
        assert_eq!((thread_id, token), (0, 7));
        Ok::<_, &'static str>(())
    })
    .unwrap();
    assert_eq!(inline, 7);

    assert_eq!(
        thread_map(3, 0, |thread_id, _| {
            if thread_id == 1 { Err("worker failed") } else { Ok(()) }
        }),
        Err("worker failed")
    );
}
