#![cfg(unix)]

use std::mem::{size_of_val, zeroed};
use std::path::PathBuf;
use std::ptr;

use jaxlib::pjrt_buffer::{PjrtBufferType, PjrtHostBufferSemantics};
use jaxlib::pjrt_client::PjrtClient;
use jaxlib::pjrt_executable::{
    PJRT_EXECUTE_OPTIONS_SIZE, PJRT_ExecuteOptions, PJRT_PROGRAM_STRUCT_SIZE, PJRT_Program,
};
use jaxlib::pjrt_loader::PjrtApiLoader;
use jaxlib::pjrt_plugin::initialize_pjrt_plugin;

const DEFAULT_CPU_PLUGIN: &str = "/home/revent/opt/pjrt_c_api_cpu_plugin.so";
const DEFAULT_XLA_FLAGS: &str = "--xla_force_host_platform_device_count=4";

const STABLEHLO_ADD_F32: &str = r#"module @add_f32 {
  func.func public @main(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> {
    %0 = stablehlo.add %arg0, %arg1 : tensor<4xf32>
    return %0 : tensor<4xf32>
  }
}
"#;

fn cpu_plugin_path() -> PathBuf {
    std::env::var_os("PJRT_CPU_PLUGIN_PATH")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(DEFAULT_CPU_PLUGIN))
}

fn ensure_xla_flags() {
    if std::env::var_os("XLA_FLAGS").is_none() {
        // SAFETY: This single-purpose integration binary sets the process
        // configuration before loading PJRT and creates no concurrent threads.
        unsafe { std::env::set_var("XLA_FLAGS", DEFAULT_XLA_FLAGS) };
    }
}

#[test]
fn cpu_pjrt_plugin_loads_and_exposes_addressable_devices() {
    ensure_xla_flags();
    let path = cpu_plugin_path();
    assert!(
        path.is_file(),
        "PJRT CPU plugin not found: {}",
        path.display()
    );

    // SAFETY: The path is an explicitly supplied trusted PJRT C API plugin;
    // the loader validates the table before retaining any callback.
    let loader = unsafe { PjrtApiLoader::load(&path) }.expect("load PJRT CPU plugin");
    loader.pin_for_process();
    assert!(loader.is_pinned());

    let api = loader.api().expect("open PJRT API view");
    // SAFETY: The loader keeps the validated API table and native library live.
    unsafe { initialize_pjrt_plugin(&api) }.expect("initialize PJRT CPU plugin");
    // SAFETY: The client uses the same validated, pinned API view and no
    // provider callbacks are needed for a local CPU client.
    let client = unsafe { PjrtClient::create(&api, &[], None) }.expect("create PJRT CPU client");

    assert_eq!(client.platform().expect("read platform"), "cpu");
    let devices = client
        .addressable_devices()
        .expect("list addressable devices");
    assert!(
        !devices.is_empty(),
        "PJRT CPU plugin returned no addressable devices"
    );
    assert!(
        devices
            .iter()
            .all(|device| device.is_addressable().unwrap_or(false))
    );

    let format = b"mlir";
    let code = STABLEHLO_ADD_F32.as_bytes();
    let program = PJRT_Program {
        struct_size: PJRT_PROGRAM_STRUCT_SIZE,
        extension_start: ptr::null_mut(),
        code: code.as_ptr().cast_mut().cast(),
        code_size: code.len(),
        format: format.as_ptr().cast(),
        format_size: format.len(),
    };
    // CompileOptionsProto { executable_build_options { num_replicas: 1, num_partitions: 1 } }
    const COMPILE_OPTIONS_1X1: [u8; 6] = [0x1A, 0x04, 0x20, 0x01, 0x28, 0x01];
    // SAFETY: `program`, `code`, `format`, and `COMPILE_OPTIONS_1X1` remain live and immutable for the call.
    let executable = unsafe {
        client.compile_raw(
            &program,
            COMPILE_OPTIONS_1X1.as_ptr().cast(),
            COMPILE_OPTIONS_1X1.len(),
        )
    }
    .expect("compile StableHLO add_f32 program");

    let lhs: [f32; 4] = [1.0, 2.0, 3.0, 4.0];
    let rhs: [f32; 4] = [10.0, 20.0, 30.0, 40.0];
    let dims: [i64; 1] = [4];
    let device_ptr = devices[0].as_ptr();

    // SAFETY: Host arrays and `dims` stay live until `done_with_host_buffer` completes.
    let lhs_transfer = unsafe {
        client.buffer_from_host_buffer_raw(
            lhs.as_ptr().cast(),
            PjrtBufferType::F32,
            dims.as_ptr(),
            dims.len(),
            ptr::null(),
            0,
            PjrtHostBufferSemantics::ImmutableOnlyDuringCall,
            device_ptr,
            ptr::null_mut(),
            ptr::null_mut(),
        )
    }
    .expect("transfer lhs host buffer");
    lhs_transfer
        .done_with_host_buffer
        .await_ready()
        .expect("await lhs host transfer");

    // SAFETY: Host arrays and `dims` stay live until `done_with_host_buffer` completes.
    let rhs_transfer = unsafe {
        client.buffer_from_host_buffer_raw(
            rhs.as_ptr().cast(),
            PjrtBufferType::F32,
            dims.as_ptr(),
            dims.len(),
            ptr::null(),
            0,
            PjrtHostBufferSemantics::ImmutableOnlyDuringCall,
            device_ptr,
            ptr::null_mut(),
            ptr::null_mut(),
        )
    }
    .expect("transfer rhs host buffer");
    rhs_transfer
        .done_with_host_buffer
        .await_ready()
        .expect("await rhs host transfer");

    // SAFETY: All pointer fields in `PJRT_ExecuteOptions` are valid as null/zero.
    let mut options: PJRT_ExecuteOptions = unsafe { zeroed() };
    options.struct_size = PJRT_EXECUTE_OPTIONS_SIZE;
    let args = [lhs_transfer.buffer.as_ptr(), rhs_transfer.buffer.as_ptr()];
    let arg_lists = [args.as_ptr()];

    // SAFETY: Input buffers, `args`, `arg_lists`, and `options` remain live through execution.
    let exec_result = unsafe {
        executable.execute_with_outputs_raw(
            &mut options,
            arg_lists.as_ptr(),
            1,
            args.len(),
            true,
            ptr::null_mut(),
        )
    }
    .expect("execute StableHLO add_f32 program");
    if let Some(events) = exec_result.device_complete_events {
        for event in events {
            event.await_ready().expect("await device completion event");
        }
    }
    assert_eq!(exec_result.outputs.len(), 1);
    assert_eq!(exec_result.outputs[0].len(), 1);

    let mut out = [0.0_f32; 4];
    // SAFETY: `out` remains live and writable until the returned event completes.
    let copy_result = unsafe {
        exec_result.outputs[0][0].to_host_buffer_raw(
            ptr::null_mut(),
            out.as_mut_ptr().cast(),
            size_of_val(&out),
        )
    }
    .expect("copy output buffer to host");
    copy_result
        .event
        .expect("copy returned completion event")
        .await_ready()
        .expect("await host copy event");

    assert_eq!(out, [11.0, 22.0, 33.0, 44.0]);

    assert!(
        exec_result.outputs[0][0]
            .has_default_layout()
            .expect("query memory layout")
    );
    let zc_view = exec_result.outputs[0][0]
        .cpu_zero_copy_view()
        .expect("acquire cpu_zero_copy_view")
        .expect("default CPU f32 output buffer should support zero-copy view");
    let zc_values: Vec<f32> = zc_view
        .as_bytes()
        .chunks_exact(4)
        .map(|chunk| f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect();
    assert_eq!(zc_values, [11.0, 22.0, 33.0, 44.0]);
    drop(zc_view);
}
