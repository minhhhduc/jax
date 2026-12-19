//! End-to-end PJRT CPU gate: Rust -> StableHLO -> native XLA plugin -> host.
//!
//! Requires a real PJRT CPU plugin built from the pinned unchanged native
//! sources. Point `JAXLIB_PJRT_CPU_PLUGIN` at the shared object; the test
//! skips when the variable is unset so ordinary test runs stay portable.

#![cfg(unix)]

use std::ffi::c_void;
use std::ptr;

use jax::_src::core::{
    AbstractValueRef, Atom, CoreIrValue, Jaxpr, JaxprConstructionRuntime, JaxprEqnContext,
    JaxprEqnContextProvider, JaxprParams, ShapedArray, SourceError, Var, new_jaxpr_eqn, primitive,
    primitive_ref,
};
use jax::_src::dtypes::DType;
use jax::_src::effects::Effects;
use jax::_src::interpreters::mlir::lower_jaxpr_to_stablehlo;
use jax::_src::source_info_util::new_source_info;
use jaxlib::pjrt_buffer::{PjrtBufferType, PjrtHostBufferSemantics};
use jaxlib::pjrt_client::create_pjrt_client;
use jaxlib::pjrt_executable::{
    PJRT_EXECUTE_OPTIONS_SIZE, PJRT_ExecuteOptions, PJRT_PROGRAM_STRUCT_SIZE, PJRT_Program,
};
use jaxlib::pjrt_loader::PjrtApiLoader;
use jaxlib::pjrt_plugin::initialize_pjrt_plugin;
use num_bigint::BigInt;

struct Ctx;
impl JaxprEqnContextProvider for Ctx {
    fn current_xla_metadata(&self) -> Result<Option<Vec<(String, CoreIrValue)>>, SourceError> {
        Ok(None)
    }
    fn jaxpr_eqn_ctx_values(&self) -> Result<Vec<CoreIrValue>, SourceError> {
        Ok(Vec::new())
    }
}
impl JaxprConstructionRuntime for Ctx {
    fn enable_checks(&self) -> bool {
        false
    }
}

fn add_jaxpr() -> Jaxpr {
    let aval = AbstractValueRef::new(ShapedArray::new(
        vec![BigInt::from(4)],
        DType::Float32,
        false,
    ));
    let x = Var::new(aval.clone());
    let y = Var::new(aval.clone());
    let z = Var::new(aval);
    let eqn = new_jaxpr_eqn(
        vec![Atom::Var(x.clone()), Atom::Var(y.clone())],
        vec![z.clone()],
        primitive_ref(&primitive("add")),
        JaxprParams::default(),
        Effects::new(),
        Some(new_source_info()),
        JaxprEqnContext::new(&Ctx).unwrap(),
    );
    Jaxpr::new_normal(
        &Ctx,
        vec![],
        vec![x, y],
        vec![Atom::Var(z)],
        vec![eqn],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap()
}

fn execute_options() -> PJRT_ExecuteOptions {
    PJRT_ExecuteOptions {
        struct_size: PJRT_EXECUTE_OPTIONS_SIZE,
        extension_start: ptr::null_mut(),
        send_callbacks: ptr::null_mut(),
        recv_callbacks: ptr::null_mut(),
        num_send_ops: 0,
        num_recv_ops: 0,
        launch_id: 0,
        non_donatable_input_indices: ptr::null(),
        num_non_donatable_input_indices: 0,
        context: ptr::null_mut(),
        call_location: ptr::null(),
        num_tasks: 0,
        task_ids: ptr::null_mut(),
        incarnation_ids: ptr::null_mut(),
        multi_slice_config: ptr::null_mut(),
        use_major_to_minor_data_layout_for_callbacks: 0,
        hlo_output_callbacks: ptr::null_mut(),
        num_hlo_output_callbacks: 0,
        custom_options: ptr::null(),
        num_custom_options: 0,
    }
}

#[test]
fn rust_stablehlo_executes_on_real_cpu_plugin() {
    let Ok(plugin_path) = std::env::var("JAXLIB_PJRT_CPU_PLUGIN") else {
        eprintln!("skipping: JAXLIB_PJRT_CPU_PLUGIN is not set");
        return;
    };

    // SAFETY: The caller points at a trusted plugin built from the pinned
    // unchanged XLA sources; the test verifies the full call chain.
    let loader = unsafe { PjrtApiLoader::load(&plugin_path) }.expect("load PJRT CPU plugin");
    loader.pin_for_process();
    let api = loader.api().expect("bind plugin API");

    // SAFETY: Same trusted-plugin contract; the table covers the required
    // initialization, error, client, buffer, and executable slots.
    unsafe { initialize_pjrt_plugin(&api) }.expect("initialize PJRT plugin");

    // SAFETY: Forwarded trusted-table contract.
    let client = unsafe { create_pjrt_client(&api, &[], None) }.expect("create PJRT client");
    assert_eq!(client.platform().unwrap(), "cpu");

    let devices = client.addressable_devices().expect("addressable devices");
    assert!(
        !devices.is_empty(),
        "CPU client exposes no addressable device"
    );
    let device = devices[0].as_ptr();

    let module = lower_jaxpr_to_stablehlo("jit_e2e", &add_jaxpr()).expect("lower add jaxpr");
    assert!(module.contains("stablehlo.add"), "{module}");
    let format = b"mlir";
    let program = PJRT_Program {
        struct_size: PJRT_PROGRAM_STRUCT_SIZE,
        extension_start: ptr::null_mut(),
        code: module.as_ptr() as *mut std::ffi::c_char,
        code_size: module.len(),
        format: format.as_ptr().cast(),
        format_size: format.len(),
    };

    // Serialized `CompileOptionsProto` with
    // `executable_build_options.num_replicas = 1` and `num_partitions = 1`.
    // Without them the native CPU compiler aborts on a zero-replica device
    // assignment.
    const COMPILE_OPTIONS: [u8; 6] = [0x1a, 0x04, 0x20, 0x01, 0x28, 0x01];

    // SAFETY: `program`, its borrowed text, and the compile options remain
    // alive for the call.
    let loaded = unsafe {
        client.compile_raw(
            &program,
            COMPILE_OPTIONS.as_ptr().cast(),
            COMPILE_OPTIONS.len(),
        )
    }
    .expect("compile StableHLO");
    let executable = loaded.get_executable().expect("executable metadata");
    assert_eq!(executable.num_outputs().unwrap(), 1);
    assert_eq!(
        executable.output_element_types().unwrap(),
        vec![PjrtBufferType::F32]
    );

    let dims = [4i64];
    let lhs_host = [1.0f32, 2.0, 3.0, 4.0];
    let rhs_host = [10.0f32, 20.0, 30.0, 40.0];
    // SAFETY: Host arrays are live, correctly aligned, and stay immutable
    // until their transfer-completion events are awaited below.
    let lhs = unsafe {
        client.buffer_from_host_buffer_raw(
            lhs_host.as_ptr().cast(),
            PjrtBufferType::F32,
            dims.as_ptr(),
            dims.len(),
            ptr::null(),
            0,
            PjrtHostBufferSemantics::ImmutableUntilTransferCompletes,
            device,
            ptr::null_mut(),
            ptr::null_mut(),
        )
    }
    .expect("upload lhs");
    lhs.done_with_host_buffer
        .await_ready()
        .expect("await lhs upload");
    // SAFETY: Same contract for the second host array.
    let rhs = unsafe {
        client.buffer_from_host_buffer_raw(
            rhs_host.as_ptr().cast(),
            PjrtBufferType::F32,
            dims.as_ptr(),
            dims.len(),
            ptr::null(),
            0,
            PjrtHostBufferSemantics::ImmutableUntilTransferCompletes,
            device,
            ptr::null_mut(),
            ptr::null_mut(),
        )
    }
    .expect("upload rhs");
    rhs.done_with_host_buffer
        .await_ready()
        .expect("await rhs upload");

    let args = [lhs.buffer.as_ptr(), rhs.buffer.as_ptr()];
    let argument_lists = [args.as_ptr()];
    let mut options = execute_options();
    // SAFETY: Buffer handles, argument matrix, and options stay alive for the
    // call; the device belongs to this client and execution is synchronous
    // because no completion event is requested.
    let result = unsafe {
        loaded.execute_with_outputs_raw(
            &mut options,
            argument_lists.as_ptr(),
            1,
            args.len(),
            false,
            device,
        )
    }
    .expect("execute compiled module");
    assert_eq!(result.outputs.len(), 1);
    assert_eq!(result.outputs[0].len(), 1);

    let mut output = [0f32; 4];
    // SAFETY: Destination storage is writable and large enough for the
    // F32[4] output; the returned event gates the native write.
    let copy = unsafe {
        result.outputs[0][0].to_host_buffer_raw(
            ptr::null_mut(),
            output.as_mut_ptr().cast::<c_void>(),
            std::mem::size_of_val(&output),
        )
    }
    .expect("copy result to host");
    copy.event
        .expect("to-host copy returned no event")
        .await_ready()
        .expect("await to-host copy");
    assert_eq!(output, [11.0f32, 22.0, 33.0, 44.0]);

    // A malformed module must arrive as an owned Rust error produced by the
    // native error transport, not as an abort or a silent success.
    let invalid = "module @invalid { func.func public @main() -> tensor<4xf32> { %0 = stablehlo.not_an_op : tensor<4xf32> return %0 : tensor<4xf32> } }";
    let invalid_program = PJRT_Program {
        struct_size: PJRT_PROGRAM_STRUCT_SIZE,
        extension_start: ptr::null_mut(),
        code: invalid.as_ptr() as *mut std::ffi::c_char,
        code_size: invalid.len(),
        format: format.as_ptr().cast(),
        format_size: format.len(),
    };
    // SAFETY: The invalid program text is still live and correctly sized.
    let error = unsafe {
        client.compile_raw(
            &invalid_program,
            COMPILE_OPTIONS.as_ptr().cast(),
            COMPILE_OPTIONS.len(),
        )
    }
    .expect_err("invalid StableHLO must fail");
    let message = error.to_string();
    assert!(
        message.to_ascii_lowercase().contains("stablehlo")
            || message.to_ascii_lowercase().contains("mlir")
            || message.to_ascii_lowercase().contains("parse"),
        "unexpected native compile error: {message}"
    );
}
