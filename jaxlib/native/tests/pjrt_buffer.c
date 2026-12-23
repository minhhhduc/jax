// SPDX-License-Identifier: Apache-2.0
// PJRT buffer ownership/metadata fixture; this is not a backend.
#include "../xla/pjrt/c/pjrt_c_api.h"
#include <stdint.h>
#include <string.h>

#if defined(_WIN32)
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

typedef struct FixtureError {
  PJRT_Error base;
  int32_t code;
  const char* message;
  size_t message_size;
} FixtureError;

typedef struct FixtureClient {
  int live;
} FixtureClient;

typedef struct FixtureBuffer {
  PJRT_Buffer_Type type;
  int64_t dims[3];
  size_t num_dims;
  size_t size;
  int deleted;
  uint8_t bytes[96];
} FixtureBuffer;
typedef struct FixtureEvent { int ready; } FixtureEvent;

static FixtureError error_state;
static FixtureClient client_state;
static FixtureBuffer buffer_state = {PJRT_Buffer_Type_F32, {2, 3, 4}, 3, 96, 0};
static FixtureBuffer copied_buffer_state = {PJRT_Buffer_Type_F32, {2, 3, 4}, 3, 96, 0};
static FixtureEvent event_state;
static PJRT_Memory memory = {NULL, 0, 0};
static size_t table_size = PJRT_Api_STRUCT_SIZE;
static int mode;
static int destroy_calls;
static int delete_calls;
static int client_destroy_calls;
static int error_destroy_calls;
static int forbidden_after_delete_calls;
static int ready_event_destroy_calls;
static int ready_event_calls;
static int buffer_from_host_buffer_calls;
static int buffer_to_host_buffer_calls;
static int buffer_copy_to_device_calls;
static int buffer_copy_to_memory_calls;
static int external_ref_count;
static int increase_external_ref_calls;
static int decrease_external_ref_calls;
static int get_memory_layout_calls;
static int opaque_data_ptr_calls;
static int destroy_saw_zero_external_ref;
static int is_on_cpu_value = 1;
static int layout_kind;
static int64_t default_minor_to_major_3[3] = {2, 1, 0};
static int64_t default_minor_to_major_2[2] = {1, 0};
static int64_t default_minor_to_major_1[1] = {0};
static int64_t transposed_minor_to_major_3[3] = {0, 1, 2};
static int64_t tile_dims_arr[2] = {2, 2};
static size_t tile_dim_sizes_arr[1] = {2};
static int64_t default_byte_strides_3[3] = {48, 16, 4};
static int64_t padded_byte_strides_3[3] = {64, 16, 4};
static int64_t transposed_byte_strides_3[3] = {4, 8, 24};
static PJRT_Buffer* last_copy_source;
static PJRT_Device* last_copy_device;
static PJRT_Memory* last_copy_memory;
static const void* last_host_data;
static const int64_t* last_host_dims;
static size_t last_host_num_dims;
static const int64_t* last_host_strides;
static size_t last_host_num_strides;
static PJRT_HostBufferSemantics last_host_semantics;
static PJRT_Device* last_host_device;
static PJRT_Memory* last_host_memory;
static PJRT_Buffer_MemoryLayout* last_host_layout;

static void error_destroy(PJRT_Error* raw) {
  (void)raw;
  ++error_destroy_calls;
}

static void error_message(const PJRT_Error* raw, const char** message,
                          size_t* size) {
  const FixtureError* error = (const FixtureError*)raw;
  *message = error->message;
  *size = error->message_size;
}

static PJRT_Error_Code error_code(const PJRT_Error* raw) {
  const FixtureError* error = (const FixtureError*)raw;
  return (PJRT_Error_Code)error->code;
}

static const PJRT_Error_FunctionTable error_vtable = {
    .struct_size = PJRT_Error_FunctionTable_STRUCT_SIZE,
    .instance_size = sizeof(FixtureError),
    .destroy = error_destroy,
    .message = error_message,
    .get_code = error_code,
};

static PJRT_Error* make_error(const char* message) {
  error_state.base.vtable = &error_vtable;
  error_state.code = PJRT_Error_Code_INTERNAL;
  error_state.message = message;
  error_state.message_size = strlen(message);
  return &error_state.base;
}

static void api_error_destroy(PJRT_Error_Destroy_Args* args) {
  error_destroy(args == NULL ? NULL : args->error);
}
static void api_error_message(PJRT_Error_Message_Args* args) {
  const char* message = NULL;
  size_t size = 0;
  error_message(args->error, &message, &size);
  args->message = message;
  args->message_size = size;
}
static PJRT_Error* api_error_code(PJRT_Error_GetCode_Args* args) {
  args->code = error_code(args->error);
  return NULL;
}

static PJRT_Error* client_create(PJRT_Client_Create_Args* args) {
  if (args == NULL || args->struct_size < PJRT_Client_Create_Args_STRUCT_SIZE)
    return make_error("short client create args");
  client_state.live = 1;
  args->client = (PJRT_Client*)&client_state;
  return NULL;
}

static PJRT_Error* client_destroy(PJRT_Client_Destroy_Args* args) {
  if (args == NULL || args->struct_size < PJRT_Client_Destroy_Args_STRUCT_SIZE)
    return make_error("short client destroy args");
  ++client_destroy_calls;
  client_state.live = 0;
  return NULL;
}

static PJRT_Error* client_platform_name(PJRT_Client_PlatformName_Args* args) {
  if (args == NULL || args->struct_size < PJRT_Client_PlatformName_Args_STRUCT_SIZE)
    return make_error("short platform args");
  args->platform_name = "fixture";
  args->platform_name_size = 7;
  return NULL;
}

static PJRT_Error* client_process_index(PJRT_Client_ProcessIndex_Args* args) {
  if (args == NULL || args->struct_size < PJRT_Client_ProcessIndex_Args_STRUCT_SIZE)
    return make_error("short process args");
  args->process_index = 0;
  return NULL;
}

static PJRT_Error* client_platform_version(PJRT_Client_PlatformVersion_Args* args) {
  if (args == NULL || args->struct_size < PJRT_Client_PlatformVersion_Args_STRUCT_SIZE)
    return make_error("short version args");
  args->platform_version = "fixture-buffer";
  args->platform_version_size = 14;
  return NULL;
}

static PJRT_Error* client_devices(PJRT_Client_Devices_Args* args) {
  if (args == NULL || args->struct_size < PJRT_Client_Devices_Args_STRUCT_SIZE)
    return make_error("short devices args");
  args->devices = NULL;
  args->num_devices = 0;
  return NULL;
}

static PJRT_Error* client_addressable_devices(PJRT_Client_AddressableDevices_Args* args) {
  if (args == NULL || args->struct_size < PJRT_Client_AddressableDevices_Args_STRUCT_SIZE)
    return make_error("short addressable devices args");
  args->addressable_devices = NULL;
  args->num_addressable_devices = 0;
  return NULL;
}

static PJRT_Error* client_lookup_device(PJRT_Client_LookupDevice_Args* args) {
  if (args == NULL || args->struct_size < PJRT_Client_LookupDevice_Args_STRUCT_SIZE)
    return make_error("short lookup args");
  args->device = NULL;
  return make_error("device lookup unsupported in buffer fixture");
}

static PJRT_Error* client_lookup_addressable_device(
    PJRT_Client_LookupAddressableDevice_Args* args) {
  if (args == NULL || args->struct_size < PJRT_Client_LookupAddressableDevice_Args_STRUCT_SIZE)
    return make_error("short addressable lookup args");
  args->addressable_device = NULL;
  return make_error("addressable lookup unsupported in buffer fixture");
}

typedef struct FixtureDescription {
  int id;
} FixtureDescription;
typedef struct FixtureDevice {
  FixtureDescription* description;
} FixtureDevice;
static FixtureDescription description = {0};
static FixtureDevice device = {&description};

static PJRT_Error* device_description(PJRT_Device_GetDescription_Args* args) {
  if (args == NULL || args->struct_size < PJRT_Device_GetDescription_Args_STRUCT_SIZE)
    return make_error("short description args");
  args->device_description = (PJRT_DeviceDescription*)&description;
  return NULL;
}
static PJRT_Error* description_id(PJRT_DeviceDescription_Id_Args* args) {
  if (args == NULL || args->struct_size < PJRT_DeviceDescription_Id_Args_STRUCT_SIZE)
    return make_error("short description id args");
  args->id = 0;
  return NULL;
}
static PJRT_Error* description_process_index(PJRT_DeviceDescription_ProcessIndex_Args* args) {
  if (args == NULL || args->struct_size < PJRT_DeviceDescription_ProcessIndex_Args_STRUCT_SIZE)
    return make_error("short description process args");
  args->process_index = 0;
  return NULL;
}
static PJRT_Error* description_kind(PJRT_DeviceDescription_Kind_Args* args) {
  if (args == NULL || args->struct_size < PJRT_DeviceDescription_Kind_Args_STRUCT_SIZE)
    return make_error("short description kind args");
  args->device_kind = "fixture";
  args->device_kind_size = 7;
  return NULL;
}
static PJRT_Error* description_debug(PJRT_DeviceDescription_DebugString_Args* args) {
  if (args == NULL || args->struct_size < PJRT_DeviceDescription_DebugString_Args_STRUCT_SIZE)
    return make_error("short description debug args");
  args->debug_string = "fixture";
  args->debug_string_size = 7;
  return NULL;
}
static PJRT_Error* description_to_string(PJRT_DeviceDescription_ToString_Args* args) {
  if (args == NULL || args->struct_size < PJRT_DeviceDescription_ToString_Args_STRUCT_SIZE)
    return make_error("short description string args");
  args->to_string = "fixture";
  args->to_string_size = 7;
  return NULL;
}
static PJRT_Error* device_is_addressable(PJRT_Device_IsAddressable_Args* args) {
  if (args == NULL || args->struct_size < PJRT_Device_IsAddressable_Args_STRUCT_SIZE)
    return make_error("short addressable args");
  args->is_addressable = true;
  return NULL;
}
static PJRT_Error* device_local_hardware_id(PJRT_Device_LocalHardwareId_Args* args) {
  if (args == NULL || args->struct_size < PJRT_Device_LocalHardwareId_Args_STRUCT_SIZE)
    return make_error("short local id args");
  args->local_hardware_id = 0;
  return NULL;
}

static PJRT_Error* buffer_destroy(PJRT_Buffer_Destroy_Args* args) {
  if (args == NULL || args->struct_size < PJRT_Buffer_Destroy_Args_STRUCT_SIZE)
    return make_error("short buffer destroy args");
  ++destroy_calls;
  destroy_saw_zero_external_ref = (external_ref_count == 0) ? 1 : 0;
  return mode == 10 ? make_error("buffer destroy failed") : NULL;
}
static PJRT_Error* buffer_element_type(PJRT_Buffer_ElementType_Args* args) {
  if (args == NULL || args->struct_size < PJRT_Buffer_ElementType_Args_STRUCT_SIZE)
    return make_error("short element type args");
  if (mode == 1) return make_error("element type failed");
  if (buffer_state.deleted) {
    ++forbidden_after_delete_calls;
    return make_error("element type after delete");
  }
  args->type = mode == 2 ? (PJRT_Buffer_Type)999 : buffer_state.type;
  return NULL;
}
static PJRT_Error* buffer_dimensions(PJRT_Buffer_Dimensions_Args* args) {
  if (args == NULL || args->struct_size < PJRT_Buffer_Dimensions_Args_STRUCT_SIZE)
    return make_error("short dimensions args");
  if (mode == 3) {
    args->dims = NULL;
    args->num_dims = 2;
  } else {
    if (buffer_state.deleted) {
      ++forbidden_after_delete_calls;
      return make_error("dimensions after delete");
    }
    args->dims = buffer_state.dims;
    args->num_dims = buffer_state.num_dims;
  }
  return NULL;
}
static PJRT_Error* buffer_size(PJRT_Buffer_OnDeviceSizeInBytes_Args* args) {
  if (args == NULL || args->struct_size < PJRT_Buffer_OnDeviceSizeInBytes_Args_STRUCT_SIZE)
    return make_error("short buffer size args");
  if (mode == 4) return make_error("buffer size failed");
  if (buffer_state.deleted) {
    ++forbidden_after_delete_calls;
    return make_error("buffer size after delete");
  }
  args->on_device_size_in_bytes = buffer_state.size;
  return NULL;
}
static PJRT_Error* buffer_is_on_cpu(PJRT_Buffer_IsOnCpu_Args* args) {
  if (args == NULL || args->struct_size < PJRT_Buffer_IsOnCpu_Args_STRUCT_SIZE)
    return make_error("short is-on-cpu args");
  if (buffer_state.deleted) {
    ++forbidden_after_delete_calls;
    return make_error("is-on-cpu after delete");
  }
  if (mode == 7) return make_error("is-on-cpu failed");
  args->is_on_cpu = (bool)is_on_cpu_value;
  if (mode == 8) *((unsigned char*)&args->is_on_cpu) = 2;
  return NULL;
}
static PJRT_Error* buffer_device(PJRT_Buffer_Device_Args* args) {
  if (args == NULL || args->struct_size < PJRT_Buffer_Device_Args_STRUCT_SIZE)
    return make_error("short buffer device args");
  if (buffer_state.deleted) {
    ++forbidden_after_delete_calls;
    return make_error("device after delete");
  }
  if (mode == 11) return make_error("buffer device failed");
  args->device = mode == 9 ? NULL : (PJRT_Device*)&device;
  return NULL;
}
static PJRT_Error* buffer_delete(PJRT_Buffer_Delete_Args* args) {
  if (args == NULL || args->struct_size < PJRT_Buffer_Delete_Args_STRUCT_SIZE)
    return make_error("short buffer delete args");
  ++delete_calls;
  if (mode == 5) return make_error("buffer delete failed");
  if (buffer_state.deleted) {
    ++forbidden_after_delete_calls;
    return make_error("delete after delete");
  }
  buffer_state.deleted = 1;
  return NULL;
}
static PJRT_Error* buffer_is_deleted(PJRT_Buffer_IsDeleted_Args* args) {
  if (args == NULL || args->struct_size < PJRT_Buffer_IsDeleted_Args_STRUCT_SIZE)
    return make_error("short buffer deleted args");
  args->is_deleted = (bool)buffer_state.deleted;
  if (mode == 6) *((unsigned char*)&args->is_deleted) = 2;
  return NULL;
}

static PJRT_Error* event_destroy(PJRT_Event_Destroy_Args* args) {
  if (args == NULL || args->struct_size < PJRT_Event_Destroy_Args_STRUCT_SIZE)
    return make_error("short ready event destroy args");
  ++ready_event_destroy_calls;
  return NULL;
}
static PJRT_Error* event_is_ready(PJRT_Event_IsReady_Args* args) {
  if (args == NULL || args->struct_size < PJRT_Event_IsReady_Args_STRUCT_SIZE)
    return make_error("short ready event status args");
  args->is_ready = (bool)event_state.ready;
  return NULL;
}
static PJRT_Error* event_error(PJRT_Event_Error_Args* args) {
  if (args == NULL || args->struct_size < PJRT_Event_Error_Args_STRUCT_SIZE)
    return make_error("short ready event error args");
  return NULL;
}
static PJRT_Error* event_await(PJRT_Event_Await_Args* args) {
  if (args == NULL || args->struct_size < PJRT_Event_Await_Args_STRUCT_SIZE)
    return make_error("short ready event await args");
  event_state.ready = 1;
  return NULL;
}
static PJRT_Error* buffer_ready_event(PJRT_Buffer_ReadyEvent_Args* args) {
  if (args == NULL || args->struct_size < PJRT_Buffer_ReadyEvent_Args_STRUCT_SIZE)
    return make_error("short buffer ready event args");
  ++ready_event_calls;
  args->event = (PJRT_Event*)&event_state;
  return NULL;
}

static PJRT_Error* client_buffer_from_host_buffer(
    PJRT_Client_BufferFromHostBuffer_Args* args) {
  if (args == NULL ||
      args->struct_size < PJRT_Client_BufferFromHostBuffer_Args_STRUCT_SIZE)
    return make_error("short buffer from host args");
  ++buffer_from_host_buffer_calls;
  last_host_data = args->data;
  last_host_dims = args->dims;
  last_host_num_dims = args->num_dims;
  last_host_strides = args->byte_strides;
  last_host_num_strides = args->num_byte_strides;
  last_host_semantics = args->host_buffer_semantics;
  last_host_device = args->device;
  last_host_memory = args->memory;
  last_host_layout = args->device_layout;
  if (mode == 0 && args->data != NULL) {
    memcpy(buffer_state.bytes, args->data, sizeof(buffer_state.bytes));
  }
  if (mode == 12) {
    // Failed PJRT calls do not transfer ownership of partial output fields.
    // These sentinels prove the Rust wrapper never attempts to destroy them.
    args->buffer = (PJRT_Buffer*)(uintptr_t)1;
    args->done_with_host_buffer = (PJRT_Event*)(uintptr_t)2;
    return make_error("buffer from host failed");
  }
  args->buffer = mode == 13 ? NULL : (PJRT_Buffer*)&buffer_state;
  args->done_with_host_buffer = mode == 14 ? NULL : (PJRT_Event*)&event_state;
  return NULL;
}

static PJRT_Error* buffer_to_host_buffer(PJRT_Buffer_ToHostBuffer_Args* args) {
  if (args == NULL || args->struct_size < PJRT_Buffer_ToHostBuffer_Args_STRUCT_SIZE)
    return make_error("short buffer to host args");
  ++buffer_to_host_buffer_calls;
  if (mode == 15) {
    args->event = (PJRT_Event*)(uintptr_t)3;
    return make_error("buffer to host failed");
  }
  if (args->dst == NULL) {
    args->dst_size = sizeof(buffer_state.bytes);
    args->event = NULL;
    return NULL;
  }
  if (args->dst_size < sizeof(buffer_state.bytes))
    return make_error("destination too small");
  memcpy(args->dst, buffer_state.bytes, sizeof(buffer_state.bytes));
  event_state.ready = 0;
  args->event = mode == 16 ? NULL : (PJRT_Event*)&event_state;
  return NULL;
}

static PJRT_Error* buffer_copy_to_device(PJRT_Buffer_CopyToDevice_Args* args) {
  if (args == NULL || args->struct_size < PJRT_Buffer_CopyToDevice_Args_STRUCT_SIZE)
    return make_error("short buffer copy-to-device args");
  ++buffer_copy_to_device_calls;
  last_copy_source = args->buffer;
  last_copy_device = args->dst_device;
  if (mode == 17) {
    args->dst_buffer = (PJRT_Buffer*)(uintptr_t)1;
    return make_error("buffer copy-to-device failed");
  }
  copied_buffer_state = buffer_state;
  copied_buffer_state.deleted = 0;
  copied_buffer_state.bytes[0] = 0x5a;
  args->dst_buffer = mode == 18 ? NULL : (PJRT_Buffer*)&copied_buffer_state;
  return NULL;
}

static PJRT_Error* buffer_copy_to_memory(PJRT_Buffer_CopyToMemory_Args* args) {
  if (args == NULL || args->struct_size < PJRT_Buffer_CopyToMemory_Args_STRUCT_SIZE)
    return make_error("short buffer copy-to-memory args");
  ++buffer_copy_to_memory_calls;
  last_copy_source = args->buffer;
  last_copy_memory = args->dst_memory;
  if (mode == 19) {
    args->dst_buffer = (PJRT_Buffer*)(uintptr_t)1;
    return make_error("buffer copy-to-memory failed");
  }
  copied_buffer_state = buffer_state;
  copied_buffer_state.deleted = 0;
  copied_buffer_state.bytes[0] = 0x6b;
  args->dst_buffer = mode == 20 ? NULL : (PJRT_Buffer*)&copied_buffer_state;
  return NULL;
}

static PJRT_Error* buffer_get_memory_layout(
    PJRT_Buffer_GetMemoryLayout_Args* args) {
  if (args == NULL ||
      args->struct_size < PJRT_Buffer_GetMemoryLayout_Args_STRUCT_SIZE)
    return make_error("short buffer get-memory-layout args");
  if (buffer_state.deleted) {
    ++forbidden_after_delete_calls;
    return make_error("get-memory-layout after delete");
  }
  ++get_memory_layout_calls;
  if (mode == 21) return make_error("get-memory-layout failed");

  memset(&args->layout, 0, sizeof(args->layout));
  args->layout.struct_size = PJRT_Buffer_MemoryLayout_STRUCT_SIZE;
  args->layout.extension_start = NULL;

  switch (layout_kind) {
    case 0:
      args->layout.type = PJRT_Buffer_MemoryLayout_Type_Tiled;
      args->layout.tiled.struct_size =
          PJRT_Buffer_MemoryLayout_Tiled_STRUCT_SIZE;
      if (buffer_state.num_dims == 0) {
        args->layout.tiled.minor_to_major = NULL;
        args->layout.tiled.minor_to_major_size = 0;
      } else if (buffer_state.num_dims == 1) {
        args->layout.tiled.minor_to_major = default_minor_to_major_1;
        args->layout.tiled.minor_to_major_size = 1;
      } else if (buffer_state.num_dims == 2) {
        args->layout.tiled.minor_to_major = default_minor_to_major_2;
        args->layout.tiled.minor_to_major_size = 2;
      } else {
        args->layout.tiled.minor_to_major = default_minor_to_major_3;
        args->layout.tiled.minor_to_major_size = 3;
      }
      args->layout.tiled.num_tiles = 0;
      break;
    case 1:
      args->layout.type = PJRT_Buffer_MemoryLayout_Type_Tiled;
      args->layout.tiled.struct_size =
          PJRT_Buffer_MemoryLayout_Tiled_STRUCT_SIZE;
      args->layout.tiled.minor_to_major = default_minor_to_major_3;
      args->layout.tiled.minor_to_major_size = 3;
      args->layout.tiled.tile_dims = tile_dims_arr;
      args->layout.tiled.tile_dim_sizes = tile_dim_sizes_arr;
      args->layout.tiled.num_tiles = 1;
      break;
    case 2:
      args->layout.type = PJRT_Buffer_MemoryLayout_Type_Tiled;
      args->layout.tiled.struct_size =
          PJRT_Buffer_MemoryLayout_Tiled_STRUCT_SIZE;
      args->layout.tiled.minor_to_major = transposed_minor_to_major_3;
      args->layout.tiled.minor_to_major_size = 3;
      args->layout.tiled.num_tiles = 0;
      break;
    case 3:
      args->layout.type = PJRT_Buffer_MemoryLayout_Type_Strides;
      args->layout.strides.struct_size =
          PJRT_Buffer_MemoryLayout_Strides_STRUCT_SIZE;
      args->layout.strides.byte_strides = default_byte_strides_3;
      args->layout.strides.num_byte_strides = 3;
      break;
    case 4:
      args->layout.type = PJRT_Buffer_MemoryLayout_Type_Strides;
      args->layout.strides.struct_size =
          PJRT_Buffer_MemoryLayout_Strides_STRUCT_SIZE;
      args->layout.strides.byte_strides = padded_byte_strides_3;
      args->layout.strides.num_byte_strides = 3;
      break;
    case 5:
      args->layout.type = PJRT_Buffer_MemoryLayout_Type_Strides;
      args->layout.strides.struct_size =
          PJRT_Buffer_MemoryLayout_Strides_STRUCT_SIZE;
      args->layout.strides.byte_strides = transposed_byte_strides_3;
      args->layout.strides.num_byte_strides = 3;
      break;
    case 6:
      args->layout.type = (PJRT_Buffer_MemoryLayout_Type)99;
      break;
    case 10:
      args->layout.type = PJRT_Buffer_MemoryLayout_Type_Tiled;
      args->layout.tiled.struct_size =
          PJRT_Buffer_MemoryLayout_Tiled_STRUCT_SIZE;
      args->layout.tiled.minor_to_major = NULL;
      args->layout.tiled.minor_to_major_size = 3;
      args->layout.tiled.num_tiles = 0;
      break;
    case 11:
      args->layout.type = PJRT_Buffer_MemoryLayout_Type_Tiled;
      args->layout.tiled.struct_size =
          PJRT_Buffer_MemoryLayout_Tiled_STRUCT_SIZE;
      args->layout.tiled.minor_to_major = default_minor_to_major_2;
      args->layout.tiled.minor_to_major_size = 2;
      args->layout.tiled.num_tiles = 0;
      break;
    case 12:
      args->layout.struct_size = 0;
      args->layout.type = PJRT_Buffer_MemoryLayout_Type_Tiled;
      args->layout.tiled.struct_size = 1;
      args->layout.tiled.minor_to_major = default_minor_to_major_3;
      args->layout.tiled.minor_to_major_size = 3;
      args->layout.tiled.num_tiles = 0;
      break;
    case 13:
      args->layout.struct_size = 0;
      args->layout.type = PJRT_Buffer_MemoryLayout_Type_Strides;
      args->layout.strides.struct_size = 1;
      args->layout.strides.byte_strides = default_byte_strides_3;
      args->layout.strides.num_byte_strides = 3;
      break;
    default:
      return make_error("unknown fixture layout kind");
  }
  return NULL;
}

static PJRT_Error* buffer_increase_external_reference_count(
    PJRT_Buffer_IncreaseExternalReferenceCount_Args* args) {
  if (args == NULL ||
      args->struct_size <
          PJRT_Buffer_IncreaseExternalReferenceCount_Args_STRUCT_SIZE)
    return make_error("short buffer increase external ref args");
  if (buffer_state.deleted) {
    ++forbidden_after_delete_calls;
    return make_error("increase external ref after delete");
  }
  ++increase_external_ref_calls;
  if (mode == 22) return make_error("increase external ref failed");
  ++external_ref_count;
  return NULL;
}

static PJRT_Error* buffer_decrease_external_reference_count(
    PJRT_Buffer_DecreaseExternalReferenceCount_Args* args) {
  if (args == NULL ||
      args->struct_size <
          PJRT_Buffer_DecreaseExternalReferenceCount_Args_STRUCT_SIZE)
    return make_error("short buffer decrease external ref args");
  ++decrease_external_ref_calls;
  if (mode == 23) return make_error("decrease external ref failed");
  if (external_ref_count <= 0)
    return make_error("decrease external ref underflow");
  --external_ref_count;
  return NULL;
}

static PJRT_Error* buffer_opaque_device_memory_data_pointer(
    PJRT_Buffer_OpaqueDeviceMemoryDataPointer_Args* args) {
  if (args == NULL ||
      args->struct_size <
          PJRT_Buffer_OpaqueDeviceMemoryDataPointer_Args_STRUCT_SIZE)
    return make_error("short buffer opaque data pointer args");
  ++opaque_data_ptr_calls;
  if (external_ref_count <= 0)
    return make_error("opaque data pointer requires external ref");
  if (mode == 24) return make_error("opaque data pointer failed");
  args->device_memory_ptr = mode == 25 ? NULL : (void*)buffer_state.bytes;
  return NULL;
}

static PJRT_Api api = {
    .struct_size = PJRT_Api_STRUCT_SIZE,
    .pjrt_api_version = {
        .struct_size = PJRT_Api_Version_STRUCT_SIZE,
        .major_version = PJRT_API_MAJOR,
        .minor_version = PJRT_API_MINOR,
    },
    .PJRT_Error_Destroy = api_error_destroy,
    .PJRT_Error_Message = api_error_message,
    .PJRT_Error_GetCode = api_error_code,
    .PJRT_Event_Destroy = event_destroy,
    .PJRT_Event_IsReady = event_is_ready,
    .PJRT_Event_Error = event_error,
    .PJRT_Event_Await = event_await,
    .PJRT_Client_Create = client_create,
    .PJRT_Client_Destroy = client_destroy,
    .PJRT_Client_PlatformName = client_platform_name,
    .PJRT_Client_ProcessIndex = client_process_index,
    .PJRT_Client_PlatformVersion = client_platform_version,
    .PJRT_Client_Devices = client_devices,
    .PJRT_Client_AddressableDevices = client_addressable_devices,
    .PJRT_Client_LookupDevice = client_lookup_device,
    .PJRT_Client_LookupAddressableDevice = client_lookup_addressable_device,
    .PJRT_Client_BufferFromHostBuffer = client_buffer_from_host_buffer,
    .PJRT_DeviceDescription_Id = description_id,
    .PJRT_DeviceDescription_ProcessIndex = description_process_index,
    .PJRT_DeviceDescription_Kind = description_kind,
    .PJRT_DeviceDescription_DebugString = description_debug,
    .PJRT_DeviceDescription_ToString = description_to_string,
    .PJRT_Device_GetDescription = device_description,
    .PJRT_Device_IsAddressable = device_is_addressable,
    .PJRT_Device_LocalHardwareId = device_local_hardware_id,
    .PJRT_Buffer_Destroy = buffer_destroy,
    .PJRT_Buffer_ElementType = buffer_element_type,
    .PJRT_Buffer_Dimensions = buffer_dimensions,
    .PJRT_Buffer_GetMemoryLayout = buffer_get_memory_layout,
    .PJRT_Buffer_OnDeviceSizeInBytes = buffer_size,
    .PJRT_Buffer_IsOnCpu = buffer_is_on_cpu,
    .PJRT_Buffer_Device = buffer_device,
    .PJRT_Buffer_Delete = buffer_delete,
    .PJRT_Buffer_IsDeleted = buffer_is_deleted,
    .PJRT_Buffer_CopyToDevice = buffer_copy_to_device,
    .PJRT_Buffer_CopyToMemory = buffer_copy_to_memory,
    .PJRT_Buffer_ReadyEvent = buffer_ready_event,
    .PJRT_Buffer_ToHostBuffer = buffer_to_host_buffer,
    .PJRT_Buffer_IncreaseExternalReferenceCount =
        buffer_increase_external_reference_count,
    .PJRT_Buffer_DecreaseExternalReferenceCount =
        buffer_decrease_external_reference_count,
    .PJRT_Buffer_OpaqueDeviceMemoryDataPointer =
        buffer_opaque_device_memory_data_pointer,
};

EXPORT const PJRT_Api* GetPjrtApi(void) {
  api.struct_size = table_size;
  return &api;
}
EXPORT void pjrt_buffer_fixture_reset(void) {
  mode = 0;
  destroy_calls = 0;
  delete_calls = 0;
  client_destroy_calls = 0;
  error_destroy_calls = 0;
  forbidden_after_delete_calls = 0;
  ready_event_destroy_calls = 0;
  ready_event_calls = 0;
  buffer_from_host_buffer_calls = 0;
  buffer_to_host_buffer_calls = 0;
  buffer_copy_to_device_calls = 0;
  buffer_copy_to_memory_calls = 0;
  external_ref_count = 0;
  increase_external_ref_calls = 0;
  decrease_external_ref_calls = 0;
  get_memory_layout_calls = 0;
  opaque_data_ptr_calls = 0;
  destroy_saw_zero_external_ref = 0;
  is_on_cpu_value = 1;
  layout_kind = 0;
  api.PJRT_Buffer_GetMemoryLayout = buffer_get_memory_layout;
  api.PJRT_Buffer_IncreaseExternalReferenceCount =
      buffer_increase_external_reference_count;
  api.PJRT_Buffer_DecreaseExternalReferenceCount =
      buffer_decrease_external_reference_count;
  api.PJRT_Buffer_OpaqueDeviceMemoryDataPointer =
      buffer_opaque_device_memory_data_pointer;
  last_copy_source = NULL;
  last_copy_device = NULL;
  last_copy_memory = NULL;
  last_host_data = NULL;
  last_host_dims = NULL;
  last_host_num_dims = 0;
  last_host_strides = NULL;
  last_host_num_strides = 0;
  last_host_semantics = PJRT_HostBufferSemantics_kImmutableOnlyDuringCall;
  last_host_device = NULL;
  last_host_memory = NULL;
  last_host_layout = NULL;
  event_state.ready = 0;
  buffer_state.type = PJRT_Buffer_Type_F32;
  buffer_state.dims[0] = 2;
  buffer_state.dims[1] = 3;
  buffer_state.dims[2] = 4;
  buffer_state.num_dims = 3;
  buffer_state.size = 96;
  buffer_state.deleted = 0;
  copied_buffer_state = buffer_state;
  memset(buffer_state.bytes, 0, sizeof(buffer_state.bytes));
  table_size = PJRT_Api_STRUCT_SIZE;
}
EXPORT void pjrt_buffer_fixture_set_mode(int value) { mode = value; }
EXPORT void pjrt_buffer_fixture_set_table_size(size_t value) { table_size = value; }
EXPORT void pjrt_buffer_fixture_set_null_destroy(int enabled) {
  api.PJRT_Buffer_Destroy = enabled ? NULL : buffer_destroy;
}
EXPORT void pjrt_buffer_fixture_set_null_buffer_from_host(int enabled) {
  api.PJRT_Client_BufferFromHostBuffer =
      enabled ? NULL : client_buffer_from_host_buffer;
}
EXPORT void pjrt_buffer_fixture_set_null_copy_to_device(int enabled) {
  api.PJRT_Buffer_CopyToDevice = enabled ? NULL : buffer_copy_to_device;
}
EXPORT void pjrt_buffer_fixture_set_null_event_slots(int mask) {
  api.PJRT_Event_Destroy = (mask & 1) ? NULL : event_destroy;
  api.PJRT_Event_IsReady = (mask & 2) ? NULL : event_is_ready;
  api.PJRT_Event_Error = (mask & 4) ? NULL : event_error;
  api.PJRT_Event_Await = (mask & 8) ? NULL : event_await;
  api.PJRT_Buffer_IsOnCpu = (mask & 16) ? NULL : buffer_is_on_cpu;
  api.PJRT_Buffer_Device = (mask & 32) ? NULL : buffer_device;
  api.PJRT_Buffer_ToHostBuffer = (mask & 64) ? NULL : buffer_to_host_buffer;
}
EXPORT PJRT_Buffer* pjrt_buffer_fixture_buffer(void) {
  return (PJRT_Buffer*)&buffer_state;
}
EXPORT PJRT_Device* pjrt_buffer_fixture_device(void) {
  return (PJRT_Device*)&device;
}
EXPORT int pjrt_buffer_fixture_destroy_calls(void) { return destroy_calls; }
EXPORT int pjrt_buffer_fixture_delete_calls(void) { return delete_calls; }
EXPORT int pjrt_buffer_fixture_client_destroy_calls(void) { return client_destroy_calls; }
EXPORT int pjrt_buffer_fixture_error_destroy_calls(void) { return error_destroy_calls; }
EXPORT int pjrt_buffer_fixture_forbidden_after_delete_calls(void) {
  return forbidden_after_delete_calls;
}
EXPORT int pjrt_buffer_fixture_ready_event_destroy_calls(void) {
  return ready_event_destroy_calls;
}
EXPORT int pjrt_buffer_fixture_ready_event_calls(void) { return ready_event_calls; }
EXPORT int pjrt_buffer_fixture_buffer_from_host_buffer_calls(void) {
  return buffer_from_host_buffer_calls;
}
EXPORT int pjrt_buffer_fixture_buffer_to_host_buffer_calls(void) {
  return buffer_to_host_buffer_calls;
}
EXPORT int pjrt_buffer_fixture_buffer_copy_to_device_calls(void) {
  return buffer_copy_to_device_calls;
}
EXPORT int pjrt_buffer_fixture_buffer_copy_to_memory_calls(void) {
  return buffer_copy_to_memory_calls;
}
EXPORT PJRT_Buffer* pjrt_buffer_fixture_last_copy_source(void) {
  return last_copy_source;
}
EXPORT PJRT_Device* pjrt_buffer_fixture_last_copy_device(void) {
  return last_copy_device;
}
EXPORT PJRT_Memory* pjrt_buffer_fixture_last_copy_memory(void) {
  return last_copy_memory;
}
EXPORT const void* pjrt_buffer_fixture_last_host_data(void) {
  return last_host_data;
}
EXPORT const int64_t* pjrt_buffer_fixture_last_host_dims(void) {
  return last_host_dims;
}
EXPORT size_t pjrt_buffer_fixture_last_host_num_dims(void) {
  return last_host_num_dims;
}
EXPORT const int64_t* pjrt_buffer_fixture_last_host_strides(void) {
  return last_host_strides;
}
EXPORT size_t pjrt_buffer_fixture_last_host_num_strides(void) {
  return last_host_num_strides;
}
EXPORT int pjrt_buffer_fixture_last_host_semantics(void) {
  return (int)last_host_semantics;
}
EXPORT PJRT_Device* pjrt_buffer_fixture_last_host_device(void) {
  return last_host_device;
}
EXPORT PJRT_Memory* pjrt_buffer_fixture_last_host_memory(void) {
  return last_host_memory;
}
EXPORT PJRT_Buffer_MemoryLayout* pjrt_buffer_fixture_last_host_layout(void) {
  return last_host_layout;
}
EXPORT size_t pjrt_buffer_fixture_buffer_from_host_buffer_slot_offset(void) {
  return offsetof(PJRT_Api, PJRT_Client_BufferFromHostBuffer);
}
EXPORT size_t pjrt_buffer_fixture_buffer_from_host_buffer_args_size(void) {
  return PJRT_Client_BufferFromHostBuffer_Args_STRUCT_SIZE;
}
EXPORT size_t pjrt_buffer_fixture_buffer_to_host_buffer_slot_offset(void) {
  return offsetof(PJRT_Api, PJRT_Buffer_ToHostBuffer);
}
EXPORT size_t pjrt_buffer_fixture_buffer_to_host_buffer_args_size(void) {
  return PJRT_Buffer_ToHostBuffer_Args_STRUCT_SIZE;
}
EXPORT size_t pjrt_buffer_fixture_buffer_copy_to_device_slot_offset(void) {
  return offsetof(PJRT_Api, PJRT_Buffer_CopyToDevice);
}
EXPORT size_t pjrt_buffer_fixture_buffer_copy_to_device_args_size(void) {
  return PJRT_Buffer_CopyToDevice_Args_STRUCT_SIZE;
}
EXPORT size_t pjrt_buffer_fixture_buffer_copy_to_memory_slot_offset(void) {
  return offsetof(PJRT_Api, PJRT_Buffer_CopyToMemory);
}
EXPORT size_t pjrt_buffer_fixture_buffer_copy_to_memory_args_size(void) {
  return PJRT_Buffer_CopyToMemory_Args_STRUCT_SIZE;
}
EXPORT PJRT_Memory* pjrt_buffer_fixture_memory(void) { return &memory; }
EXPORT size_t pjrt_buffer_fixture_api_sizeof(void) { return sizeof(PJRT_Api); }
EXPORT size_t pjrt_buffer_fixture_buffer_destroy_slot_offset(void) {
  return offsetof(PJRT_Api, PJRT_Buffer_Destroy);
}
EXPORT size_t pjrt_buffer_fixture_buffer_element_type_slot_offset(void) {
  return offsetof(PJRT_Api, PJRT_Buffer_ElementType);
}
EXPORT size_t pjrt_buffer_fixture_buffer_dimensions_slot_offset(void) {
  return offsetof(PJRT_Api, PJRT_Buffer_Dimensions);
}
EXPORT size_t pjrt_buffer_fixture_buffer_size_slot_offset(void) {
  return offsetof(PJRT_Api, PJRT_Buffer_OnDeviceSizeInBytes);
}
EXPORT size_t pjrt_buffer_fixture_buffer_delete_slot_offset(void) {
  return offsetof(PJRT_Api, PJRT_Buffer_Delete);
}
EXPORT size_t pjrt_buffer_fixture_buffer_is_deleted_slot_offset(void) {
  return offsetof(PJRT_Api, PJRT_Buffer_IsDeleted);
}
EXPORT size_t pjrt_buffer_fixture_buffer_ready_event_slot_offset(void) {
  return offsetof(PJRT_Api, PJRT_Buffer_ReadyEvent);
}
EXPORT size_t pjrt_buffer_fixture_buffer_is_on_cpu_slot_offset(void) {
  return offsetof(PJRT_Api, PJRT_Buffer_IsOnCpu);
}
EXPORT size_t pjrt_buffer_fixture_buffer_device_slot_offset(void) {
  return offsetof(PJRT_Api, PJRT_Buffer_Device);
}
EXPORT size_t pjrt_buffer_fixture_destroy_args_size(void) {
  return PJRT_Buffer_Destroy_Args_STRUCT_SIZE;
}
EXPORT size_t pjrt_buffer_fixture_element_type_args_size(void) {
  return PJRT_Buffer_ElementType_Args_STRUCT_SIZE;
}
EXPORT size_t pjrt_buffer_fixture_dimensions_args_size(void) {
  return PJRT_Buffer_Dimensions_Args_STRUCT_SIZE;
}
EXPORT size_t pjrt_buffer_fixture_size_args_size(void) {
  return PJRT_Buffer_OnDeviceSizeInBytes_Args_STRUCT_SIZE;
}
EXPORT size_t pjrt_buffer_fixture_delete_args_size(void) {
  return PJRT_Buffer_Delete_Args_STRUCT_SIZE;
}
EXPORT size_t pjrt_buffer_fixture_is_deleted_args_size(void) {
  return PJRT_Buffer_IsDeleted_Args_STRUCT_SIZE;
}
EXPORT void pjrt_buffer_fixture_set_is_on_cpu(int value) {
  is_on_cpu_value = value;
}
EXPORT void pjrt_buffer_fixture_set_element_type(int32_t value) {
  buffer_state.type = (PJRT_Buffer_Type)value;
}
EXPORT void pjrt_buffer_fixture_set_layout_kind(int value) {
  layout_kind = value;
}
EXPORT void pjrt_buffer_fixture_set_shape_and_size(size_t num_dims,
                                                   size_t size) {
  buffer_state.num_dims = num_dims <= 3 ? num_dims : 3;
  buffer_state.size = size;
}
EXPORT void pjrt_buffer_fixture_set_bytes(const uint8_t* src, size_t len) {
  size_t copy_len =
      len <= sizeof(buffer_state.bytes) ? len : sizeof(buffer_state.bytes);
  if (src != NULL && copy_len > 0) {
    memcpy(buffer_state.bytes, src, copy_len);
  }
}
EXPORT void pjrt_buffer_fixture_set_null_zerocopy_slots(int mask) {
  api.PJRT_Buffer_GetMemoryLayout =
      (mask & 1) ? NULL : buffer_get_memory_layout;
  api.PJRT_Buffer_IncreaseExternalReferenceCount =
      (mask & 2) ? NULL : buffer_increase_external_reference_count;
  api.PJRT_Buffer_DecreaseExternalReferenceCount =
      (mask & 4) ? NULL : buffer_decrease_external_reference_count;
  api.PJRT_Buffer_OpaqueDeviceMemoryDataPointer =
      (mask & 8) ? NULL : buffer_opaque_device_memory_data_pointer;
}
EXPORT const void* pjrt_buffer_fixture_bytes_ptr(void) {
  return (const void*)buffer_state.bytes;
}
EXPORT int pjrt_buffer_fixture_external_ref_count(void) {
  return external_ref_count;
}
EXPORT int pjrt_buffer_fixture_increase_external_ref_calls(void) {
  return increase_external_ref_calls;
}
EXPORT int pjrt_buffer_fixture_decrease_external_ref_calls(void) {
  return decrease_external_ref_calls;
}
EXPORT int pjrt_buffer_fixture_get_memory_layout_calls(void) {
  return get_memory_layout_calls;
}
EXPORT int pjrt_buffer_fixture_opaque_data_ptr_calls(void) {
  return opaque_data_ptr_calls;
}
EXPORT int pjrt_buffer_fixture_destroy_saw_zero_external_ref(void) {
  return destroy_saw_zero_external_ref;
}
EXPORT size_t pjrt_buffer_fixture_memory_layout_tiled_struct_size(void) {
  return PJRT_Buffer_MemoryLayout_Tiled_STRUCT_SIZE;
}
EXPORT size_t pjrt_buffer_fixture_memory_layout_strides_struct_size(void) {
  return PJRT_Buffer_MemoryLayout_Strides_STRUCT_SIZE;
}
EXPORT size_t pjrt_buffer_fixture_memory_layout_struct_size(void) {
  return PJRT_Buffer_MemoryLayout_STRUCT_SIZE;
}
EXPORT size_t pjrt_buffer_fixture_memory_layout_sizeof(void) {
  return sizeof(PJRT_Buffer_MemoryLayout);
}
EXPORT size_t pjrt_buffer_fixture_get_memory_layout_args_size(void) {
  return PJRT_Buffer_GetMemoryLayout_Args_STRUCT_SIZE;
}
EXPORT size_t pjrt_buffer_fixture_increase_external_ref_args_size(void) {
  return PJRT_Buffer_IncreaseExternalReferenceCount_Args_STRUCT_SIZE;
}
EXPORT size_t pjrt_buffer_fixture_decrease_external_ref_args_size(void) {
  return PJRT_Buffer_DecreaseExternalReferenceCount_Args_STRUCT_SIZE;
}
EXPORT size_t pjrt_buffer_fixture_opaque_data_ptr_args_size(void) {
  return PJRT_Buffer_OpaqueDeviceMemoryDataPointer_Args_STRUCT_SIZE;
}
EXPORT size_t pjrt_buffer_fixture_get_memory_layout_slot_offset(void) {
  return offsetof(PJRT_Api, PJRT_Buffer_GetMemoryLayout);
}
EXPORT size_t pjrt_buffer_fixture_increase_external_ref_slot_offset(void) {
  return offsetof(PJRT_Api, PJRT_Buffer_IncreaseExternalReferenceCount);
}
EXPORT size_t pjrt_buffer_fixture_decrease_external_ref_slot_offset(void) {
  return offsetof(PJRT_Api, PJRT_Buffer_DecreaseExternalReferenceCount);
}
EXPORT size_t pjrt_buffer_fixture_opaque_data_ptr_slot_offset(void) {
  return offsetof(PJRT_Api, PJRT_Buffer_OpaqueDeviceMemoryDataPointer);
}

