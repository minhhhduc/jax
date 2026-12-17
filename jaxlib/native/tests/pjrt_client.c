// SPDX-License-Identifier: Apache-2.0
// PJRT client/device ABI fixture; this is not a backend.
#include "../xla/pjrt/c/pjrt_c_api.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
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
  int owns_message;
} FixtureError;

typedef struct FixtureClient {
  PJRT_KeyValueGetCallback get;
  void* get_arg;
  PJRT_KeyValueTryGetCallback try_get;
  void* try_get_arg;
  PJRT_KeyValuePutCallback put;
  void* put_arg;
} FixtureClient;
typedef struct FixtureLoadedExecutable {
  int live;
} FixtureLoadedExecutable;
typedef struct FixtureExecutable {
  int live;
  size_t num_replicas;
  size_t num_partitions;
  size_t num_outputs;
} FixtureExecutable;
struct PJRT_Buffer {
  int live;
  int id;
};
struct PJRT_Event {
  int live;
  int ready;
};
struct PJRT_SerializedExecutable {
  int live;
};

typedef struct FixtureDescription {
  int id;
  int process_index;
  const char* kind;
  const char* debug;
  const char* text;
} FixtureDescription;
typedef struct FixtureDevice {
  FixtureDescription* description;
  int addressable;
  int local_hardware_id;
} FixtureDevice;

static FixtureDescription descriptions[3] = {
    {7, 3, "fixture-kind", "fixture-debug", "FixtureDevice(id=7)"},
    {8, 4, "remote-kind", "remote-debug", "FixtureDevice(id=8)"},
    {9, 3, "fixture-kind-2", "fixture-debug-2", "FixtureDevice(id=9)"},
};
static FixtureDevice devices[3] = {
    {&descriptions[0], 1, 17},
    {&descriptions[1], 0, -1},
    {&descriptions[2], 1, 19},
};
static PJRT_Device* all_devices[3] = {(PJRT_Device*)&devices[0],
                                      (PJRT_Device*)&devices[1],
                                      (PJRT_Device*)&devices[2]};
static PJRT_Device* addressable_devices[2] = {(PJRT_Device*)&devices[0],
                                              (PJRT_Device*)&devices[2]};
static PJRT_Device* null_addressable_devices[2] = {(PJRT_Device*)&devices[0], NULL};

typedef struct FixtureMemory {
  int id;
} FixtureMemory;
static FixtureMemory fixture_memories[2] = {{0}, {1}};
static PJRT_Memory* memory_handles[2] = {(PJRT_Memory*)&fixture_memories[0],
                                         (PJRT_Memory*)&fixture_memories[1]};
static PJRT_Memory* null_second_memory[2] = {(PJRT_Memory*)&fixture_memories[0], NULL};
static PJRT_Device* memory_devices[2] = {(PJRT_Device*)&devices[0], NULL};

static int mode;
static int create_calls;
static int error_destroy_calls;
static int client_destroy_calls;
static int callback_calls;
static int value_deleter_calls;
static int get_error_calls;
static int get_deleter_seen;
static int try_get_error_calls;
static int try_get_deleter_seen;
static int put_error_calls;
static int callback_error_calls;
static int options_seen;
static int zero_options_pointer_ok;
static int lease_probe_calls;
static int compile_calls;
static int loaded_destroy_calls;
static int loaded_get_executable_calls;
static int executable_destroy_calls;
static int executable_metadata_calls;
static int serialized_deleter_calls;
static int deserialize_calls;
static int deserialize_input_seen;
static int deserialize_options_seen;
static int deserialize_empty_options_nonnull;
static int execute_calls;
static int buffer_destroy_calls;
static int event_destroy_calls;
static size_t last_execute_num_devices;
static size_t last_execute_num_args;
static size_t execute_output_count;
static PJRT_ExecuteOptions* last_execute_options;
static PJRT_Buffer* const* const* last_execute_argument_lists;
static PJRT_Device* last_execute_device;
static FixtureLoadedExecutable loaded_state;
static FixtureExecutable executable_state;
static struct PJRT_SerializedExecutable serialized_state;
static const char serialized_bytes[] = {'s', '\0', 'e', 'r'};
static PJRT_Buffer_Type executable_output_types[] = {
    PJRT_Buffer_Type_S32, PJRT_Buffer_Type_F32};
static const int64_t executable_output_dims[] = {2, 3, 4};
static const size_t executable_output_dim_sizes[] = {2, 1};
static const size_t executable_negative_output_dim_sizes[] = {1};
static const int64_t executable_negative_output_dims[] = {-1};
static struct PJRT_Buffer execute_buffers[8];
static struct PJRT_Event execute_events[2];
static const PJRT_Program* last_compile_program;
static const char* last_compile_options;
static size_t last_compile_options_size;
static size_t table_size = PJRT_Api_STRUCT_SIZE;

static void error_destroy(FixtureError* error) {
  if (error->owns_message) free((void*)error->message);
  free(error);
}
static void error_message(const FixtureError* error, const char** message,
                          size_t* size) {
  *message = error->message;
  *size = error->message_size;
}
static PJRT_Error_Code error_code(const FixtureError* error) {
  return (PJRT_Error_Code)error->code;
}
static const PJRT_Error_FunctionTable error_vtable = {
    .struct_size = PJRT_Error_FunctionTable_STRUCT_SIZE,
    .instance_size = sizeof(FixtureError),
    .destroy = (void (*)(PJRT_Error*))error_destroy,
    .message = (void (*)(const PJRT_Error*, const char**, size_t*))error_message,
    .get_code = (PJRT_Error_Code (*)(const PJRT_Error*))error_code,
};

static PJRT_Error* make_error(int32_t code, const char* message) {
  FixtureError* error = (FixtureError*)calloc(1, sizeof(FixtureError));
  if (error == NULL) return NULL;
  error->base.vtable = &error_vtable;
  error->code = code;
  error->message = message;
  error->message_size = strlen(message);
  return (PJRT_Error*)error;
}

static void fixture_error_destroy(PJRT_Error_Destroy_Args* args) {
  if (args == NULL || args->error == NULL) return;
  ++error_destroy_calls;
  error_destroy((FixtureError*)args->error);
}
static void fixture_error_message(PJRT_Error_Message_Args* args) {
  FixtureError* error = (FixtureError*)args->error;
  args->message = error->message;
  args->message_size = error->message_size;
}
static PJRT_Error* fixture_error_code(PJRT_Error_GetCode_Args* args) {
  FixtureError* error = (FixtureError*)args->error;
  args->code = error->code;
  return NULL;
}

static PJRT_Error* callback_error(PJRT_Error_Code code, const char* message,
                                  size_t message_size) {
  ++callback_error_calls;
  if (mode == 12) return NULL;
  if (mode == 13) code = PJRT_Error_Code_OK;
  FixtureError* error = (FixtureError*)calloc(1, sizeof(FixtureError));
  if (error == NULL) return NULL;
  error->base.vtable = &error_vtable;
  error->code = code;
  char* copy = (char*)malloc(message_size == 0 ? 1 : message_size);
  if (copy == NULL) {
    free(error);
    return NULL;
  }
  if (message_size != 0) memcpy(copy, message, message_size);
  error->message = copy;
  error->message_size = message_size;
  error->owns_message = 1;
  return (PJRT_Error*)error;
}
static PJRT_CallbackError callback_error_fn = callback_error;

static void invoke_callbacks(FixtureClient* client, int error_mode) {
  static const char key[] = {'k', '\0', 'y'};
  static const char value[] = {'v', '\0', 'x'};
  ++callback_calls;
  if (mode >= 10 && mode <= 12) {
    fprintf(stderr, "PJRT_FIXTURE_CALLBACK_MODE=%d\n", mode);
    fflush(stderr);
  }
  if (client->get != NULL) {
    PJRT_KeyValueGetCallback_Args args = {
        .struct_size = PJRT_KeyValueGetCallback_Args_STRUCT_SIZE,
        .key = key,
        .key_size = sizeof(key),
        .timeout_in_ms = 17,
        .callback_error = mode == 10 ? NULL : &callback_error_fn,
        .user_arg = client->get_arg,
    };
    if (error_mode == 5 || error_mode == 14) {
      args.key = "error";
      args.key_size = 5;
    }
    PJRT_Error* error = client->get(&args);
    if (error != NULL) {
      ++get_error_calls;
      PJRT_Error_Destroy_Args destroy = {
          .struct_size = PJRT_Error_Destroy_Args_STRUCT_SIZE,
          .error = error,
      };
      fixture_error_destroy(&destroy);
    } else if (!error_mode && args.value_deleter_callback != NULL) {
      ++get_deleter_seen;
      ++value_deleter_calls;
      args.value_deleter_callback(args.value);
    }
  }
  if (client->try_get != NULL) {
    PJRT_KeyValueTryGetCallback_Args args = {
        .struct_size = PJRT_KeyValueTryGetCallback_Args_STRUCT_SIZE,
        .key = key,
        .key_size = sizeof(key),
        .callback_error = mode == 10 ? NULL : &callback_error_fn,
        .user_arg = client->try_get_arg,
    };
    if (error_mode == 14) {
      args.key = "error";
      args.key_size = 5;
    }
    PJRT_Error* error = client->try_get(&args);
    if (error != NULL) {
      ++try_get_error_calls;
      PJRT_Error_Destroy_Args destroy = {
          .struct_size = PJRT_Error_Destroy_Args_STRUCT_SIZE,
          .error = error,
      };
      fixture_error_destroy(&destroy);
    } else if (args.value_deleter_callback != NULL) {
      ++try_get_deleter_seen;
      ++value_deleter_calls;
      args.value_deleter_callback(args.value);
    }
  }
  if (client->put != NULL) {
    PJRT_KeyValuePutCallback_Args args = {
        .struct_size = PJRT_KeyValuePutCallback_Args_STRUCT_SIZE,
        .key = key,
        .key_size = sizeof(key),
        .value = value,
        .value_size = sizeof(value),
        .callback_error = mode == 10 ? NULL : &callback_error_fn,
        .user_arg = client->put_arg,
    };
    if (error_mode == 14) {
      args.key = "error";
      args.key_size = 5;
    }
    PJRT_Error* error = client->put(&args);
    if (error != NULL) {
      ++put_error_calls;
      PJRT_Error_Destroy_Args destroy = {
          .struct_size = PJRT_Error_Destroy_Args_STRUCT_SIZE,
          .error = error,
      };
      fixture_error_destroy(&destroy);
    }
  }
}

static PJRT_Error* fixture_client_create(PJRT_Client_Create_Args* args) {
  ++create_calls;
  if (args == NULL || args->struct_size < PJRT_Client_Create_Args_STRUCT_SIZE)
    return make_error(PJRT_Error_Code_INVALID_ARGUMENT, "short create args");
  if (mode == 7) return make_error(PJRT_Error_Code_INVALID_ARGUMENT, "create failed");
  if (mode == 8) {
    args->client = (PJRT_Client*)calloc(1, sizeof(FixtureClient));
    return make_error(PJRT_Error_Code_INVALID_ARGUMENT, "create failed with output");
  }
  if (mode == 9) return NULL;
  if (args->num_options == 0) {
    zero_options_pointer_ok = args->create_options == NULL;
    if (!zero_options_pointer_ok)
      return make_error(PJRT_Error_Code_INVALID_ARGUMENT,
                        "zero options pointer is non-null");
  }
  if (args->num_options == 5) {
    const PJRT_NamedValue* options = args->create_options;
    const char string_name[] = {'s', 't', 'r', 'i', 'n', 'g', '\0'};
    options_seen = options != NULL && options[0].type == PJRT_NamedValue_kString &&
                   options[0].name_size == sizeof(string_name) &&
                   memcmp(options[0].name, string_name, sizeof(string_name)) == 0 &&
                   options[0].value_size == 2 && options[1].type == PJRT_NamedValue_kInt64 &&
                   options[1].value_size == 1 && options[2].type == PJRT_NamedValue_kInt64List &&
                   options[2].value_size == 2 && options[3].type == PJRT_NamedValue_kFloat &&
                   options[3].value_size == 1 && options[4].type == PJRT_NamedValue_kBool &&
                   options[4].value_size == 1;
    if (!options_seen)
      return make_error(PJRT_Error_Code_INVALID_ARGUMENT, "options mismatch");
  }
  FixtureClient* client = (FixtureClient*)calloc(1, sizeof(FixtureClient));
  if (client == NULL) return make_error(PJRT_Error_Code_RESOURCE_EXHAUSTED, "allocation failed");
  client->get = args->kv_get_callback;
  client->get_arg = args->kv_get_user_arg;
  client->try_get = args->kv_try_get_callback;
  client->try_get_arg = args->kv_try_get_user_arg;
  client->put = args->kv_put_callback;
  client->put_arg = args->kv_put_user_arg;
  args->client = (PJRT_Client*)client;
  if (mode == 4 || mode == 5 || mode == 10 || mode == 11 || mode == 12 ||
      mode == 13 || mode == 14) {
    invoke_callbacks(client, mode == 4 ? 0 : mode == 13 ? 5 : mode);
  }
  return NULL;
}

static PJRT_Error* fixture_client_platform_name(PJRT_Client_PlatformName_Args* args) {
  if (args == NULL || args->struct_size < PJRT_Client_PlatformName_Args_STRUCT_SIZE)
    return make_error(PJRT_Error_Code_INVALID_ARGUMENT, "short platform name args");
  args->platform_name = "cuda";
  args->platform_name_size = 4;
  if (mode == 20) args->platform_name = NULL;
  if (mode == 21) { args->platform_name = NULL; args->platform_name_size = 5; }
  if (mode == 29) { args->platform_name = NULL; args->platform_name_size = 0; }
  if (mode == 26) return make_error(PJRT_Error_Code_INTERNAL, "platform name failed");
  return NULL;
}
static PJRT_Error* fixture_client_process_index(PJRT_Client_ProcessIndex_Args* args) {
  if (args == NULL || args->struct_size < PJRT_Client_ProcessIndex_Args_STRUCT_SIZE)
    return make_error(PJRT_Error_Code_INVALID_ARGUMENT, "short process index args");
  args->process_index = 3;
  if (mode == 26) return make_error(PJRT_Error_Code_INTERNAL, "process index failed");
  return NULL;
}
static PJRT_Error* fixture_client_platform_version(PJRT_Client_PlatformVersion_Args* args) {
  if (args == NULL || args->struct_size < PJRT_Client_PlatformVersion_Args_STRUCT_SIZE)
    return make_error(PJRT_Error_Code_INVALID_ARGUMENT, "short platform version args");
  args->platform_version = "fixture-1.2";
  args->platform_version_size = strlen(args->platform_version);
  if (mode == 29) { args->platform_version = NULL; args->platform_version_size = 0; }
  if (mode == 26) return make_error(PJRT_Error_Code_INTERNAL, "platform version failed");
  return NULL;
}
static PJRT_Error* fixture_client_devices(PJRT_Client_Devices_Args* args) {
  if (args == NULL || args->struct_size < PJRT_Client_Devices_Args_STRUCT_SIZE)
    return make_error(PJRT_Error_Code_INVALID_ARGUMENT, "short devices args");
  args->devices = all_devices;
  args->num_devices = 3;
  if (mode == 22) args->devices = NULL;
  if (mode == 23) { all_devices[1] = NULL; }
  if (mode == 29) { args->devices = NULL; args->num_devices = 0; }
  if (mode == 27) args->devices = (PJRT_Device* const*)(((const char*)all_devices) + 1);
  if (mode == 28) { args->devices = (PJRT_Device* const*)(UINTPTR_MAX - 3); args->num_devices = 2; }
  if (mode == 26) return make_error(PJRT_Error_Code_INTERNAL, "devices failed");
  return NULL;
}
static PJRT_Error* fixture_client_addressable_devices(PJRT_Client_AddressableDevices_Args* args) {
  if (args == NULL || args->struct_size < PJRT_Client_AddressableDevices_Args_STRUCT_SIZE)
    return make_error(PJRT_Error_Code_INVALID_ARGUMENT, "short addressable args");
  args->addressable_devices = addressable_devices;
  args->num_addressable_devices = 2;
  if (mode == 29) { args->addressable_devices = NULL; args->num_addressable_devices = 0; }
  if (mode == 26) return make_error(PJRT_Error_Code_INTERNAL, "addressable devices failed");
  return NULL;
}
static PJRT_Error* fixture_client_lookup_device(PJRT_Client_LookupDevice_Args* args) {
  if (args == NULL || args->struct_size < PJRT_Client_LookupDevice_Args_STRUCT_SIZE)
    return make_error(PJRT_Error_Code_INVALID_ARGUMENT, "short lookup args");
  args->device = NULL;
  for (int i = 0; i < 3; ++i) if (descriptions[i].id == args->id) args->device = all_devices[i];
  if (args->device == NULL) return make_error(PJRT_Error_Code_NOT_FOUND, "device not found");
  if (mode == 24) args->device = NULL;
  if (mode == 26) return make_error(PJRT_Error_Code_INTERNAL, "lookup failed");
  return NULL;
}
static PJRT_Error* fixture_client_lookup_addressable_device(PJRT_Client_LookupAddressableDevice_Args* args) {
  if (args == NULL || args->struct_size < PJRT_Client_LookupAddressableDevice_Args_STRUCT_SIZE)
    return make_error(PJRT_Error_Code_INVALID_ARGUMENT, "short local lookup args");
  args->addressable_device = NULL;
  for (int i = 0; i < 3; ++i)
    if (devices[i].addressable && devices[i].local_hardware_id == args->local_hardware_id)
      args->addressable_device = all_devices[i];
  if (args->addressable_device == NULL) return make_error(PJRT_Error_Code_NOT_FOUND, "local device not found");
  if (mode == 24) args->addressable_device = NULL;
  if (mode == 26) return make_error(PJRT_Error_Code_INTERNAL, "local lookup failed");
  return NULL;
}
static PJRT_Error* fixture_device_description(PJRT_Device_GetDescription_Args* args) {
  if (args == NULL || args->struct_size < PJRT_Device_GetDescription_Args_STRUCT_SIZE)
    return make_error(PJRT_Error_Code_INVALID_ARGUMENT, "short description args");
  FixtureDevice* device = (FixtureDevice*)args->device;
  if (device == NULL) return make_error(PJRT_Error_Code_INVALID_ARGUMENT, "null device");
  args->device_description = (PJRT_DeviceDescription*)device->description;
  if (mode == 25) args->device_description = NULL;
  if (mode == 26) return make_error(PJRT_Error_Code_INTERNAL, "description failed");
  return NULL;
}
static PJRT_Error* fixture_description_id(PJRT_DeviceDescription_Id_Args* args) {
  if (args == NULL || args->struct_size < PJRT_DeviceDescription_Id_Args_STRUCT_SIZE) return make_error(PJRT_Error_Code_INVALID_ARGUMENT, "short id args");
  FixtureDescription* d = (FixtureDescription*)args->device_description; if (!d) return make_error(PJRT_Error_Code_INVALID_ARGUMENT, "null description");
  args->id = d->id; if (mode == 26 || mode == 31) return make_error(PJRT_Error_Code_INTERNAL, "id failed"); return NULL;
}
static PJRT_Error* fixture_description_process_index(PJRT_DeviceDescription_ProcessIndex_Args* args) {
  if (args == NULL || args->struct_size < PJRT_DeviceDescription_ProcessIndex_Args_STRUCT_SIZE) return make_error(PJRT_Error_Code_INVALID_ARGUMENT, "short process index args");
  FixtureDescription* d = (FixtureDescription*)args->device_description; if (!d) return make_error(PJRT_Error_Code_INVALID_ARGUMENT, "null description");
  args->process_index = d->process_index; if (mode == 26 || mode == 32) return make_error(PJRT_Error_Code_INTERNAL, "description process failed"); return NULL;
}
/* The header field names are intentionally spelled out below so this fixture
 * also catches accidental Rust record-field substitutions. */
static PJRT_Error* fixture_description_kind(PJRT_DeviceDescription_Kind_Args* args) {
  if (args == NULL || args->struct_size < PJRT_DeviceDescription_Kind_Args_STRUCT_SIZE) return make_error(PJRT_Error_Code_INVALID_ARGUMENT, "short kind args");
  FixtureDescription* d = (FixtureDescription*)args->device_description; if (!d) return make_error(PJRT_Error_Code_INVALID_ARGUMENT, "null description");
  args->device_kind = d->kind; args->device_kind_size = strlen(d->kind);
  if (mode == 29) { args->device_kind = NULL; args->device_kind_size = 0; }
  if (mode == 26 || mode == 33) return make_error(PJRT_Error_Code_INTERNAL, "kind failed"); return NULL;
}
static PJRT_Error* fixture_description_debug(PJRT_DeviceDescription_DebugString_Args* args) {
  if (args == NULL || args->struct_size < PJRT_DeviceDescription_DebugString_Args_STRUCT_SIZE) return make_error(PJRT_Error_Code_INVALID_ARGUMENT, "short debug args");
  FixtureDescription* d = (FixtureDescription*)args->device_description; if (!d) return make_error(PJRT_Error_Code_INVALID_ARGUMENT, "null description");
  args->debug_string = d->debug; args->debug_string_size = strlen(d->debug);
  if (mode == 29) { args->debug_string = NULL; args->debug_string_size = 0; }
  if (mode == 26 || mode == 34) return make_error(PJRT_Error_Code_INTERNAL, "debug failed"); return NULL;
}
static PJRT_Error* fixture_description_to_string(PJRT_DeviceDescription_ToString_Args* args) {
  if (args == NULL || args->struct_size < PJRT_DeviceDescription_ToString_Args_STRUCT_SIZE) return make_error(PJRT_Error_Code_INVALID_ARGUMENT, "short tostring args");
  FixtureDescription* d = (FixtureDescription*)args->device_description; if (!d) return make_error(PJRT_Error_Code_INVALID_ARGUMENT, "null description");
  args->to_string = d->text; args->to_string_size = strlen(d->text);
  if (mode == 29) { args->to_string = NULL; args->to_string_size = 0; }
  if (mode == 26 || mode == 35) return make_error(PJRT_Error_Code_INTERNAL, "to string failed"); return NULL;
}
static PJRT_Error* fixture_device_is_addressable(PJRT_Device_IsAddressable_Args* args) {
  if (args == NULL || args->struct_size < PJRT_Device_IsAddressable_Args_STRUCT_SIZE) return make_error(PJRT_Error_Code_INVALID_ARGUMENT, "short addressability args");
  FixtureDevice* d = (FixtureDevice*)args->device; if (!d) return make_error(PJRT_Error_Code_INVALID_ARGUMENT, "null device");
  args->is_addressable = d->addressable != 0; if (mode == 26 || mode == 36) return make_error(PJRT_Error_Code_INTERNAL, "addressability failed"); return NULL;
}
static PJRT_Error* fixture_device_local_hardware_id(PJRT_Device_LocalHardwareId_Args* args) {
  if (args == NULL || args->struct_size < PJRT_Device_LocalHardwareId_Args_STRUCT_SIZE) return make_error(PJRT_Error_Code_INVALID_ARGUMENT, "short local id args");
  FixtureDevice* d = (FixtureDevice*)args->device; if (!d) return make_error(PJRT_Error_Code_INVALID_ARGUMENT, "null device");
  args->local_hardware_id = d->local_hardware_id; if (mode == 26 || mode == 37) return make_error(PJRT_Error_Code_INTERNAL, "local id failed"); return NULL;
}

static PJRT_Error* fixture_device_addressable_memories(
    PJRT_Device_AddressableMemories_Args* args) {
  if (args == NULL ||
      args->struct_size < PJRT_Device_AddressableMemories_Args_STRUCT_SIZE)
    return make_error(PJRT_Error_Code_INVALID_ARGUMENT, "short memories args");
  FixtureDevice* d = (FixtureDevice*)args->device;
  if (d == NULL) return make_error(PJRT_Error_Code_INVALID_ARGUMENT, "null device");
  if (mode == 38) return make_error(PJRT_Error_Code_INTERNAL, "memories failed");
  args->memories = (PJRT_Memory* const*)(mode == 39 ? NULL : memory_handles);
  args->num_memories = 2;
  if (mode == 40) args->memories = (PJRT_Memory* const*)null_second_memory;
  return NULL;
}

static PJRT_Error* fixture_device_default_memory(
    PJRT_Device_DefaultMemory_Args* args) {
  if (args == NULL ||
      args->struct_size < PJRT_Device_DefaultMemory_Args_STRUCT_SIZE)
    return make_error(PJRT_Error_Code_INVALID_ARGUMENT, "short default memory args");
  FixtureDevice* d = (FixtureDevice*)args->device;
  if (d == NULL) return make_error(PJRT_Error_Code_INVALID_ARGUMENT, "null device");
  if (mode == 41) return make_error(PJRT_Error_Code_INTERNAL, "default memory failed");
  args->memory = mode == 42 ? NULL : (PJRT_Memory*)&fixture_memories[0];
  return NULL;
}

static PJRT_Error* fixture_memory_id(PJRT_Memory_Id_Args* args) {
  if (args == NULL || args->struct_size < PJRT_Memory_Id_Args_STRUCT_SIZE)
    return make_error(PJRT_Error_Code_INVALID_ARGUMENT, "short memory id args");
  FixtureMemory* memory = (FixtureMemory*)args->memory;
  if (memory == NULL) return make_error(PJRT_Error_Code_INVALID_ARGUMENT, "null memory");
  if (mode == 43) return make_error(PJRT_Error_Code_INTERNAL, "memory id failed");
  args->id = memory->id;
  return NULL;
}

static PJRT_Error* fixture_memory_kind(PJRT_Memory_Kind_Args* args) {
  if (args == NULL || args->struct_size < PJRT_Memory_Kind_Args_STRUCT_SIZE)
    return make_error(PJRT_Error_Code_INVALID_ARGUMENT, "short memory kind args");
  FixtureMemory* memory = (FixtureMemory*)args->memory;
  if (memory == NULL) return make_error(PJRT_Error_Code_INVALID_ARGUMENT, "null memory");
  if (mode == 43) return make_error(PJRT_Error_Code_INTERNAL, "memory kind failed");
  static const char device_kind[] = "device";
  static const char host_kind[] = "host";
  args->kind = mode == 44 ? NULL : (memory->id == 0 ? device_kind : host_kind);
  args->kind_size = mode == 44 ? 0 : (memory->id == 0 ? sizeof(device_kind) - 1
                                                      : sizeof(host_kind) - 1);
  return NULL;
}

static PJRT_Error* fixture_memory_debug_string(PJRT_Memory_DebugString_Args* args) {
  if (args == NULL || args->struct_size < PJRT_Memory_DebugString_Args_STRUCT_SIZE)
    return make_error(PJRT_Error_Code_INVALID_ARGUMENT, "short memory debug args");
  FixtureMemory* memory = (FixtureMemory*)args->memory;
  if (memory == NULL) return make_error(PJRT_Error_Code_INVALID_ARGUMENT, "null memory");
  if (mode == 43) return make_error(PJRT_Error_Code_INTERNAL, "memory debug failed");
  static const char debug_strings[2][16] = {"memory-debug-0", "memory-debug-1"};
  args->debug_string = debug_strings[memory->id];
  args->debug_string_size = strlen(debug_strings[memory->id]);
  return NULL;
}

static PJRT_Error* fixture_memory_to_string(PJRT_Memory_ToString_Args* args) {
  if (args == NULL || args->struct_size < PJRT_Memory_ToString_Args_STRUCT_SIZE)
    return make_error(PJRT_Error_Code_INVALID_ARGUMENT, "short memory string args");
  FixtureMemory* memory = (FixtureMemory*)args->memory;
  if (memory == NULL) return make_error(PJRT_Error_Code_INVALID_ARGUMENT, "null memory");
  if (mode == 43) return make_error(PJRT_Error_Code_INTERNAL, "memory string failed");
  static const char to_strings[2][10] = {"Memory(0)", "Memory(1)"};
  args->to_string = to_strings[memory->id];
  args->to_string_size = strlen(to_strings[memory->id]);
  return NULL;
}

static PJRT_Error* fixture_memory_addressable_by_devices(
    PJRT_Memory_AddressableByDevices_Args* args) {
  if (args == NULL ||
      args->struct_size < PJRT_Memory_AddressableByDevices_Args_STRUCT_SIZE)
    return make_error(PJRT_Error_Code_INVALID_ARGUMENT, "short memory devices args");
  FixtureMemory* memory = (FixtureMemory*)args->memory;
  if (memory == NULL) return make_error(PJRT_Error_Code_INVALID_ARGUMENT, "null memory");
  if (mode == 45) return make_error(PJRT_Error_Code_INTERNAL, "memory devices failed");
  args->devices = mode == 46 ? NULL : memory_devices;
  args->num_devices = mode == 46 ? 1 : 1;
  if (mode == 46) return NULL;
  return NULL;
}

static PJRT_Error* fixture_client_destroy(PJRT_Client_Destroy_Args* args) {
  ++client_destroy_calls;
  if (args == NULL || args->struct_size < PJRT_Client_Destroy_Args_STRUCT_SIZE)
    return make_error(PJRT_Error_Code_INVALID_ARGUMENT, "short destroy args");
  FixtureClient* client = (FixtureClient*)args->client;
  if (client != NULL) {
    invoke_callbacks(client, 0);
    free(client);
  }
  if (mode == 6 || mode == 15) {
    fprintf(stderr, "PJRT_FIXTURE_DESTROY_CALLS=%d MESSAGE=%s\n",
            client_destroy_calls,
            mode == 6 ? "destroy failed" : "destroy code ok");
    fflush(stderr);
    return make_error(mode == 6 ? PJRT_Error_Code_INTERNAL : PJRT_Error_Code_OK,
                      mode == 6 ? "destroy failed" : "destroy code ok");
  }
  return NULL;
}

static PJRT_Error* fixture_buffer_destroy(PJRT_Buffer_Destroy_Args* args) {
  ++buffer_destroy_calls;
  if (args == NULL || args->struct_size < PJRT_Buffer_Destroy_Args_STRUCT_SIZE)
    return make_error(PJRT_Error_Code_INVALID_ARGUMENT, "short buffer destroy args");
  if (args->buffer != NULL) ((struct PJRT_Buffer*)args->buffer)->live = 0;
  return NULL;
}
static PJRT_Error* fixture_buffer_element_type(PJRT_Buffer_ElementType_Args* args) {
  if (args == NULL || args->struct_size < PJRT_Buffer_ElementType_Args_STRUCT_SIZE)
    return make_error(PJRT_Error_Code_INVALID_ARGUMENT, "short buffer type args");
  args->type = PJRT_Buffer_Type_S32;
  return NULL;
}
static PJRT_Error* fixture_buffer_dimensions(PJRT_Buffer_Dimensions_Args* args) {
  static const int64_t dims[] = {1};
  if (args == NULL || args->struct_size < PJRT_Buffer_Dimensions_Args_STRUCT_SIZE)
    return make_error(PJRT_Error_Code_INVALID_ARGUMENT, "short buffer dimensions args");
  args->dims = dims;
  args->num_dims = 1;
  return NULL;
}
static PJRT_Error* fixture_buffer_size(PJRT_Buffer_OnDeviceSizeInBytes_Args* args) {
  if (args == NULL || args->struct_size < PJRT_Buffer_OnDeviceSizeInBytes_Args_STRUCT_SIZE)
    return make_error(PJRT_Error_Code_INVALID_ARGUMENT, "short buffer size args");
  args->on_device_size_in_bytes = sizeof(int32_t);
  return NULL;
}
static PJRT_Error* fixture_buffer_delete(PJRT_Buffer_Delete_Args* args) {
  if (args == NULL || args->struct_size < PJRT_Buffer_Delete_Args_STRUCT_SIZE)
    return make_error(PJRT_Error_Code_INVALID_ARGUMENT, "short buffer delete args");
  if (args->buffer != NULL) ((struct PJRT_Buffer*)args->buffer)->live = 0;
  return NULL;
}
static PJRT_Error* fixture_buffer_is_deleted(PJRT_Buffer_IsDeleted_Args* args) {
  if (args == NULL || args->struct_size < PJRT_Buffer_IsDeleted_Args_STRUCT_SIZE)
    return make_error(PJRT_Error_Code_INVALID_ARGUMENT, "short buffer is-deleted args");
  args->is_deleted = args->buffer == NULL || !((struct PJRT_Buffer*)args->buffer)->live;
  return NULL;
}
static PJRT_Error* fixture_event_destroy(PJRT_Event_Destroy_Args* args) {
  ++event_destroy_calls;
  if (args == NULL || args->struct_size < PJRT_Event_Destroy_Args_STRUCT_SIZE)
    return make_error(PJRT_Error_Code_INVALID_ARGUMENT, "short event destroy args");
  if (args->event != NULL) ((struct PJRT_Event*)args->event)->live = 0;
  return NULL;
}
static PJRT_Error* fixture_event_is_ready(PJRT_Event_IsReady_Args* args) {
  if (args == NULL || args->struct_size < PJRT_Event_IsReady_Args_STRUCT_SIZE)
    return make_error(PJRT_Error_Code_INVALID_ARGUMENT, "short event ready args");
  args->is_ready = args->event != NULL && ((struct PJRT_Event*)args->event)->ready;
  return NULL;
}
static PJRT_Error* fixture_event_error(PJRT_Event_Error_Args* args) {
  if (args == NULL || args->struct_size < PJRT_Event_Error_Args_STRUCT_SIZE)
    return make_error(PJRT_Error_Code_INVALID_ARGUMENT, "short event error args");
  return NULL;
}
static PJRT_Error* fixture_event_await(PJRT_Event_Await_Args* args) {
  if (args == NULL || args->struct_size < PJRT_Event_Await_Args_STRUCT_SIZE)
    return make_error(PJRT_Error_Code_INVALID_ARGUMENT, "short event await args");
  return NULL;
}

static PJRT_Error* fixture_loaded_executable_destroy(
    PJRT_LoadedExecutable_Destroy_Args* args) {
  ++loaded_destroy_calls;
  if (args == NULL ||
      args->struct_size < PJRT_LoadedExecutable_Destroy_Args_STRUCT_SIZE)
    return make_error(PJRT_Error_Code_INVALID_ARGUMENT,
                      "short loaded executable destroy args");
  loaded_state.live = 0;
  if (mode == 42)
    return make_error(PJRT_Error_Code_INTERNAL, "loaded executable destroy failed");
  return NULL;
}

static PJRT_Error* fixture_loaded_executable_get_executable(
    PJRT_LoadedExecutable_GetExecutable_Args* args) {
  ++loaded_get_executable_calls;
  if (args == NULL ||
      args->struct_size < PJRT_LoadedExecutable_GetExecutable_Args_STRUCT_SIZE)
    return make_error(PJRT_Error_Code_INVALID_ARGUMENT,
                      "short get executable args");
  args->executable = (PJRT_Executable*)&executable_state;
  if (mode == 46)
    return make_error(PJRT_Error_Code_INTERNAL, "get executable failed");
  if (mode == 47) args->executable = NULL;
  executable_state.live = 1;
  return NULL;
}

static PJRT_Error* fixture_executable_destroy(
    PJRT_Executable_Destroy_Args* args) {
  ++executable_destroy_calls;
  if (args == NULL || args->struct_size < PJRT_Executable_Destroy_Args_STRUCT_SIZE)
    return make_error(PJRT_Error_Code_INVALID_ARGUMENT,
                      "short executable destroy args");
  executable_state.live = 0;
  if (mode == 50)
    return make_error(PJRT_Error_Code_INTERNAL, "executable destroy failed");
  return NULL;
}

static PJRT_Error* fixture_executable_num_replicas(
    PJRT_Executable_NumReplicas_Args* args) {
  ++executable_metadata_calls;
  if (args == NULL ||
      args->struct_size < PJRT_Executable_NumReplicas_Args_STRUCT_SIZE)
    return make_error(PJRT_Error_Code_INVALID_ARGUMENT,
                      "short executable replicas args");
  args->num_replicas = 2;
  if (mode == 51)
    return make_error(PJRT_Error_Code_INTERNAL, "executable replicas failed");
  return NULL;
}

static PJRT_Error* fixture_executable_num_partitions(
    PJRT_Executable_NumPartitions_Args* args) {
  ++executable_metadata_calls;
  if (args == NULL ||
      args->struct_size < PJRT_Executable_NumPartitions_Args_STRUCT_SIZE)
    return make_error(PJRT_Error_Code_INVALID_ARGUMENT,
                      "short executable partitions args");
  args->num_partitions = 3;
  if (mode == 52)
    return make_error(PJRT_Error_Code_INTERNAL, "executable partitions failed");
  return NULL;
}

static PJRT_Error* fixture_executable_num_outputs(
    PJRT_Executable_NumOutputs_Args* args) {
  ++executable_metadata_calls;
  if (args == NULL ||
      args->struct_size < PJRT_Executable_NumOutputs_Args_STRUCT_SIZE)
    return make_error(PJRT_Error_Code_INVALID_ARGUMENT,
                      "short executable outputs args");
  args->num_outputs = mode == 54 ? 0 : mode == 55 ? 2 : 4;
  execute_output_count = args->num_outputs;
  if (mode == 53)
    return make_error(PJRT_Error_Code_INTERNAL, "executable outputs failed");
  return NULL;
}

static void fixture_serialized_executable_deleter(
    PJRT_SerializedExecutable* executable) {
  ++serialized_deleter_calls;
  if (executable != NULL) executable->live = 0;
}

static PJRT_Error* fixture_executable_serialize(
    PJRT_Executable_Serialize_Args* args) {
  ++executable_metadata_calls;
  if (args == NULL ||
      args->struct_size < PJRT_Executable_Serialize_Args_STRUCT_SIZE)
    return make_error(PJRT_Error_Code_INVALID_ARGUMENT,
                      "short executable serialize args");
  serialized_state.live = 1;
  args->serialized_bytes = serialized_bytes;
  args->serialized_bytes_size = sizeof(serialized_bytes);
  args->serialized_executable = &serialized_state;
  args->serialized_executable_deleter = fixture_serialized_executable_deleter;
  if (mode == 70)
    return make_error(PJRT_Error_Code_INTERNAL, "executable serialize failed");
  if (mode == 71) args->serialized_bytes = NULL;
  if (mode == 76) {
    args->serialized_bytes = NULL;
    args->serialized_bytes_size = 0;
  }
  if (mode == 72) args->serialized_executable = NULL;
  if (mode == 73) args->serialized_executable_deleter = NULL;
  return NULL;
}

static PJRT_Error* fixture_executable_deserialize_and_load(
    PJRT_Executable_DeserializeAndLoad_Args* args) {
  ++deserialize_calls;
  if (args == NULL ||
      args->struct_size < PJRT_Executable_DeserializeAndLoad_Args_STRUCT_SIZE)
    return make_error(PJRT_Error_Code_INVALID_ARGUMENT,
                      "short executable deserialize args");
  deserialize_input_seen = args->serialized_executable_size == sizeof(serialized_bytes) &&
                           args->serialized_executable != NULL &&
                           memcmp(args->serialized_executable, serialized_bytes,
                                  sizeof(serialized_bytes)) == 0;
  deserialize_options_seen = args->overridden_serialized_compile_options_size == 3 &&
                             args->overridden_serialized_compile_options != NULL &&
                             memcmp(args->overridden_serialized_compile_options, "opt", 3) == 0;
  deserialize_empty_options_nonnull =
      args->overridden_serialized_compile_options_size == 0 &&
      args->overridden_serialized_compile_options != NULL;
  args->loaded_executable = (PJRT_LoadedExecutable*)&loaded_state;
  if (mode == 74)
    return make_error(PJRT_Error_Code_INTERNAL, "executable deserialize failed");
  if (mode == 75) args->loaded_executable = NULL;
  return NULL;
}

static PJRT_Error* fixture_executable_output_element_types(
    PJRT_Executable_OutputElementTypes_Args* args) {
  ++executable_metadata_calls;
  if (args == NULL ||
      args->struct_size < PJRT_Executable_OutputElementTypes_Args_STRUCT_SIZE)
    return make_error(PJRT_Error_Code_INVALID_ARGUMENT,
                      "short executable output types args");
  args->output_types = executable_output_types;
  args->num_output_types = 2;
  if (mode == 56)
    return make_error(PJRT_Error_Code_INTERNAL, "executable output types failed");
  if (mode == 57) args->output_types = NULL;
  if (mode == 58) executable_output_types[0] = (PJRT_Buffer_Type)99;
  if (mode == 63) {
    args->output_types = NULL;
    args->num_output_types = 0;
  }
  if (mode == 64)
    args->output_types = (PJRT_Buffer_Type*)((const char*)executable_output_types + 1);
  if (mode == 65) args->num_output_types = SIZE_MAX;
  return NULL;
}

static PJRT_Error* fixture_executable_output_dimensions(
    PJRT_Executable_OutputDimensions_Args* args) {
  ++executable_metadata_calls;
  if (args == NULL ||
      args->struct_size < PJRT_Executable_OutputDimensions_Args_STRUCT_SIZE)
    return make_error(PJRT_Error_Code_INVALID_ARGUMENT,
                      "short executable output dimensions args");
  args->num_outputs = 2;
  args->dims = executable_output_dims;
  args->dim_sizes = executable_output_dim_sizes;
  if (mode == 59)
    return make_error(PJRT_Error_Code_INTERNAL,
                      "executable output dimensions failed");
  if (mode == 60) args->dim_sizes = NULL;
  if (mode == 61) args->dims = NULL;
  if (mode == 62) {
    args->num_outputs = 1;
    args->dims = executable_negative_output_dims;
    args->dim_sizes = executable_negative_output_dim_sizes;
  }
  if (mode == 66) {
    args->num_outputs = 0;
    args->dims = NULL;
    args->dim_sizes = NULL;
  }
  if (mode == 67)
    args->dim_sizes = (const size_t*)((const char*)executable_output_dim_sizes + 1);
  if (mode == 68) args->num_outputs = SIZE_MAX;
  if (mode == 69)
    args->dims = (const int64_t*)((const char*)executable_output_dims + 1);
  return NULL;
}

static PJRT_Error* fixture_client_compile(PJRT_Client_Compile_Args* args) {
  ++compile_calls;
  if (args == NULL || args->struct_size < PJRT_Client_Compile_Args_STRUCT_SIZE)
    return make_error(PJRT_Error_Code_INVALID_ARGUMENT, "short compile args");
  last_compile_program = args->program;
  last_compile_options = args->compile_options;
  last_compile_options_size = args->compile_options_size;
  if (mode == 40) {
    args->executable = (PJRT_LoadedExecutable*)(uintptr_t)1;
    return make_error(PJRT_Error_Code_INTERNAL, "compile failed");
  }
  if (mode == 41) {
    args->executable = NULL;
    return NULL;
  }
  loaded_state.live = 1;
  args->executable = (PJRT_LoadedExecutable*)&loaded_state;
  return NULL;
}

static PJRT_Error* fixture_loaded_executable_execute(
    PJRT_LoadedExecutable_Execute_Args* args) {
  ++execute_calls;
  if (args == NULL || args->struct_size < PJRT_LoadedExecutable_Execute_Args_STRUCT_SIZE)
    return make_error(PJRT_Error_Code_INVALID_ARGUMENT, "short execute args");
  last_execute_num_devices = args->num_devices;
  last_execute_num_args = args->num_args;
  last_execute_options = args->options;
  last_execute_argument_lists = args->argument_lists;
  last_execute_device = args->execute_device;
  if (mode == 43) {
    args->output_lists[0][0] = (PJRT_Buffer*)&execute_buffers[0];
    return make_error(PJRT_Error_Code_INTERNAL, "execute failed");
  }
  for (size_t device = 0; device < args->num_devices; ++device) {
    for (size_t output = 0; output < execute_output_count; ++output) {
      size_t index = device * execute_output_count + output;
      args->output_lists[device][output] = (PJRT_Buffer*)&execute_buffers[index];
      execute_buffers[index].live = 1;
      execute_buffers[index].id = (int)index;
    }
    if (args->device_complete_events != NULL) {
      args->device_complete_events[device] = (PJRT_Event*)&execute_events[device];
      execute_events[device].live = 1;
      execute_events[device].ready = 1;
    }
  }
  if (mode == 44 && execute_output_count > 1) args->output_lists[0][1] = NULL;
  if (mode == 45 && args->device_complete_events != NULL)
    args->device_complete_events[0] = NULL;
  return NULL;
}

static PJRT_Error* fixture_loaded_executable_addressable_devices(
    PJRT_LoadedExecutable_AddressableDevices_Args* args) {
  if (args == NULL ||
      args->struct_size < PJRT_LoadedExecutable_AddressableDevices_Args_STRUCT_SIZE)
    return make_error(PJRT_Error_Code_INVALID_ARGUMENT, "short loaded addressable args");
  args->addressable_devices = addressable_devices;
  args->num_addressable_devices = 2;
  if (mode == 76) args->addressable_devices = NULL;
  if (mode == 77)
    args->addressable_devices =
        (PJRT_Device* const*)(((const char*)addressable_devices) + 1);
  if (mode == 78) {
    args->addressable_devices =
        (PJRT_Device* const*)(UINTPTR_MAX - (sizeof(void*) - 1));
    args->num_addressable_devices = 2;
  }
  if (mode == 80) args->addressable_devices = null_addressable_devices;
  if (mode == 79) args->num_addressable_devices = 0;
  if (mode == 26)
    return make_error(PJRT_Error_Code_INTERNAL, "loaded addressable devices failed");
  return NULL;
}

static PJRT_Api api = {
    .struct_size = PJRT_Api_STRUCT_SIZE,
    .pjrt_api_version = {
        .struct_size = PJRT_Api_Version_STRUCT_SIZE,
        .major_version = PJRT_API_MAJOR,
        .minor_version = PJRT_API_MINOR,
    },
    .PJRT_Error_Destroy = fixture_error_destroy,
    .PJRT_Error_Message = fixture_error_message,
    .PJRT_Error_GetCode = fixture_error_code,
    .PJRT_Event_Destroy = fixture_event_destroy,
    .PJRT_Event_IsReady = fixture_event_is_ready,
    .PJRT_Event_Error = fixture_event_error,
    .PJRT_Event_Await = fixture_event_await,
    .PJRT_Client_Create = fixture_client_create,
    .PJRT_Client_Destroy = fixture_client_destroy,
    .PJRT_Client_PlatformName = fixture_client_platform_name,
    .PJRT_Client_ProcessIndex = fixture_client_process_index,
    .PJRT_Client_PlatformVersion = fixture_client_platform_version,
    .PJRT_Client_Devices = fixture_client_devices,
    .PJRT_Client_AddressableDevices = fixture_client_addressable_devices,
    .PJRT_Client_LookupDevice = fixture_client_lookup_device,
    .PJRT_Client_LookupAddressableDevice = fixture_client_lookup_addressable_device,
    .PJRT_Client_Compile = fixture_client_compile,
    .PJRT_DeviceDescription_Id = fixture_description_id,
    .PJRT_DeviceDescription_ProcessIndex = fixture_description_process_index,
    .PJRT_DeviceDescription_Kind = fixture_description_kind,
    .PJRT_DeviceDescription_DebugString = fixture_description_debug,
    .PJRT_DeviceDescription_ToString = fixture_description_to_string,
    .PJRT_Device_GetDescription = fixture_device_description,
    .PJRT_Device_IsAddressable = fixture_device_is_addressable,
    .PJRT_Device_LocalHardwareId = fixture_device_local_hardware_id,
    .PJRT_Device_AddressableMemories = fixture_device_addressable_memories,
    .PJRT_Device_DefaultMemory = fixture_device_default_memory,
    .PJRT_Memory_Id = fixture_memory_id,
    .PJRT_Memory_Kind = fixture_memory_kind,
    .PJRT_Memory_DebugString = fixture_memory_debug_string,
    .PJRT_Memory_ToString = fixture_memory_to_string,
    .PJRT_Memory_AddressableByDevices = fixture_memory_addressable_by_devices,
    .PJRT_Executable_Destroy = fixture_executable_destroy,
    .PJRT_Executable_NumReplicas = fixture_executable_num_replicas,
    .PJRT_Executable_NumPartitions = fixture_executable_num_partitions,
    .PJRT_Executable_NumOutputs = fixture_executable_num_outputs,
    .PJRT_Executable_Serialize = fixture_executable_serialize,
    .PJRT_Executable_DeserializeAndLoad = fixture_executable_deserialize_and_load,
    .PJRT_Executable_OutputElementTypes = fixture_executable_output_element_types,
    .PJRT_Executable_OutputDimensions = fixture_executable_output_dimensions,
    .PJRT_LoadedExecutable_Destroy = fixture_loaded_executable_destroy,
    .PJRT_LoadedExecutable_GetExecutable = fixture_loaded_executable_get_executable,
    .PJRT_LoadedExecutable_AddressableDevices =
        fixture_loaded_executable_addressable_devices,
    .PJRT_LoadedExecutable_Execute = fixture_loaded_executable_execute,
    .PJRT_Buffer_Destroy = fixture_buffer_destroy,
    .PJRT_Buffer_ElementType = fixture_buffer_element_type,
    .PJRT_Buffer_Dimensions = fixture_buffer_dimensions,
    .PJRT_Buffer_OnDeviceSizeInBytes = fixture_buffer_size,
    .PJRT_Buffer_Delete = fixture_buffer_delete,
    .PJRT_Buffer_IsDeleted = fixture_buffer_is_deleted,
};

EXPORT const PJRT_Api* GetPjrtApi(void) {
  api.struct_size = table_size;
  return &api;
}
EXPORT void pjrt_client_fixture_reset(void) {
  mode = 0;
  create_calls = 0;
  error_destroy_calls = 0;
  client_destroy_calls = 0;
  callback_calls = 0;
  value_deleter_calls = 0;
  get_error_calls = 0;
  get_deleter_seen = 0;
  try_get_error_calls = 0;
  try_get_deleter_seen = 0;
  put_error_calls = 0;
  callback_error_calls = 0;
  options_seen = 0;
  zero_options_pointer_ok = 0;
  lease_probe_calls = 0;
  compile_calls = 0;
  loaded_destroy_calls = 0;
  loaded_get_executable_calls = 0;
  executable_destroy_calls = 0;
  executable_metadata_calls = 0;
  serialized_deleter_calls = 0;
  deserialize_calls = 0;
  deserialize_input_seen = 0;
  deserialize_options_seen = 0;
  deserialize_empty_options_nonnull = 0;
  executable_output_types[0] = PJRT_Buffer_Type_S32;
  execute_calls = 0;
  buffer_destroy_calls = 0;
  event_destroy_calls = 0;
  last_execute_num_devices = 0;
  last_execute_num_args = 0;
  execute_output_count = 2;
  last_execute_options = NULL;
  last_execute_argument_lists = NULL;
  last_execute_device = NULL;
  loaded_state.live = 0;
  executable_state.live = 0;
  executable_state.num_replicas = 2;
  executable_state.num_partitions = 3;
  executable_state.num_outputs = 4;
  memset(execute_buffers, 0, sizeof(execute_buffers));
  memset(execute_events, 0, sizeof(execute_events));
  last_compile_program = NULL;
  last_compile_options = NULL;
  last_compile_options_size = 0;
  table_size = PJRT_Api_STRUCT_SIZE;
  callback_error_fn = callback_error;
  api.PJRT_Client_Create = fixture_client_create;
  api.PJRT_Client_Destroy = fixture_client_destroy;
  api.PJRT_Client_PlatformName = fixture_client_platform_name;
  api.PJRT_Client_ProcessIndex = fixture_client_process_index;
  api.PJRT_Client_PlatformVersion = fixture_client_platform_version;
  api.PJRT_Client_Devices = fixture_client_devices;
  api.PJRT_Client_AddressableDevices = fixture_client_addressable_devices;
  api.PJRT_Client_LookupDevice = fixture_client_lookup_device;
  api.PJRT_Client_LookupAddressableDevice = fixture_client_lookup_addressable_device;
  api.PJRT_Client_Compile = fixture_client_compile;
  api.PJRT_Executable_Destroy = fixture_executable_destroy;
  api.PJRT_Executable_NumReplicas = fixture_executable_num_replicas;
  api.PJRT_Executable_NumPartitions = fixture_executable_num_partitions;
  api.PJRT_Executable_NumOutputs = fixture_executable_num_outputs;
  api.PJRT_Event_Destroy = fixture_event_destroy;
  api.PJRT_Event_IsReady = fixture_event_is_ready;
  api.PJRT_Event_Error = fixture_event_error;
  api.PJRT_Event_Await = fixture_event_await;
  api.PJRT_DeviceDescription_Id = fixture_description_id;
  api.PJRT_DeviceDescription_ProcessIndex = fixture_description_process_index;
  api.PJRT_DeviceDescription_Kind = fixture_description_kind;
  api.PJRT_DeviceDescription_DebugString = fixture_description_debug;
  api.PJRT_DeviceDescription_ToString = fixture_description_to_string;
  api.PJRT_Device_GetDescription = fixture_device_description;
  api.PJRT_Device_IsAddressable = fixture_device_is_addressable;
  api.PJRT_Device_LocalHardwareId = fixture_device_local_hardware_id;
  api.PJRT_Device_AddressableMemories = fixture_device_addressable_memories;
  api.PJRT_Device_DefaultMemory = fixture_device_default_memory;
  api.PJRT_Memory_Id = fixture_memory_id;
  api.PJRT_Memory_Kind = fixture_memory_kind;
  api.PJRT_Memory_DebugString = fixture_memory_debug_string;
  api.PJRT_Memory_ToString = fixture_memory_to_string;
  api.PJRT_Memory_AddressableByDevices = fixture_memory_addressable_by_devices;
  api.PJRT_LoadedExecutable_Destroy = fixture_loaded_executable_destroy;
  api.PJRT_LoadedExecutable_GetExecutable = fixture_loaded_executable_get_executable;
  api.PJRT_LoadedExecutable_AddressableDevices =
      fixture_loaded_executable_addressable_devices;
  api.PJRT_LoadedExecutable_Execute = fixture_loaded_executable_execute;
  api.PJRT_Buffer_Destroy = fixture_buffer_destroy;
  api.PJRT_Buffer_ElementType = fixture_buffer_element_type;
  api.PJRT_Buffer_Dimensions = fixture_buffer_dimensions;
  api.PJRT_Buffer_OnDeviceSizeInBytes = fixture_buffer_size;
  api.PJRT_Buffer_Delete = fixture_buffer_delete;
  api.PJRT_Buffer_IsDeleted = fixture_buffer_is_deleted;
  all_devices[0] = (PJRT_Device*)&devices[0];
  all_devices[1] = (PJRT_Device*)&devices[1];
  all_devices[2] = (PJRT_Device*)&devices[2];
}
EXPORT void pjrt_client_fixture_set_mode(int value) {
  mode = value;
  callback_error_fn = value == 11 ? NULL : callback_error;
}
EXPORT void pjrt_client_fixture_set_table_size(size_t value) { table_size = value; }
EXPORT void pjrt_client_fixture_set_null_create(int enabled) {
  api.PJRT_Client_Create = enabled ? NULL : fixture_client_create;
}
EXPORT void pjrt_client_fixture_set_null_destroy(int enabled) {
  api.PJRT_Client_Destroy = enabled ? NULL : fixture_client_destroy;
}
EXPORT void pjrt_client_fixture_set_null_compile(int enabled) {
  api.PJRT_Client_Compile = enabled ? NULL : fixture_client_compile;
}
EXPORT void pjrt_client_fixture_set_null_loaded_destroy(int enabled) {
  api.PJRT_LoadedExecutable_Destroy =
      enabled ? NULL : fixture_loaded_executable_destroy;
}
EXPORT void pjrt_client_fixture_set_null_loaded_get_executable(int enabled) {
  api.PJRT_LoadedExecutable_GetExecutable =
      enabled ? NULL : fixture_loaded_executable_get_executable;
}
EXPORT void pjrt_client_fixture_set_null_loaded_addressable_devices(int enabled) {
  api.PJRT_LoadedExecutable_AddressableDevices =
      enabled ? NULL : fixture_loaded_executable_addressable_devices;
}
EXPORT void pjrt_client_fixture_set_null_executable_destroy(int enabled) {
  api.PJRT_Executable_Destroy = enabled ? NULL : fixture_executable_destroy;
}
EXPORT void pjrt_client_fixture_set_null_executable_metadata(int enabled) {
  api.PJRT_Executable_NumReplicas =
      enabled ? NULL : fixture_executable_num_replicas;
  api.PJRT_Executable_NumPartitions =
      enabled ? NULL : fixture_executable_num_partitions;
  api.PJRT_Executable_NumOutputs = enabled ? NULL : fixture_executable_num_outputs;
}
EXPORT void pjrt_client_fixture_set_null_execute(int enabled) {
  api.PJRT_LoadedExecutable_Execute =
      enabled ? NULL : fixture_loaded_executable_execute;
}
EXPORT void pjrt_client_fixture_set_null_buffer_destroy(int enabled) {
  api.PJRT_Buffer_Destroy = enabled ? NULL : fixture_buffer_destroy;
}
EXPORT void pjrt_client_fixture_set_null_event_destroy(int enabled) {
  api.PJRT_Event_Destroy = enabled ? NULL : fixture_event_destroy;
}
EXPORT int pjrt_client_fixture_create_calls(void) { return create_calls; }
EXPORT int pjrt_client_fixture_error_destroy_calls(void) { return error_destroy_calls; }
EXPORT int pjrt_client_fixture_client_destroy_calls(void) { return client_destroy_calls; }
EXPORT int pjrt_client_fixture_compile_calls(void) { return compile_calls; }
EXPORT int pjrt_client_fixture_loaded_destroy_calls(void) {
  return loaded_destroy_calls;
}
EXPORT int pjrt_client_fixture_loaded_get_executable_calls(void) {
  return loaded_get_executable_calls;
}
EXPORT int pjrt_client_fixture_executable_destroy_calls(void) {
  return executable_destroy_calls;
}
EXPORT int pjrt_client_fixture_executable_metadata_calls(void) {
  return executable_metadata_calls;
}
EXPORT int pjrt_client_fixture_serialized_deleter_calls(void) {
  return serialized_deleter_calls;
}
EXPORT int pjrt_client_fixture_deserialize_calls(void) { return deserialize_calls; }
EXPORT int pjrt_client_fixture_deserialize_input_seen(void) {
  return deserialize_input_seen;
}
EXPORT int pjrt_client_fixture_deserialize_options_seen(void) {
  return deserialize_options_seen;
}
EXPORT int pjrt_client_fixture_deserialize_empty_options_nonnull(void) {
  return deserialize_empty_options_nonnull;
}
EXPORT int pjrt_client_fixture_execute_calls(void) { return execute_calls; }
EXPORT int pjrt_client_fixture_buffer_destroy_calls(void) {
  return buffer_destroy_calls;
}
EXPORT int pjrt_client_fixture_event_destroy_calls(void) {
  return event_destroy_calls;
}
EXPORT size_t pjrt_client_fixture_last_execute_num_devices(void) {
  return last_execute_num_devices;
}
EXPORT size_t pjrt_client_fixture_last_execute_num_args(void) {
  return last_execute_num_args;
}
EXPORT const PJRT_ExecuteOptions* pjrt_client_fixture_last_execute_options(void) {
  return last_execute_options;
}
EXPORT PJRT_Buffer* const* const* pjrt_client_fixture_last_execute_argument_lists(void) {
  return last_execute_argument_lists;
}
EXPORT PJRT_Device* pjrt_client_fixture_last_execute_device(void) {
  return last_execute_device;
}
EXPORT const PJRT_Program* pjrt_client_fixture_last_compile_program(void) {
  return last_compile_program;
}
EXPORT const char* pjrt_client_fixture_last_compile_options(void) {
  return last_compile_options;
}
EXPORT size_t pjrt_client_fixture_last_compile_options_size(void) {
  return last_compile_options_size;
}
EXPORT int pjrt_client_fixture_callback_calls(void) { return callback_calls; }
EXPORT int pjrt_client_fixture_value_deleter_calls(void) { return value_deleter_calls; }
EXPORT int pjrt_client_fixture_get_error_calls(void) { return get_error_calls; }
EXPORT int pjrt_client_fixture_get_deleter_seen(void) { return get_deleter_seen; }
EXPORT int pjrt_client_fixture_try_get_error_calls(void) { return try_get_error_calls; }
EXPORT int pjrt_client_fixture_try_get_deleter_seen(void) {
  return try_get_deleter_seen;
}
EXPORT int pjrt_client_fixture_put_error_calls(void) { return put_error_calls; }
EXPORT int pjrt_client_fixture_callback_error_calls(void) { return callback_error_calls; }
EXPORT int pjrt_client_fixture_options_seen(void) { return options_seen; }
EXPORT int pjrt_client_fixture_zero_options_pointer_ok(void) {
  return zero_options_pointer_ok;
}
EXPORT int pjrt_client_fixture_lease_probe(void) {
  ++lease_probe_calls;
  return lease_probe_calls;
}
EXPORT size_t pjrt_client_fixture_create_slot_offset(void) {
  return offsetof(PJRT_Api, PJRT_Client_Create);
}
EXPORT size_t pjrt_client_fixture_destroy_slot_offset(void) {
  return offsetof(PJRT_Api, PJRT_Client_Destroy);
}
EXPORT size_t pjrt_client_fixture_platform_name_slot_offset(void) { return offsetof(PJRT_Api, PJRT_Client_PlatformName); }
EXPORT size_t pjrt_client_fixture_process_index_slot_offset(void) { return offsetof(PJRT_Api, PJRT_Client_ProcessIndex); }
EXPORT size_t pjrt_client_fixture_platform_version_slot_offset(void) { return offsetof(PJRT_Api, PJRT_Client_PlatformVersion); }
EXPORT size_t pjrt_client_fixture_devices_slot_offset(void) { return offsetof(PJRT_Api, PJRT_Client_Devices); }
EXPORT size_t pjrt_client_fixture_addressable_devices_slot_offset(void) { return offsetof(PJRT_Api, PJRT_Client_AddressableDevices); }
EXPORT size_t pjrt_client_fixture_lookup_device_slot_offset(void) { return offsetof(PJRT_Api, PJRT_Client_LookupDevice); }
EXPORT size_t pjrt_client_fixture_lookup_addressable_device_slot_offset(void) { return offsetof(PJRT_Api, PJRT_Client_LookupAddressableDevice); }
EXPORT size_t pjrt_client_fixture_addressable_memories_slot_offset(void) { return offsetof(PJRT_Api, PJRT_Client_AddressableMemories); }
EXPORT size_t pjrt_client_fixture_compile_slot_offset(void) { return offsetof(PJRT_Api, PJRT_Client_Compile); }
EXPORT size_t pjrt_client_fixture_loaded_destroy_slot_offset(void) {
  return offsetof(PJRT_Api, PJRT_LoadedExecutable_Destroy);
}
EXPORT size_t pjrt_client_fixture_loaded_get_executable_slot_offset(void) {
  return offsetof(PJRT_Api, PJRT_LoadedExecutable_GetExecutable);
}
EXPORT size_t pjrt_client_fixture_loaded_addressable_devices_slot_offset(void) {
  return offsetof(PJRT_Api, PJRT_LoadedExecutable_AddressableDevices);
}
EXPORT size_t pjrt_client_fixture_executable_destroy_slot_offset(void) {
  return offsetof(PJRT_Api, PJRT_Executable_Destroy);
}
EXPORT size_t pjrt_client_fixture_executable_num_replicas_slot_offset(void) {
  return offsetof(PJRT_Api, PJRT_Executable_NumReplicas);
}
EXPORT size_t pjrt_client_fixture_executable_num_partitions_slot_offset(void) {
  return offsetof(PJRT_Api, PJRT_Executable_NumPartitions);
}
EXPORT size_t pjrt_client_fixture_executable_num_outputs_slot_offset(void) {
  return offsetof(PJRT_Api, PJRT_Executable_NumOutputs);
}
EXPORT size_t pjrt_client_fixture_executable_output_element_types_slot_offset(void) {
  return offsetof(PJRT_Api, PJRT_Executable_OutputElementTypes);
}
EXPORT size_t pjrt_client_fixture_executable_output_dimensions_slot_offset(void) {
  return offsetof(PJRT_Api, PJRT_Executable_OutputDimensions);
}
EXPORT size_t pjrt_client_fixture_executable_serialize_slot_offset(void) {
  return offsetof(PJRT_Api, PJRT_Executable_Serialize);
}
EXPORT size_t pjrt_client_fixture_executable_deserialize_and_load_slot_offset(void) {
  return offsetof(PJRT_Api, PJRT_Executable_DeserializeAndLoad);
}
EXPORT size_t pjrt_client_fixture_execute_slot_offset(void) {
  return offsetof(PJRT_Api, PJRT_LoadedExecutable_Execute);
}
EXPORT size_t pjrt_client_fixture_default_device_assignment_slot_offset(void) { return offsetof(PJRT_Api, PJRT_Client_DefaultDeviceAssignment); }
EXPORT size_t pjrt_client_fixture_buffer_from_host_buffer_slot_offset(void) { return offsetof(PJRT_Api, PJRT_Client_BufferFromHostBuffer); }
EXPORT size_t pjrt_client_fixture_description_id_slot_offset(void) { return offsetof(PJRT_Api, PJRT_DeviceDescription_Id); }
EXPORT size_t pjrt_client_fixture_description_process_index_slot_offset(void) { return offsetof(PJRT_Api, PJRT_DeviceDescription_ProcessIndex); }
EXPORT size_t pjrt_client_fixture_description_kind_slot_offset(void) { return offsetof(PJRT_Api, PJRT_DeviceDescription_Kind); }
EXPORT size_t pjrt_client_fixture_description_debug_string_slot_offset(void) { return offsetof(PJRT_Api, PJRT_DeviceDescription_DebugString); }
EXPORT size_t pjrt_client_fixture_description_to_string_slot_offset(void) { return offsetof(PJRT_Api, PJRT_DeviceDescription_ToString); }
EXPORT size_t pjrt_client_fixture_device_get_description_slot_offset(void) { return offsetof(PJRT_Api, PJRT_Device_GetDescription); }
EXPORT size_t pjrt_client_fixture_device_is_addressable_slot_offset(void) { return offsetof(PJRT_Api, PJRT_Device_IsAddressable); }
EXPORT size_t pjrt_client_fixture_device_local_hardware_id_slot_offset(void) { return offsetof(PJRT_Api, PJRT_Device_LocalHardwareId); }
EXPORT size_t pjrt_client_fixture_device_addressable_memories_slot_offset(void) { return offsetof(PJRT_Api, PJRT_Device_AddressableMemories); }
EXPORT size_t pjrt_client_fixture_device_default_memory_slot_offset(void) { return offsetof(PJRT_Api, PJRT_Device_DefaultMemory); }
EXPORT size_t pjrt_client_fixture_memory_id_slot_offset(void) { return offsetof(PJRT_Api, PJRT_Memory_Id); }
EXPORT size_t pjrt_client_fixture_memory_kind_slot_offset(void) { return offsetof(PJRT_Api, PJRT_Memory_Kind); }
EXPORT size_t pjrt_client_fixture_memory_debug_string_slot_offset(void) { return offsetof(PJRT_Api, PJRT_Memory_DebugString); }
EXPORT size_t pjrt_client_fixture_memory_to_string_slot_offset(void) { return offsetof(PJRT_Api, PJRT_Memory_ToString); }
EXPORT size_t pjrt_client_fixture_memory_addressable_by_devices_slot_offset(void) { return offsetof(PJRT_Api, PJRT_Memory_AddressableByDevices); }
EXPORT size_t pjrt_client_fixture_api_end(void) {
  return PJRT_STRUCT_SIZE(PJRT_Api, PJRT_Device_LocalHardwareId);
}
EXPORT size_t pjrt_client_fixture_create_args_size(void) {
  return PJRT_Client_Create_Args_STRUCT_SIZE;
}
EXPORT size_t pjrt_client_fixture_destroy_args_size(void) {
  return PJRT_Client_Destroy_Args_STRUCT_SIZE;
}
EXPORT size_t pjrt_client_fixture_platform_name_args_size(void) { return PJRT_Client_PlatformName_Args_STRUCT_SIZE; }
EXPORT size_t pjrt_client_fixture_process_index_args_size(void) { return PJRT_Client_ProcessIndex_Args_STRUCT_SIZE; }
EXPORT size_t pjrt_client_fixture_platform_version_args_size(void) { return PJRT_Client_PlatformVersion_Args_STRUCT_SIZE; }
EXPORT size_t pjrt_client_fixture_devices_args_size(void) { return PJRT_Client_Devices_Args_STRUCT_SIZE; }
EXPORT size_t pjrt_client_fixture_addressable_devices_args_size(void) { return PJRT_Client_AddressableDevices_Args_STRUCT_SIZE; }
EXPORT size_t pjrt_client_fixture_lookup_device_args_size(void) { return PJRT_Client_LookupDevice_Args_STRUCT_SIZE; }
EXPORT size_t pjrt_client_fixture_lookup_addressable_device_args_size(void) { return PJRT_Client_LookupAddressableDevice_Args_STRUCT_SIZE; }
EXPORT size_t pjrt_client_fixture_description_id_args_size(void) { return PJRT_DeviceDescription_Id_Args_STRUCT_SIZE; }
EXPORT size_t pjrt_client_fixture_description_process_index_args_size(void) { return PJRT_DeviceDescription_ProcessIndex_Args_STRUCT_SIZE; }
EXPORT size_t pjrt_client_fixture_description_kind_args_size(void) { return PJRT_DeviceDescription_Kind_Args_STRUCT_SIZE; }
EXPORT size_t pjrt_client_fixture_description_debug_string_args_size(void) { return PJRT_DeviceDescription_DebugString_Args_STRUCT_SIZE; }
EXPORT size_t pjrt_client_fixture_description_to_string_args_size(void) { return PJRT_DeviceDescription_ToString_Args_STRUCT_SIZE; }
EXPORT size_t pjrt_client_fixture_device_get_description_args_size(void) { return PJRT_Device_GetDescription_Args_STRUCT_SIZE; }
EXPORT size_t pjrt_client_fixture_device_is_addressable_args_size(void) { return PJRT_Device_IsAddressable_Args_STRUCT_SIZE; }
EXPORT size_t pjrt_client_fixture_device_local_hardware_id_args_size(void) { return PJRT_Device_LocalHardwareId_Args_STRUCT_SIZE; }
EXPORT size_t pjrt_client_fixture_program_size(void) {
  return PJRT_Program_STRUCT_SIZE;
}
EXPORT size_t pjrt_client_fixture_compile_args_size(void) {
  return PJRT_Client_Compile_Args_STRUCT_SIZE;
}
EXPORT size_t pjrt_client_fixture_loaded_destroy_args_size(void) {
  return PJRT_LoadedExecutable_Destroy_Args_STRUCT_SIZE;
}
EXPORT size_t pjrt_client_fixture_loaded_get_executable_args_size(void) {
  return PJRT_LoadedExecutable_GetExecutable_Args_STRUCT_SIZE;
}
EXPORT size_t pjrt_client_fixture_executable_destroy_args_size(void) {
  return PJRT_Executable_Destroy_Args_STRUCT_SIZE;
}
EXPORT size_t pjrt_client_fixture_executable_num_replicas_args_size(void) {
  return PJRT_Executable_NumReplicas_Args_STRUCT_SIZE;
}
EXPORT size_t pjrt_client_fixture_executable_num_partitions_args_size(void) {
  return PJRT_Executable_NumPartitions_Args_STRUCT_SIZE;
}
EXPORT size_t pjrt_client_fixture_executable_num_outputs_args_size(void) {
  return PJRT_Executable_NumOutputs_Args_STRUCT_SIZE;
}
EXPORT size_t pjrt_client_fixture_executable_output_element_types_args_size(void) {
  return PJRT_Executable_OutputElementTypes_Args_STRUCT_SIZE;
}
EXPORT size_t pjrt_client_fixture_executable_output_dimensions_args_size(void) {
  return PJRT_Executable_OutputDimensions_Args_STRUCT_SIZE;
}
EXPORT size_t pjrt_client_fixture_executable_serialize_args_size(void) {
  return PJRT_Executable_Serialize_Args_STRUCT_SIZE;
}
EXPORT size_t pjrt_client_fixture_executable_deserialize_and_load_args_size(void) {
  return PJRT_Executable_DeserializeAndLoad_Args_STRUCT_SIZE;
}
EXPORT size_t pjrt_client_fixture_execute_options_size(void) {
  return PJRT_ExecuteOptions_STRUCT_SIZE;
}
EXPORT size_t pjrt_client_fixture_execute_args_size(void) {
  return PJRT_LoadedExecutable_Execute_Args_STRUCT_SIZE;
}
EXPORT size_t pjrt_client_fixture_loaded_addressable_devices_args_size(void) {
  return PJRT_LoadedExecutable_AddressableDevices_Args_STRUCT_SIZE;
}
EXPORT size_t pjrt_client_fixture_api_sizeof(void) { return sizeof(PJRT_Api); }
EXPORT size_t pjrt_client_fixture_api_alignof(void) { return _Alignof(PJRT_Api); }
#define EXPORT_LAYOUT(name, type) \
  EXPORT size_t pjrt_client_fixture_##name##_sizeof(void) { return sizeof(type); } \
  EXPORT size_t pjrt_client_fixture_##name##_alignof(void) { return _Alignof(type); }
#define EXPORT_OFFSET(name, type, field) \
  EXPORT size_t pjrt_client_fixture_##name##_##field##_offset(void) { return offsetof(type, field); }
EXPORT_LAYOUT(platform_name_args, PJRT_Client_PlatformName_Args)
EXPORT_LAYOUT(process_index_args, PJRT_Client_ProcessIndex_Args)
EXPORT_LAYOUT(platform_version_args, PJRT_Client_PlatformVersion_Args)
EXPORT_LAYOUT(devices_args, PJRT_Client_Devices_Args)
EXPORT_LAYOUT(addressable_devices_args, PJRT_Client_AddressableDevices_Args)
EXPORT_LAYOUT(lookup_device_args, PJRT_Client_LookupDevice_Args)
EXPORT_LAYOUT(lookup_addressable_device_args, PJRT_Client_LookupAddressableDevice_Args)
EXPORT_LAYOUT(description_id_args, PJRT_DeviceDescription_Id_Args)
EXPORT_LAYOUT(description_process_index_args, PJRT_DeviceDescription_ProcessIndex_Args)
EXPORT_LAYOUT(description_kind_args, PJRT_DeviceDescription_Kind_Args)
EXPORT_LAYOUT(description_debug_string_args, PJRT_DeviceDescription_DebugString_Args)
EXPORT_LAYOUT(description_to_string_args, PJRT_DeviceDescription_ToString_Args)
EXPORT_LAYOUT(device_get_description_args, PJRT_Device_GetDescription_Args)
EXPORT_LAYOUT(device_is_addressable_args, PJRT_Device_IsAddressable_Args)
EXPORT_LAYOUT(device_local_hardware_id_args, PJRT_Device_LocalHardwareId_Args)
EXPORT_OFFSET(create_args, PJRT_Client_Create_Args, struct_size)
EXPORT_OFFSET(create_args, PJRT_Client_Create_Args, extension_start)
EXPORT_OFFSET(create_args, PJRT_Client_Create_Args, create_options)
EXPORT_OFFSET(create_args, PJRT_Client_Create_Args, num_options)
EXPORT_OFFSET(create_args, PJRT_Client_Create_Args, kv_get_callback)
EXPORT_OFFSET(create_args, PJRT_Client_Create_Args, kv_get_user_arg)
EXPORT_OFFSET(create_args, PJRT_Client_Create_Args, kv_put_callback)
EXPORT_OFFSET(create_args, PJRT_Client_Create_Args, kv_put_user_arg)
EXPORT_OFFSET(create_args, PJRT_Client_Create_Args, client)
EXPORT_OFFSET(create_args, PJRT_Client_Create_Args, kv_try_get_callback)
EXPORT_OFFSET(create_args, PJRT_Client_Create_Args, kv_try_get_user_arg)
EXPORT_OFFSET(destroy_args, PJRT_Client_Destroy_Args, struct_size)
EXPORT_OFFSET(destroy_args, PJRT_Client_Destroy_Args, extension_start)
EXPORT_OFFSET(destroy_args, PJRT_Client_Destroy_Args, client)
EXPORT_OFFSET(platform_name_args, PJRT_Client_PlatformName_Args, struct_size)
EXPORT_OFFSET(platform_name_args, PJRT_Client_PlatformName_Args, extension_start)
EXPORT_OFFSET(platform_name_args, PJRT_Client_PlatformName_Args, client)
EXPORT_OFFSET(platform_name_args, PJRT_Client_PlatformName_Args, platform_name)
EXPORT_OFFSET(platform_name_args, PJRT_Client_PlatformName_Args, platform_name_size)
EXPORT_OFFSET(process_index_args, PJRT_Client_ProcessIndex_Args, struct_size)
EXPORT_OFFSET(process_index_args, PJRT_Client_ProcessIndex_Args, extension_start)
EXPORT_OFFSET(process_index_args, PJRT_Client_ProcessIndex_Args, client)
EXPORT_OFFSET(process_index_args, PJRT_Client_ProcessIndex_Args, process_index)
EXPORT_OFFSET(platform_version_args, PJRT_Client_PlatformVersion_Args, struct_size)
EXPORT_OFFSET(platform_version_args, PJRT_Client_PlatformVersion_Args, extension_start)
EXPORT_OFFSET(platform_version_args, PJRT_Client_PlatformVersion_Args, client)
EXPORT_OFFSET(platform_version_args, PJRT_Client_PlatformVersion_Args, platform_version)
EXPORT_OFFSET(platform_version_args, PJRT_Client_PlatformVersion_Args, platform_version_size)
EXPORT_OFFSET(devices_args, PJRT_Client_Devices_Args, struct_size)
EXPORT_OFFSET(devices_args, PJRT_Client_Devices_Args, extension_start)
EXPORT_OFFSET(devices_args, PJRT_Client_Devices_Args, client)
EXPORT_OFFSET(devices_args, PJRT_Client_Devices_Args, devices)
EXPORT_OFFSET(devices_args, PJRT_Client_Devices_Args, num_devices)
EXPORT_OFFSET(addressable_devices_args, PJRT_Client_AddressableDevices_Args, struct_size)
EXPORT_OFFSET(addressable_devices_args, PJRT_Client_AddressableDevices_Args, extension_start)
EXPORT_OFFSET(addressable_devices_args, PJRT_Client_AddressableDevices_Args, client)
EXPORT_OFFSET(addressable_devices_args, PJRT_Client_AddressableDevices_Args, addressable_devices)
EXPORT_OFFSET(addressable_devices_args, PJRT_Client_AddressableDevices_Args, num_addressable_devices)
EXPORT_OFFSET(lookup_device_args, PJRT_Client_LookupDevice_Args, struct_size)
EXPORT_OFFSET(lookup_device_args, PJRT_Client_LookupDevice_Args, extension_start)
EXPORT_OFFSET(lookup_device_args, PJRT_Client_LookupDevice_Args, client)
EXPORT_OFFSET(lookup_device_args, PJRT_Client_LookupDevice_Args, id)
EXPORT_OFFSET(lookup_device_args, PJRT_Client_LookupDevice_Args, device)
EXPORT_OFFSET(lookup_addressable_device_args, PJRT_Client_LookupAddressableDevice_Args, struct_size)
EXPORT_OFFSET(lookup_addressable_device_args, PJRT_Client_LookupAddressableDevice_Args, extension_start)
EXPORT_OFFSET(lookup_addressable_device_args, PJRT_Client_LookupAddressableDevice_Args, client)
EXPORT_OFFSET(lookup_addressable_device_args, PJRT_Client_LookupAddressableDevice_Args, local_hardware_id)
EXPORT_OFFSET(lookup_addressable_device_args, PJRT_Client_LookupAddressableDevice_Args, addressable_device)
EXPORT_OFFSET(description_id_args, PJRT_DeviceDescription_Id_Args, struct_size)
EXPORT_OFFSET(description_id_args, PJRT_DeviceDescription_Id_Args, extension_start)
EXPORT_OFFSET(description_id_args, PJRT_DeviceDescription_Id_Args, device_description)
EXPORT_OFFSET(description_id_args, PJRT_DeviceDescription_Id_Args, id)
EXPORT_OFFSET(description_process_index_args, PJRT_DeviceDescription_ProcessIndex_Args, struct_size)
EXPORT_OFFSET(description_process_index_args, PJRT_DeviceDescription_ProcessIndex_Args, extension_start)
EXPORT_OFFSET(description_process_index_args, PJRT_DeviceDescription_ProcessIndex_Args, device_description)
EXPORT_OFFSET(description_process_index_args, PJRT_DeviceDescription_ProcessIndex_Args, process_index)
EXPORT_OFFSET(description_kind_args, PJRT_DeviceDescription_Kind_Args, struct_size)
EXPORT_OFFSET(description_kind_args, PJRT_DeviceDescription_Kind_Args, extension_start)
EXPORT_OFFSET(description_kind_args, PJRT_DeviceDescription_Kind_Args, device_description)
EXPORT_OFFSET(description_kind_args, PJRT_DeviceDescription_Kind_Args, device_kind)
EXPORT_OFFSET(description_kind_args, PJRT_DeviceDescription_Kind_Args, device_kind_size)
EXPORT_OFFSET(description_debug_string_args, PJRT_DeviceDescription_DebugString_Args, struct_size)
EXPORT_OFFSET(description_debug_string_args, PJRT_DeviceDescription_DebugString_Args, extension_start)
EXPORT_OFFSET(description_debug_string_args, PJRT_DeviceDescription_DebugString_Args, device_description)
EXPORT_OFFSET(description_debug_string_args, PJRT_DeviceDescription_DebugString_Args, debug_string)
EXPORT_OFFSET(description_debug_string_args, PJRT_DeviceDescription_DebugString_Args, debug_string_size)
EXPORT_OFFSET(description_to_string_args, PJRT_DeviceDescription_ToString_Args, struct_size)
EXPORT_OFFSET(description_to_string_args, PJRT_DeviceDescription_ToString_Args, extension_start)
EXPORT_OFFSET(description_to_string_args, PJRT_DeviceDescription_ToString_Args, device_description)
EXPORT_OFFSET(description_to_string_args, PJRT_DeviceDescription_ToString_Args, to_string)
EXPORT_OFFSET(description_to_string_args, PJRT_DeviceDescription_ToString_Args, to_string_size)
EXPORT_OFFSET(device_get_description_args, PJRT_Device_GetDescription_Args, struct_size)
EXPORT_OFFSET(device_get_description_args, PJRT_Device_GetDescription_Args, extension_start)
EXPORT_OFFSET(device_get_description_args, PJRT_Device_GetDescription_Args, device)
EXPORT_OFFSET(device_get_description_args, PJRT_Device_GetDescription_Args, device_description)
EXPORT_OFFSET(device_is_addressable_args, PJRT_Device_IsAddressable_Args, struct_size)
EXPORT_OFFSET(device_is_addressable_args, PJRT_Device_IsAddressable_Args, extension_start)
EXPORT_OFFSET(device_is_addressable_args, PJRT_Device_IsAddressable_Args, device)
EXPORT_OFFSET(device_is_addressable_args, PJRT_Device_IsAddressable_Args, is_addressable)
EXPORT_OFFSET(device_local_hardware_id_args, PJRT_Device_LocalHardwareId_Args, struct_size)
EXPORT_OFFSET(device_local_hardware_id_args, PJRT_Device_LocalHardwareId_Args, extension_start)
EXPORT_OFFSET(device_local_hardware_id_args, PJRT_Device_LocalHardwareId_Args, device)
EXPORT_OFFSET(device_local_hardware_id_args, PJRT_Device_LocalHardwareId_Args, local_hardware_id)
EXPORT size_t pjrt_client_fixture_get_args_size(void) {
  return PJRT_KeyValueGetCallback_Args_STRUCT_SIZE;
}
EXPORT size_t pjrt_client_fixture_try_get_args_size(void) {
  return PJRT_KeyValueTryGetCallback_Args_STRUCT_SIZE;
}
EXPORT size_t pjrt_client_fixture_put_args_size(void) {
  return PJRT_KeyValuePutCallback_Args_STRUCT_SIZE;
}
