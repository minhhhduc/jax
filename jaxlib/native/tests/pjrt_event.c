// SPDX-License-Identifier: Apache-2.0
// PJRT event ownership/status fixture; this is not a backend.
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
typedef struct FixtureClient { int live; } FixtureClient;
typedef struct FixtureEvent { int ready; } FixtureEvent;

static FixtureError error_state;
static FixtureClient client_state;
static FixtureEvent event_state;
static size_t table_size = PJRT_Api_STRUCT_SIZE;
static int mode;
static int destroy_calls;
static int error_calls;
static int await_calls;
static int client_destroy_calls;
static int error_destroy_calls;
static int forbidden_error_calls;

static void error_destroy(PJRT_Error* raw) {
  (void)raw;
  ++error_destroy_calls;
}
static void error_message(const PJRT_Error* raw, const char** message, size_t* size) {
  const FixtureError* error = (const FixtureError*)raw;
  *message = error->message;
  *size = error->message_size;
}
static PJRT_Error_Code error_code(const PJRT_Error* raw) {
  return (PJRT_Error_Code)((const FixtureError*)raw)->code;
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

#define CLIENT_STUB(name, type) \
  static PJRT_Error* name(type* args) { (void)args; return NULL; }
CLIENT_STUB(client_platform_name, PJRT_Client_PlatformName_Args)
CLIENT_STUB(client_process_index, PJRT_Client_ProcessIndex_Args)
CLIENT_STUB(client_platform_version, PJRT_Client_PlatformVersion_Args)
CLIENT_STUB(client_devices, PJRT_Client_Devices_Args)
CLIENT_STUB(client_addressable_devices, PJRT_Client_AddressableDevices_Args)
CLIENT_STUB(client_lookup_device, PJRT_Client_LookupDevice_Args)
CLIENT_STUB(client_lookup_addressable_device, PJRT_Client_LookupAddressableDevice_Args)
CLIENT_STUB(description_id, PJRT_DeviceDescription_Id_Args)
CLIENT_STUB(description_process_index, PJRT_DeviceDescription_ProcessIndex_Args)
CLIENT_STUB(description_kind, PJRT_DeviceDescription_Kind_Args)
CLIENT_STUB(description_debug, PJRT_DeviceDescription_DebugString_Args)
CLIENT_STUB(description_to_string, PJRT_DeviceDescription_ToString_Args)
CLIENT_STUB(device_description, PJRT_Device_GetDescription_Args)
CLIENT_STUB(device_is_addressable, PJRT_Device_IsAddressable_Args)
CLIENT_STUB(device_local_hardware_id, PJRT_Device_LocalHardwareId_Args)

static PJRT_Error* event_destroy(PJRT_Event_Destroy_Args* args) {
  if (args == NULL || args->struct_size < PJRT_Event_Destroy_Args_STRUCT_SIZE)
    return make_error("short event destroy args");
  ++destroy_calls;
  return mode == 5 ? make_error("event destroy failed") : NULL;
}
static PJRT_Error* event_is_ready(PJRT_Event_IsReady_Args* args) {
  if (args == NULL || args->struct_size < PJRT_Event_IsReady_Args_STRUCT_SIZE)
    return make_error("short event ready args");
  args->is_ready = (bool)event_state.ready;
  if (mode == 2) *((unsigned char*)&args->is_ready) = 2;
  return NULL;
}
static PJRT_Error* event_error(PJRT_Event_Error_Args* args) {
  if (args == NULL || args->struct_size < PJRT_Event_Error_Args_STRUCT_SIZE)
    return make_error("short event error args");
  ++error_calls;
  if (!event_state.ready) {
    ++forbidden_error_calls;
    return make_error("event error while pending");
  }
  return mode == 3 ? make_error("event status failed") : NULL;
}
static PJRT_Error* event_await(PJRT_Event_Await_Args* args) {
  if (args == NULL || args->struct_size < PJRT_Event_Await_Args_STRUCT_SIZE)
    return make_error("short event await args");
  ++await_calls;
  event_state.ready = 1;
  return mode == 4 ? make_error("event await failed") : NULL;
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
    .PJRT_DeviceDescription_Id = description_id,
    .PJRT_DeviceDescription_ProcessIndex = description_process_index,
    .PJRT_DeviceDescription_Kind = description_kind,
    .PJRT_DeviceDescription_DebugString = description_debug,
    .PJRT_DeviceDescription_ToString = description_to_string,
    .PJRT_Device_GetDescription = device_description,
    .PJRT_Device_IsAddressable = device_is_addressable,
    .PJRT_Device_LocalHardwareId = device_local_hardware_id,
};

EXPORT const PJRT_Api* GetPjrtApi(void) {
  api.struct_size = table_size;
  return &api;
}
EXPORT void pjrt_event_fixture_reset(void) {
  mode = 0;
  destroy_calls = 0;
  error_calls = 0;
  await_calls = 0;
  client_destroy_calls = 0;
  error_destroy_calls = 0;
  forbidden_error_calls = 0;
  event_state.ready = 0;
  table_size = PJRT_Api_STRUCT_SIZE;
}
EXPORT void pjrt_event_fixture_set_mode(int value) { mode = value; }
EXPORT void pjrt_event_fixture_set_table_size(size_t value) { table_size = value; }
EXPORT void pjrt_event_fixture_set_null_error(int enabled) {
  api.PJRT_Event_Error = enabled ? NULL : event_error;
}
EXPORT PJRT_Event* pjrt_event_fixture_event(void) {
  return (PJRT_Event*)&event_state;
}
EXPORT int pjrt_event_fixture_destroy_calls(void) { return destroy_calls; }
EXPORT int pjrt_event_fixture_error_calls(void) { return error_calls; }
EXPORT int pjrt_event_fixture_await_calls(void) { return await_calls; }
EXPORT int pjrt_event_fixture_client_destroy_calls(void) { return client_destroy_calls; }
EXPORT int pjrt_event_fixture_error_destroy_calls(void) { return error_destroy_calls; }
EXPORT int pjrt_event_fixture_forbidden_error_calls(void) { return forbidden_error_calls; }
EXPORT size_t pjrt_event_fixture_event_destroy_slot_offset(void) {
  return offsetof(PJRT_Api, PJRT_Event_Destroy);
}
EXPORT size_t pjrt_event_fixture_event_ready_slot_offset(void) {
  return offsetof(PJRT_Api, PJRT_Event_IsReady);
}
EXPORT size_t pjrt_event_fixture_event_error_slot_offset(void) {
  return offsetof(PJRT_Api, PJRT_Event_Error);
}
EXPORT size_t pjrt_event_fixture_event_await_slot_offset(void) {
  return offsetof(PJRT_Api, PJRT_Event_Await);
}
