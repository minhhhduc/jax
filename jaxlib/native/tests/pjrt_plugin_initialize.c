// SPDX-License-Identifier: Apache-2.0
// ABI/plugin-initialization fixture only: this is not a PJRT backend.
#include "../xla/pjrt/c/pjrt_c_api.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#define PJRT_FIXTURE_EXPORT __declspec(dllexport)
#else
#define PJRT_FIXTURE_EXPORT __attribute__((visibility("default")))
#endif

typedef struct FixtureError {
  PJRT_Error base;
  int32_t code;
  const char* message;
  size_t message_size;
} FixtureError;

static int initialize_calls;
static int destroy_calls;
static int initialize_failure;
static size_t last_initialize_size;
static const void* last_initialize_extension;
static size_t table_size = PJRT_Api_STRUCT_SIZE;

static void fixture_vtable_destroy(PJRT_Error* error) { (void)error; }
static void fixture_vtable_message(const PJRT_Error* error, const char** message,
                                   size_t* message_size) {
  const FixtureError* fixture = (const FixtureError*)error;
  *message = fixture->message;
  *message_size = fixture->message_size;
}
static PJRT_Error_Code fixture_vtable_code(const PJRT_Error* error) {
  return (PJRT_Error_Code)((const FixtureError*)error)->code;
}
static const PJRT_Error_FunctionTable fixture_vtable = {
    .struct_size = PJRT_Error_FunctionTable_STRUCT_SIZE,
    .instance_size = sizeof(FixtureError),
    .destroy = fixture_vtable_destroy,
    .message = fixture_vtable_message,
    .get_code = fixture_vtable_code,
};

static void fixture_destroy(PJRT_Error_Destroy_Args* args) {
  FixtureError* error = (FixtureError*)args->error;
  if (error == NULL) return;
  ++destroy_calls;
  free(error);
}

static void fixture_message(PJRT_Error_Message_Args* args) {
  FixtureError* error = (FixtureError*)args->error;
  args->message = error->message;
  args->message_size = error->message_size;
}

static PJRT_Error* fixture_get_code(PJRT_Error_GetCode_Args* args) {
  FixtureError* error = (FixtureError*)args->error;
  args->code = (PJRT_Error_Code)error->code;
  return NULL;
}

static PJRT_Error* fixture_error(int32_t code, const char* message) {
  FixtureError* error = (FixtureError*)calloc(1, sizeof(FixtureError));
  if (error == NULL) return NULL;
  error->base.vtable = &fixture_vtable;
  error->code = code;
  error->message = message;
  error->message_size = strlen(message);
  return (PJRT_Error*)error;
}

static PJRT_Error* fixture_initialize(PJRT_Plugin_Initialize_Args* args) {
  ++initialize_calls;
  last_initialize_size = args->struct_size;
  last_initialize_extension = args->extension_start;
  if (initialize_failure)
    return fixture_error(PJRT_Error_Code_FAILED_PRECONDITION,
                         "fixture initialization failed");
  return NULL;
}

static PJRT_Api api = {
    .struct_size = PJRT_Api_STRUCT_SIZE,
    .pjrt_api_version = {
        .struct_size = PJRT_Api_Version_STRUCT_SIZE,
        .major_version = PJRT_API_MAJOR,
        .minor_version = PJRT_API_MINOR,
    },
    .PJRT_Error_Destroy = fixture_destroy,
    .PJRT_Error_Message = fixture_message,
    .PJRT_Error_GetCode = fixture_get_code,
    .PJRT_Plugin_Initialize = fixture_initialize,
};

PJRT_FIXTURE_EXPORT const PJRT_Api* GetPjrtApi(void) {
  api.struct_size = table_size;
  return &api;
}

PJRT_FIXTURE_EXPORT void pjrt_plugin_fixture_reset(void) {
  initialize_calls = 0;
  destroy_calls = 0;
  initialize_failure = 0;
  last_initialize_size = 0;
  last_initialize_extension = (const void*)1;
  table_size = PJRT_Api_STRUCT_SIZE;
  api.struct_size = table_size;
}

PJRT_FIXTURE_EXPORT void pjrt_plugin_fixture_set_failure(int enabled) {
  initialize_failure = enabled;
}

PJRT_FIXTURE_EXPORT void pjrt_plugin_fixture_set_table_size(size_t size) {
  table_size = size;
  api.struct_size = size;
}

PJRT_FIXTURE_EXPORT void pjrt_plugin_fixture_set_null_initialize(int enabled) {
  api.PJRT_Plugin_Initialize = enabled ? NULL : fixture_initialize;
}

PJRT_FIXTURE_EXPORT void pjrt_plugin_fixture_set_null_error(int slot) {
  if (slot == 0) api.PJRT_Error_Destroy = NULL;
  if (slot == 1) api.PJRT_Error_Message = NULL;
  if (slot == 2) api.PJRT_Error_GetCode = NULL;
}

PJRT_FIXTURE_EXPORT int pjrt_plugin_fixture_initialize_calls(void) {
  return initialize_calls;
}

PJRT_FIXTURE_EXPORT int pjrt_plugin_fixture_destroy_calls(void) {
  return destroy_calls;
}

PJRT_FIXTURE_EXPORT size_t pjrt_plugin_fixture_last_initialize_size(void) {
  return last_initialize_size;
}

PJRT_FIXTURE_EXPORT int pjrt_plugin_fixture_last_extension_was_null(void) {
  return last_initialize_extension == NULL;
}

PJRT_FIXTURE_EXPORT size_t pjrt_plugin_fixture_c_slot_offset(void) {
  return offsetof(PJRT_Api, PJRT_Plugin_Initialize);
}

PJRT_FIXTURE_EXPORT size_t pjrt_plugin_fixture_c_slot_end(void) {
  return PJRT_STRUCT_SIZE(PJRT_Api, PJRT_Plugin_Initialize);
}

PJRT_FIXTURE_EXPORT size_t pjrt_plugin_fixture_c_args_size(void) {
  return PJRT_Plugin_Initialize_Args_STRUCT_SIZE;
}
