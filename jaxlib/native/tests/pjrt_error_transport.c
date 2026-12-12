// SPDX-License-Identifier: Apache-2.0
// ABI/error fixture only: this is not a PJRT backend.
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
  int mode;
  int query_secondary;
  int is_secondary;
  char* message;
  size_t message_size;
} FixtureError;

static int primary_destroy_count;
static int secondary_destroy_count;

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
  if (error->is_secondary)
    ++secondary_destroy_count;
  else
    ++primary_destroy_count;
  free(error->message);
  free(error);
}

static void fixture_message(PJRT_Error_Message_Args* args) {
  FixtureError* error = (FixtureError*)args->error;
  if (error->mode == 1) {
    args->message = NULL;
    args->message_size = 7;
    return;
  }
  if (error->mode == 3) {
    args->message = error->message;
    args->message_size = SIZE_MAX;
    return;
  }
  if (error->mode == 4) {
    args->message = error->message;
    args->message_size = (size_t)INTPTR_MAX;
    return;
  }
  if (error->mode == 5) {
    args->message = (const char*)(uintptr_t)(UINTPTR_MAX - 1);
    args->message_size = 4;
    return;
  }
  args->message = error->message;
  args->message_size = error->mode == 2 ? 0 : error->message_size;
}

static PJRT_Error* fixture_get_code(PJRT_Error_GetCode_Args* args) {
  FixtureError* error = (FixtureError*)args->error;
  if (error->query_secondary) {
    FixtureError* secondary = (FixtureError*)calloc(1, sizeof(FixtureError));
    if (secondary == NULL) return NULL;
    secondary->base.vtable = &fixture_vtable;
    secondary->is_secondary = 1;
    secondary->mode = error->mode == 6 ? 4 : 0;
    secondary->message_size = 9;
    secondary->message = (char*)malloc(secondary->message_size);
    if (secondary->message == NULL) {
      free(secondary);
      return NULL;
    }
    memcpy(secondary->message, "code-fail", secondary->message_size);
    return (PJRT_Error*)secondary;
  }
  args->code = (PJRT_Error_Code)error->code;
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
};

PJRT_FIXTURE_EXPORT const PJRT_Api* GetPjrtApi(void) { return &api; }

PJRT_FIXTURE_EXPORT PJRT_Error* pjrt_fixture_new_error(int32_t code,
                                                         const char* message,
                                                         size_t message_size,
                                                         int mode,
                                                         int secondary) {
  FixtureError* error = (FixtureError*)calloc(1, sizeof(FixtureError));
  if (error == NULL) return NULL;
  error->base.vtable = &fixture_vtable;
  error->code = code;
  error->mode = mode;
  error->query_secondary = secondary;
  error->message_size = message_size;
  if (message_size != 0) {
    error->message = (char*)malloc(message_size);
    if (error->message == NULL) {
      free(error);
      return NULL;
    }
    memcpy(error->message, message, message_size);
  }
  return (PJRT_Error*)error;
}

PJRT_FIXTURE_EXPORT void pjrt_fixture_reset_counters(void) {
  primary_destroy_count = 0;
  secondary_destroy_count = 0;
}
PJRT_FIXTURE_EXPORT int pjrt_fixture_primary_destroy_count(void) {
  return primary_destroy_count;
}
PJRT_FIXTURE_EXPORT int pjrt_fixture_secondary_destroy_count(void) {
  return secondary_destroy_count;
}

PJRT_FIXTURE_EXPORT void pjrt_fixture_set_table_size(size_t size) {
  api.struct_size = size;
}

PJRT_FIXTURE_EXPORT void pjrt_fixture_set_null_slot(int slot) {
  if (slot == 0) api.PJRT_Error_Destroy = NULL;
  if (slot == 1) api.PJRT_Error_Message = NULL;
  if (slot == 2) api.PJRT_Error_GetCode = NULL;
}

PJRT_FIXTURE_EXPORT void pjrt_fixture_restore_slots(void) {
  api.struct_size = PJRT_Api_STRUCT_SIZE;
  api.PJRT_Error_Destroy = fixture_destroy;
  api.PJRT_Error_Message = fixture_message;
  api.PJRT_Error_GetCode = fixture_get_code;
}
