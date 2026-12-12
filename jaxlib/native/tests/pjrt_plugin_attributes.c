// SPDX-License-Identifier: Apache-2.0
// PJRT plugin-attributes ABI fixture only; this is not a PJRT backend.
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

static int attributes_calls;
static int destroy_calls;
static int mode;
static size_t table_size = PJRT_Api_STRUCT_SIZE;
static const char name_platform[] = {'n', 'a', '\0', 'm', 'e'};
static const char value_platform[] = {'v', '\0', 'x'};
static const char name_int[] = "int";
static const char name_list[] = "list";
static const char name_float[] = "float";
static const char name_bool[] = "bool";
static const int64_t int64_list[] = {-7, 0, 9223372036854775807LL};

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
static PJRT_Error* fixture_error(void) {
  FixtureError* error = (FixtureError*)calloc(1, sizeof(FixtureError));
  if (error == NULL) return NULL;
  error->base.vtable = &fixture_vtable;
  error->code = PJRT_Error_Code_INVALID_ARGUMENT;
  error->message = "fixture attributes failed";
  error->message_size = strlen(error->message);
  return (PJRT_Error*)error;
}

static PJRT_NamedValue values[] = {
    {.struct_size = PJRT_NamedValue_STRUCT_SIZE,
     .name = name_platform,
     .name_size = 4,
     .type = PJRT_NamedValue_kString,
     .string_value = value_platform,
     .value_size = 3},
    {.struct_size = PJRT_NamedValue_STRUCT_SIZE,
     .name = name_int,
     .name_size = 3,
     .type = PJRT_NamedValue_kInt64,
     .int64_value = -123,
     .value_size = 1},
    {.struct_size = PJRT_NamedValue_STRUCT_SIZE,
     .name = name_list,
     .name_size = 4,
     .type = PJRT_NamedValue_kInt64List,
     .int64_array_value = int64_list,
     .value_size = 3},
    {.struct_size = PJRT_NamedValue_STRUCT_SIZE,
     .name = name_float,
     .name_size = 5,
     .type = PJRT_NamedValue_kFloat,
     .float_value = 1.25f,
     .value_size = 1},
    {.struct_size = PJRT_NamedValue_STRUCT_SIZE,
     .name = name_bool,
     .name_size = 4,
     .type = PJRT_NamedValue_kBool,
     .bool_value = true,
     .value_size = 1},
};

static PJRT_Error* fixture_attributes(PJRT_Plugin_Attributes_Args* args) {
  ++attributes_calls;
  if (mode == 1) return fixture_error();
  if (mode == 2) values[0].struct_size = PJRT_NamedValue_STRUCT_SIZE - 1;
  if (mode == 3) values[0].type = (PJRT_NamedValue_Type)99;
  if (mode == 4) {
    unsigned char invalid_bool = 2;
    memcpy(&values[4].bool_value, &invalid_bool, sizeof(invalid_bool));
  }
  if (mode == 5) {
    values[0].type = PJRT_NamedValue_kString;
    values[0].string_value = NULL;
    values[0].value_size = 1;
  }
  if (mode == 6) {
    values[2].type = PJRT_NamedValue_kInt64List;
    values[2].int64_array_value = NULL;
    values[2].value_size = 1;
  }
  if (mode == 9) values[0].name_size = (size_t)-1;
  if (mode == 10) values[2].value_size = (size_t)-1;
  if (mode == 7) {
    args->attributes = NULL;
    args->num_attributes = 1;
    return NULL;
  }
  args->attributes = values;
  args->num_attributes = mode == 8 ? 0 : sizeof(values) / sizeof(values[0]);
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
    .PJRT_Plugin_Attributes = fixture_attributes,
};

PJRT_FIXTURE_EXPORT const PJRT_Api* GetPjrtApi(void) {
  api.struct_size = table_size;
  return &api;
}
PJRT_FIXTURE_EXPORT void pjrt_plugin_attributes_fixture_reset(void) {
  attributes_calls = 0;
  destroy_calls = 0;
  mode = 0;
  table_size = PJRT_Api_STRUCT_SIZE;
  api.struct_size = table_size;
  values[0].struct_size = PJRT_NamedValue_STRUCT_SIZE;
  values[0].type = PJRT_NamedValue_kString;
  values[0].string_value = value_platform;
  values[0].value_size = 3;
}
PJRT_FIXTURE_EXPORT void pjrt_plugin_attributes_fixture_set_mode(int value) { mode = value; }
PJRT_FIXTURE_EXPORT void pjrt_plugin_attributes_fixture_set_table_size(size_t value) {
  table_size = value;
  api.struct_size = value;
}
PJRT_FIXTURE_EXPORT void pjrt_plugin_attributes_fixture_set_null_attributes(int enabled) {
  api.PJRT_Plugin_Attributes = enabled ? NULL : fixture_attributes;
}
PJRT_FIXTURE_EXPORT int pjrt_plugin_attributes_fixture_calls(void) { return attributes_calls; }
PJRT_FIXTURE_EXPORT int pjrt_plugin_attributes_fixture_destroy_calls(void) { return destroy_calls; }
PJRT_FIXTURE_EXPORT size_t pjrt_plugin_attributes_fixture_c_slot_offset(void) {
  return offsetof(PJRT_Api, PJRT_Plugin_Attributes);
}
PJRT_FIXTURE_EXPORT size_t pjrt_plugin_attributes_fixture_c_slot_end(void) {
  return PJRT_STRUCT_SIZE(PJRT_Api, PJRT_Plugin_Attributes);
}
PJRT_FIXTURE_EXPORT size_t pjrt_plugin_attributes_fixture_c_args_size(void) {
  return PJRT_Plugin_Attributes_Args_STRUCT_SIZE;
}
PJRT_FIXTURE_EXPORT size_t pjrt_plugin_attributes_fixture_c_named_size(void) {
  return PJRT_NamedValue_STRUCT_SIZE;
}
