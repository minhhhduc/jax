// SPDX-License-Identifier: Apache-2.0
#include "../xla/pjrt/c/pjrt_c_api.h"

#if defined(_WIN32)
#define PJRT_FIXTURE_EXPORT __declspec(dllexport)
#else
#define PJRT_FIXTURE_EXPORT __attribute__((visibility("default")))
#endif

static PJRT_Api api = {
    .struct_size = PJRT_STRUCT_SIZE(PJRT_Api, pjrt_api_version) - 1,
    .pjrt_api_version = {
        .struct_size = PJRT_Api_Version_STRUCT_SIZE,
        .major_version = PJRT_API_MAJOR,
        .minor_version = PJRT_API_MINOR,
    },
};

PJRT_FIXTURE_EXPORT const PJRT_Api* GetPjrtApi(void) { return &api; }

