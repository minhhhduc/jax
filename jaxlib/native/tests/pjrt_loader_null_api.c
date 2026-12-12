// SPDX-License-Identifier: Apache-2.0
#include "../xla/pjrt/c/pjrt_c_api.h"

#if defined(_WIN32)
#define PJRT_FIXTURE_EXPORT __declspec(dllexport)
#else
#define PJRT_FIXTURE_EXPORT __attribute__((visibility("default")))
#endif

PJRT_FIXTURE_EXPORT const PJRT_Api* GetPjrtApi(void) { return 0; }

