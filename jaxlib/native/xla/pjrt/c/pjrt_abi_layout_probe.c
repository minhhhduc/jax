/*
 * Layout probe for the pinned XLA PJRT declaration.
 *
 * Compile this file with a C compiler for the selected target, not as part of
 * the Rust crate. Its output is compared with `jaxlib::pjrt_c_api` metadata.
 */
#include <stdio.h>
#include <stddef.h>
#include "pjrt_c_api.h"

int main(void) {
  printf("api.size=%zu\n", sizeof(PJRT_Api));
  printf("api.align=%zu\n", _Alignof(PJRT_Api));
  printf("api.version.offset=%zu\n", offsetof(PJRT_Api, pjrt_api_version));
  printf("api.prefix.size=%zu\n", PJRT_STRUCT_SIZE(PJRT_Api, pjrt_api_version));
  printf("version.size=%zu\n", sizeof(PJRT_Api_Version));
  printf("version.align=%zu\n", _Alignof(PJRT_Api_Version));
  printf("version.minor.offset=%zu\n", offsetof(PJRT_Api_Version, minor_version));
  printf("version.prefix.size=%zu\n",
         PJRT_STRUCT_SIZE(PJRT_Api_Version, minor_version));
  printf("api.major=%d\n", PJRT_API_MAJOR);
  printf("api.minor=%d\n", PJRT_API_MINOR);
  return 0;
}

