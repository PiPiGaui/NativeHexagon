/* SPDX-License-Identifier: BSD-2-Clause-Patent */
#pragma once
#include "QcomDirectPlan.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Requires a live v73 HTP module and the matching selector 13 driver.
 * X, W and Y are 4 KiB-aligned offsets within rpcmem allocations from
 * this session. Y must be a separate writable allocation. Allocate at
 * least nh_direct_lower(...).bytes[2] for all intermediate and final
 * rows. The final row begins at ops[count-1].y. No implicit retry. */
int qcom_htp_direct_plan(uint64_t handle, const void *plan, size_t len,
                         const void *x, const void *w, void *y);
#ifdef __cplusplus
}
#endif
