/* SPDX-License-Identifier: BSD-2-Clause-Patent */
#ifndef NATIVE_ANE_BACKEND_H
#define NATIVE_ANE_BACKEND_H

#include <stddef.h>
#include <stdint.h>

#include "NativeAnePlan.h"

#define NATIVE_ANE_BACKEND_ABI_VERSION 1U

/* Opcode values match QcomHtp bh.h. */
enum native_ane_opcode_v1 {
	NATIVE_ANE_OP_NONE      = 0U,
	NATIVE_ANE_OP_MATMUL    = 1U,
	NATIVE_ANE_OP_LAYERNORM = 9U,
	NATIVE_ANE_OP_RMSNORM   = 10U,
	NATIVE_ANE_OP_SOFTMAX   = 11U,
	NATIVE_ANE_OP_SILU      = 12U,
	NATIVE_ANE_OP_GELU      = 13U,
	NATIVE_ANE_OP_RELU      = 14U,
	NATIVE_ANE_OP_ADD       = 15U,
	NATIVE_ANE_OP_MUL       = 16U
};

struct native_ane_caps {
	uint32_t abi_version;
	uint32_t target_arch;
	uint32_t vector_bytes;
	uint32_t workers;
	uint32_t max_ops;
	uint32_t max_k;
	uint64_t op_mask;
};

struct native_ane_buffer {
	uint64_t gpu_or_iova;
	void *cpu_va;
	uint64_t size;
	uint32_t handle;
	uint32_t flags;
};

struct native_ane_job {
	const struct native_ane_buffer *inputs;
	uint32_t input_count;
	struct native_ane_buffer *outputs;
	uint32_t output_count;
	uint64_t generation;
	uint64_t timeout_ms;
	int32_t status;
	uint64_t latency_ns;
	int completed;
};

struct native_ane_backend_ops {
	uint32_t abi_version;
	uint32_t struct_size;
	const char *name;

	int (*probe)(void *dev, struct native_ane_caps *caps);
	int (*open)(void *dev, void **ctx_out);
	void (*close)(void *ctx);

	int (*prepare)(void *ctx, const void *plan_buf, size_t plan_len,
	               void **model_out);
	void (*release)(void *ctx, void *model);

	int (*submit)(void *ctx, void *model, struct native_ane_job *job);
	int (*cancel)(void *ctx, struct native_ane_job *job);
	int (*recover)(void *ctx, uint64_t *new_generation);
};

static inline int
native_ane_validate_backend(const struct native_ane_backend_ops *ops)
{
	if (ops == NULL ||
	    ops->abi_version != NATIVE_ANE_BACKEND_ABI_VERSION ||
	    ops->struct_size < sizeof(*ops))
		return -22; /* -EINVAL */

	if (ops->name == NULL ||
	    ops->probe == NULL ||
	    ops->open == NULL ||
	    ops->close == NULL ||
	    ops->prepare == NULL ||
	    ops->release == NULL ||
	    ops->submit == NULL ||
	    ops->cancel == NULL ||
	    ops->recover == NULL)
		return -22; /* -EINVAL */

	return 0;
}

/*
 * Caller must serialize completion, cancellation and recovery.
 * Rejected completions leave all job fields unchanged.
 */
static inline int
native_ane_job_complete(struct native_ane_job *job, uint64_t ctx_gen,
                        int32_t status, uint64_t latency_ns)
{
	if (job == NULL)
		return -22; /* -EINVAL */

	if (job->generation != ctx_gen || job->completed != 0)
		return -116; /* -ESTALE */

	job->status = status;
	job->latency_ns = latency_ns;
	job->completed = 1;
	return 0;
}

#endif /* NATIVE_ANE_BACKEND_H */
