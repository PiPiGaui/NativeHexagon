/* SPDX-License-Identifier: BSD-2-Clause-Patent */
#include "NativeAnePlan.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

struct test_plan_blob {
	struct native_ane_plan_header_v1 hdr;
	struct native_ane_tensor_v1 tensors[3];
	struct native_ane_op_v1 ops[1];
	uint8_t weights[16];
};

static void init_valid_blob(struct test_plan_blob *b)
{
	memset(b, 0, sizeof(*b));
	b->hdr.magic          = NATIVE_ANE_PLAN_MAGIC;
	b->hdr.version        = NATIVE_ANE_PLAN_VERSION;
	b->hdr.header_size    = (uint32_t)sizeof(b->hdr);
	b->hdr.total_size     = (uint32_t)sizeof(*b);
	b->hdr.target_id      = 73U; /* Hexagon v73 */
	b->hdr.op_count       = 1U;
	b->hdr.tensor_count   = 3U;
	b->hdr.tensors_offset = (uint32_t)offsetof(struct test_plan_blob, tensors);
	b->hdr.ops_offset     = (uint32_t)offsetof(struct test_plan_blob, ops);
	b->hdr.weights_offset = (uint32_t)offsetof(struct test_plan_blob, weights);
	b->hdr.weights_size   = (uint32_t)sizeof(b->weights);
	b->hdr.scratch_size   = 4096U;

	b->tensors[0].rank = 2U; b->tensors[0].dims[0] = 4U; b->tensors[0].dims[1] = 2U;
	b->tensors[1].rank = 2U; b->tensors[1].dims[0] = 4U; b->tensors[1].dims[1] = 2U;
	b->tensors[1].storage_kind = NATIVE_ANE_STORAGE_WEIGHTS;
	b->tensors[1].byte_offset = 0U;
	b->tensors[1].byte_size   = 16U;
	b->tensors[2].rank = 2U; b->tensors[2].dims[0] = 4U; b->tensors[2].dims[1] = 2U;

	b->ops[0].opcode   = 1U;
	b->ops[0].input[0] = 0U;
	b->ops[0].input[1] = 1U;
	b->ops[0].input[2] = NATIVE_ANE_INPUT_UNUSED;
	b->ops[0].input[3] = NATIVE_ANE_INPUT_UNUSED;
	b->ops[0].output   = 2U;
}

int main(void)
{
	struct test_plan_blob b;
	const char *err = NULL;

	/* Valid plan passes */
	init_valid_blob(&b);
	assert(native_ane_plan_validate(&b, sizeof(b), &err) == 0 && err == NULL);

	/* Null / truncated */
	assert(native_ane_plan_validate(NULL, 0U, &err) < 0 && err != NULL);
	assert(native_ane_plan_validate(&b, 16U, &err) < 0 && err != NULL);

	/* Bad magic / version */
	init_valid_blob(&b); b.hdr.magic = 0x12345678U;
	assert(native_ane_plan_validate(&b, sizeof(b), &err) < 0);
	init_valid_blob(&b); b.hdr.version = 99U;
	assert(native_ane_plan_validate(&b, sizeof(b), &err) < 0);

	/* Overflow / OOB ops table */
	init_valid_blob(&b); b.hdr.op_count = UINT32_MAX;
	assert(native_ane_plan_validate(&b, sizeof(b), &err) < 0);

	/* OOB weight tensor */
	init_valid_blob(&b); b.tensors[1].byte_offset = 8U; b.tensors[1].byte_size = 16U;
	assert(native_ane_plan_validate(&b, sizeof(b), &err) < 0);

	/* Bad rank */
	init_valid_blob(&b); b.tensors[0].rank = 5U;
	assert(native_ane_plan_validate(&b, sizeof(b), &err) < 0);

	/* OOB op input / output / attr */
	init_valid_blob(&b); b.ops[0].input[1] = 3U;
	assert(native_ane_plan_validate(&b, sizeof(b), &err) < 0);
	init_valid_blob(&b); b.ops[0].output = 9U;
	assert(native_ane_plan_validate(&b, sizeof(b), &err) < 0);
	init_valid_blob(&b); b.ops[0].attr_offset = (uint32_t)sizeof(b); b.ops[0].attr_size = 1U;
	assert(native_ane_plan_validate(&b, sizeof(b), &err) < 0);

	puts("PASS: NativeAnePlan v1 ABI layout and bounds validation");
	return 0;
}
