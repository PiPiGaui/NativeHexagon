/* SPDX-License-Identifier: BSD-2-Clause-Patent */
#include "NativeAneBackend.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct mock_ctx {
	uint64_t allocs;
	uint64_t submits;
	uint64_t gen;
};

struct mock_model {
	uint32_t opcode;
};

struct test_add_plan {
	struct native_ane_plan_header_v1 hdr;
	struct native_ane_tensor_v1 tensors[3];
	struct native_ane_op_v1 ops[1];
};

static int mock_probe(void *dev, struct native_ane_caps *caps)
{
	(void)dev;
	if (!caps) return -22;
	caps->abi_version = NATIVE_ANE_BACKEND_ABI_VERSION;
	caps->target_arch = 73U;
	caps->vector_bytes = 128U;
	caps->workers = 4U;
	caps->max_ops = 64U;
	caps->max_k = 8192U;
	caps->op_mask = (1ULL << NATIVE_ANE_OP_ADD) | (1ULL << NATIVE_ANE_OP_MUL) |
	                (1ULL << NATIVE_ANE_OP_RELU) | (1ULL << NATIVE_ANE_OP_LAYERNORM) |
	                (1ULL << NATIVE_ANE_OP_RMSNORM) | (1ULL << NATIVE_ANE_OP_SOFTMAX) |
	                (1ULL << NATIVE_ANE_OP_SILU) | (1ULL << NATIVE_ANE_OP_GELU);
	return 0;
}

static int mock_open(void *dev, void **ctx_out)
{
	struct mock_ctx *c = dev;
	if (!c || !ctx_out) return -22;
	memset(c, 0, sizeof(*c));
	c->gen = 1ULL;
	*ctx_out = c;
	return 0;
}

static void mock_close(void *ctx) { (void)ctx; }

static int mock_prepare(void *opaque, const void *buf, size_t len, void **model_out)
{
	struct mock_ctx *c = opaque;
	const char *err = NULL;
	if (!c || !model_out || native_ane_plan_validate(buf, len, &err) != 0)
		return -22;
	const struct test_add_plan *p = buf;
	if (len != sizeof(*p) || p->hdr.target_id != 73U || p->hdr.op_count != 1U)
		return -22;
	struct mock_model *m = malloc(sizeof(*m));
	if (!m) return -12;
	++c->allocs;
	m->opcode = p->ops[0].opcode;
	*model_out = m;
	return 0;
}

static void mock_release(void *ctx, void *model) { (void)ctx; free(model); }

static int mock_submit(void *opaque, void *mp, struct native_ane_job *job)
{
	struct mock_ctx *c = opaque;
	const struct mock_model *m = mp;
	if (!c || !m || !job || job->input_count != 2U || job->output_count != 1U)
		return -22;
	if (job->generation != c->gen || job->completed != 0)
		return -116;
	const uint32_t *a = job->inputs[0].cpu_va;
	const uint32_t *b = job->inputs[1].cpu_va;
	uint32_t *y = job->outputs[0].cpu_va;
	*y = *a + *b;
	++c->submits;
	return native_ane_job_complete(job, c->gen, 0, 189000ULL);
}

static int mock_cancel(void *opaque, struct native_ane_job *job)
{
	struct mock_ctx *c = opaque;
	return c ? native_ane_job_complete(job, c->gen, -125, 0ULL) : -22;
}

static int mock_recover(void *opaque, uint64_t *new_gen)
{
	struct mock_ctx *c = opaque;
	if (!c || !new_gen) return -22;
	*new_gen = ++c->gen;
	return 0;
}

static void init_plan(struct test_add_plan *p)
{
	memset(p, 0, sizeof(*p));
	p->hdr.magic = NATIVE_ANE_PLAN_MAGIC;
	p->hdr.version = NATIVE_ANE_PLAN_VERSION;
	p->hdr.header_size = (uint32_t)sizeof(p->hdr);
	p->hdr.total_size = (uint32_t)sizeof(*p);
	p->hdr.target_id = 73U;
	p->hdr.op_count = 1U;
	p->hdr.tensor_count = 3U;
	p->hdr.tensors_offset = (uint32_t)offsetof(struct test_add_plan, tensors);
	p->hdr.ops_offset = (uint32_t)offsetof(struct test_add_plan, ops);
	p->ops[0].opcode = NATIVE_ANE_OP_ADD;
	p->ops[0].input[0] = 0U;
	p->ops[0].input[1] = 1U;
	p->ops[0].input[2] = NATIVE_ANE_INPUT_UNUSED;
	p->ops[0].input[3] = NATIVE_ANE_INPUT_UNUSED;
	p->ops[0].output = 2U;
}

int main(void)
{
	const struct native_ane_backend_ops ops = {
		.abi_version = NATIVE_ANE_BACKEND_ABI_VERSION,
		.struct_size = (uint32_t)sizeof(ops),
		.name = "mock-qcom-htp",
		.probe = mock_probe,
		.open = mock_open,
		.close = mock_close,
		.prepare = mock_prepare,
		.release = mock_release,
		.submit = mock_submit,
		.cancel = mock_cancel,
		.recover = mock_recover,
	};

	assert(native_ane_validate_backend(&ops) == 0);
	assert(native_ane_validate_backend(NULL) < 0);
	struct native_ane_backend_ops bad = ops;
	bad.abi_version = 99U;
	assert(native_ane_validate_backend(&bad) < 0);
	bad = ops; bad.submit = NULL;
	assert(native_ane_validate_backend(&bad) < 0);

	struct mock_ctx dev;
	struct native_ane_caps caps;
	void *ctx = NULL, *model = NULL;
	assert(ops.probe(&dev, &caps) == 0 && caps.target_arch == 73U && caps.max_k == 8192U);
	assert(ops.open(&dev, &ctx) == 0);

	struct test_add_plan p;
	init_plan(&p);
	p.hdr.magic = 0U;
	assert(ops.prepare(ctx, &p, sizeof(p), &model) < 0);

	init_plan(&p);
	assert(ops.prepare(ctx, &p, sizeof(p), &model) == 0);
	const uint64_t allocs_after_prepare = dev.allocs;

	uint32_t in_a = 17U, in_b = 25U, out_y = 0U;
	struct native_ane_buffer ins[2] = { {.cpu_va = &in_a, .size = 4}, {.cpu_va = &in_b, .size = 4} };
	struct native_ane_buffer outs[1] = { {.cpu_va = &out_y, .size = 4} };

	for (uint32_t i = 0; i < 64U; ++i) {
		struct native_ane_job job = {
			.inputs = ins, .input_count = 2U,
			.outputs = outs, .output_count = 1U,
			.generation = dev.gen,
		};
		assert(ops.submit(ctx, model, &job) == 0);
		assert(job.completed == 1 && job.status == 0 && out_y == 42U);
		/* Double completion must be rejected. */
		assert(native_ane_job_complete(&job, dev.gen, 0, 0ULL) == -116);
	}
	assert(dev.submits == 64U && dev.allocs == allocs_after_prepare);

	/* Recovery bumps generation and rejects stale completions. */
	uint64_t new_gen = 0ULL;
	struct native_ane_job stale = { .generation = dev.gen };
	assert(ops.recover(ctx, &new_gen) == 0 && new_gen == 2ULL);
	assert(native_ane_job_complete(&stale, new_gen, 0, 0ULL) == -116);
	assert(stale.completed == 0);

	ops.release(ctx, model);
	ops.close(ctx);
	puts("PASS: NativeAneBackend v1 ABI, steady-state zero-alloc submit, and stale-gen rejection");
	return 0;
}
