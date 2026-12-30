/* SPDX-License-Identifier: BSD-2-Clause-Patent */
#include "QcomHtpBackend.c"

#include <assert.h>
#include <stdio.h>

static uint32_t g_invokes = 0U;
static uint32_t g_last_sc = 0U;
static uint32_t g_last_ops_bytes = 0U;
static struct qcom_htp_op g_captured[4];
static int g_last_is_dma[3] = {0};

static int fake_invoke(void *sess, uint32_t handle, uint32_t sc,
                       struct baldur_cdsp_karg *args, uint32_t nbufs,
                       uint32_t timeout_ms, int32_t *dsp_rv)
{
	(void)timeout_ms;
	assert(sess == (void *)0x1234 && handle == 7U && nbufs == 4U);
	g_invokes++;
	g_last_sc = sc;
	g_last_ops_bytes = args[0].len;
	assert(args[0].len == sizeof(g_captured));
	memcpy(g_captured, args[0].ptr, sizeof(g_captured));
	g_last_is_dma[0] = args[1].is_dma;
	g_last_is_dma[1] = args[2].is_dma;
	g_last_is_dma[2] = args[3].is_dma;
	for (unsigned i = 1; i <= 3; ++i)
		assert(args[i].dma_span == ((args[i].len + 4095U) & ~4095U));
	assert(args[1].dma_iova == 0x60200000U);
	assert(args[3].dma_iova == 0x60210000U);
	*dsp_rv = 0;
	return 0;
}

static uint64_t fake_now(void)
{
	static uint64_t t = 1000ULL;
	t += 189000ULL;
	return t;
}

struct fused_plan {
	struct native_ane_plan_header_v1 hdr;
	struct native_ane_tensor_v1 tensors[6]; /* x, w, y0, y1, y2, y3 */
	struct native_ane_op_v1 ops[4];         /* ADD -> RELU -> MUL -> RELU */
};

int main(void)
{
	const struct native_ane_backend_ops *ops = native_ane_qcom_htp_backend();
	assert(native_ane_validate_backend(ops) == 0);

	struct qcom_htp_transport tr = {
		.session = (void *)0x1234,
		.skel_handle = 7U,
		.target_arch = 73U,
		.workers = 4U,
		.invoke_kargs = fake_invoke,
		.now_ns = fake_now,
	};

	struct native_ane_caps caps;
	assert(ops->probe(&tr, &caps) == 0);
	assert(caps.target_arch == 73U && caps.vector_bytes == 128U && caps.max_k == 8192U);

	void *ctx = NULL, *model = NULL;
	assert(ops->open(&tr, &ctx) == 0);

	const uint32_t k = 4096U, bytes = k * 2U;
	struct fused_plan p;
	memset(&p, 0, sizeof(p));
	p.hdr.magic = NATIVE_ANE_PLAN_MAGIC;
	p.hdr.version = NATIVE_ANE_PLAN_VERSION;
	p.hdr.header_size = (uint32_t)sizeof(p.hdr);
	p.hdr.total_size = (uint32_t)sizeof(p);
	p.hdr.target_id = 73U;
	p.hdr.op_count = 4U;
	p.hdr.tensor_count = 6U;
	p.hdr.tensors_offset = (uint32_t)offsetof(struct fused_plan, tensors);
	p.hdr.ops_offset = (uint32_t)offsetof(struct fused_plan, ops);
	for (int i = 0; i < 6; ++i) {
		p.tensors[i].rank = 1U;
		p.tensors[i].dims[0] = k;
		p.tensors[i].byte_size = bytes;
	}
	const uint32_t opcodes[4] = { NATIVE_ANE_OP_ADD, NATIVE_ANE_OP_RELU, NATIVE_ANE_OP_MUL, NATIVE_ANE_OP_RELU };
	for (uint32_t i = 0; i < 4; ++i) {
		p.ops[i].opcode = opcodes[i];
		p.ops[i].input[0] = (i == 0) ? 0U : (1U + i);
		p.ops[i].input[1] = 1U;
		p.ops[i].input[2] = NATIVE_ANE_INPUT_UNUSED;
		p.ops[i].input[3] = NATIVE_ANE_INPUT_UNUSED;
		p.ops[i].output   = 2U + i;
	}

	/* A valid plan table can still be outside the DSP execution contract. */
	struct fused_plan bad;
#define REJECT(change) do { bad = p; change; \
	assert(ops->prepare(ctx, &bad, sizeof(bad), &model) != 0 && !model); } while (0)
	REJECT(bad.ops[2].input[1] = 2U);
	REJECT(bad.ops[0].input[0] = 3U);
	REJECT(bad.ops[0].input[1] = NATIVE_ANE_INPUT_UNUSED);
	REJECT(bad.ops[1].input[0] = NATIVE_ANE_INPUT_UNUSED);
	REJECT(bad.ops[0].input[2] = 1U);
	REJECT(bad.ops[1].output = 2U);
	REJECT(bad.tensors[0].byte_size -= 2U);
	REJECT(bad.tensors[1].byte_offset = 1U);
	REJECT(bad.tensors[4].rank = 2U);
	REJECT(bad.tensors[2].dtype = 3U);
	REJECT(bad.ops[0].opcode = NATIVE_ANE_OP_LAYERNORM);
	REJECT(bad.ops[0].flags = 1U);
#undef REJECT
	assert(ops->prepare(ctx, &p, sizeof(p), &model) == 0);

	struct native_ane_buffer ins[2] = {
		{ .gpu_or_iova = 0x60200000U, .size = bytes, .handle = 1U },
		{ .gpu_or_iova = 0x60204000U, .size = bytes, .handle = 2U },
	};
	struct native_ane_buffer out = { .gpu_or_iova = 0x60210000U, .size = 4U * bytes, .handle = 3U };
	struct native_ane_job job = {
		.inputs = ins, .input_count = 2U,
		.outputs = &out, .output_count = 1U,
		.generation = 1ULL, .timeout_ms = 5000ULL,
	};

	struct native_ane_job invalid = job;
	invalid.input_count = 1U;
	assert(ops->submit(ctx, model, &invalid) < 0);
	invalid = job;
	invalid.timeout_ms = UINT64_C(1) << 32;
	assert(ops->submit(ctx, model, &invalid) < 0);
	ins[0].gpu_or_iova += UINT64_C(1) << 32;
	assert(ops->submit(ctx, model, &job) < 0);
	ins[0].gpu_or_iova -= UINT64_C(1) << 32;
	out.size--;
	assert(ops->submit(ctx, model, &job) < 0);
	out.size++;
	ins[1].size--;
	assert(ops->submit(ctx, model, &job) < 0);
	ins[1].size++;
	assert(g_invokes == 0U && !job.completed);
	assert(ops->submit(ctx, model, &job) == 0);
	assert(g_invokes == 1U && g_last_sc == 0x03030100U && g_last_ops_bytes == 4U * 56U);
	assert(g_last_is_dma[0] == 1 && g_last_is_dma[1] == 1 && g_last_is_dma[2] == 1);
	assert(g_captured[0].op == NATIVE_ANE_OP_ADD && g_captured[0].x == 0U && g_captured[0].y == 0U);
	assert(g_captured[1].op == NATIVE_ANE_OP_RELU && g_captured[1].x == (0x80000000U | 0U) && g_captured[1].y == bytes);
	assert(g_captured[2].op == NATIVE_ANE_OP_MUL && g_captured[2].x == (0x80000000U | bytes) && g_captured[2].y == 2U * bytes);
	assert(g_captured[3].op == NATIVE_ANE_OP_RELU && g_captured[3].x == (0x80000000U | (2U * bytes)) && g_captured[3].y == 3U * bytes);
	assert(job.completed == 1 && job.status == 0 && job.latency_ns == 189000ULL);

	/* Stale generation after recover must fail. */
	uint64_t new_gen = 0ULL;
	assert(ops->recover(ctx, &new_gen) == 0 && new_gen == 2ULL);
	struct native_ane_job stale = { .inputs = ins, .input_count = 2U, .outputs = &out, .output_count = 1U, .generation = 1ULL };
	assert(ops->submit(ctx, model, &stale) == -116);

	ops->release(ctx, model);
	ops->close(ctx);
	puts("PASS: QcomHtpBackend fused 4-op plan lowering, single zero-copy invoke_kargs, and stale-gen rejection");
	return 0;
}
