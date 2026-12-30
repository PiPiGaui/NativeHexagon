/* SPDX-License-Identifier: BSD-2-Clause-Patent */
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "NativeAneBackend.h"
#include "NativeAnePlan.h"

#define QCOM_HTP_MAX_OPS       64U
#define QCOM_HTP_EXEC_OPS_SC   UINT32_C(0x03030100)
#define QCOM_HTP_OUTPUT_REF    UINT32_C(0x80000000)

#define QCOM_HTP_ENOMEM        12
#define QCOM_HTP_EINVAL        22
#define QCOM_HTP_EOVERFLOW     75
#define QCOM_HTP_ENOTSUP       95
#define QCOM_HTP_ESTALE        116

struct qcom_htp_op {
	uint32_t op, x, w, y, m, n, k, ih, iw, r, s, t, p;
	float a;
};
_Static_assert(sizeof(struct qcom_htp_op) == 56U, "QcomHtp Op ABI");

struct baldur_cdsp_karg {
	void    *ptr;
	uint32_t len;
	bool     is_dma;
	uint32_t dma_iova;
	uint32_t dma_span;
};

struct qcom_htp_transport {
	void    *session;
	uint32_t skel_handle;
	uint32_t target_arch;
	uint32_t workers;
	int (*invoke_kargs)(void *sess, uint32_t handle, uint32_t sc,
	                    struct baldur_cdsp_karg *args, uint32_t nbufs,
	                    uint32_t timeout_ms, int32_t *dsp_rv);
	uint64_t (*now_ns)(void);
};

struct qcom_htp_ctx {
	struct qcom_htp_transport t;
	uint64_t gen;
};

struct qcom_htp_model {
	uint32_t ops_bytes;
	uint32_t op_count;
	uint32_t x_bytes, w_bytes, y_bytes;
	struct qcom_htp_op ops[];
};

static int qcom_htp_probe(void *dev, struct native_ane_caps *caps)
{
	const struct qcom_htp_transport *t = dev;
	if (!t || !t->session || !t->invoke_kargs || !caps)
		return -QCOM_HTP_EINVAL;

	memset(caps, 0, sizeof(*caps));
	caps->abi_version  = NATIVE_ANE_BACKEND_ABI_VERSION;
	caps->target_arch  = t->target_arch;
	caps->vector_bytes = 128U;
	caps->workers      = t->workers;
	caps->max_ops      = QCOM_HTP_MAX_OPS;
	caps->max_k        = 8192U;
	caps->op_mask = (1ULL << NATIVE_ANE_OP_ADD) |
	                (1ULL << NATIVE_ANE_OP_MUL) |
	                (1ULL << NATIVE_ANE_OP_RELU) |
	                (1ULL << NATIVE_ANE_OP_LAYERNORM) |
	                (1ULL << NATIVE_ANE_OP_RMSNORM) |
	                (1ULL << NATIVE_ANE_OP_SOFTMAX) |
	                (1ULL << NATIVE_ANE_OP_SILU) |
	                (1ULL << NATIVE_ANE_OP_GELU);
	return 0;
}

static int qcom_htp_open(void *dev, void **ctx_out)
{
	const struct qcom_htp_transport *t = dev;
	struct qcom_htp_ctx *ctx;
	if (!ctx_out) return -QCOM_HTP_EINVAL;
	*ctx_out = NULL;
	if (!t || !t->session || !t->invoke_kargs)
		return -QCOM_HTP_EINVAL;
	ctx = malloc(sizeof(*ctx));
	if (!ctx) return -QCOM_HTP_ENOMEM;
	ctx->t = *t;
	ctx->gen = 1ULL;
	*ctx_out = ctx;
	return 0;
}

static void qcom_htp_close(void *opaque) { free(opaque); }

static int qcom_htp_opcode_supported(uint32_t opcode)
{
	switch (opcode) {
	case NATIVE_ANE_OP_ADD:
	case NATIVE_ANE_OP_MUL:
	case NATIVE_ANE_OP_RELU:
	case NATIVE_ANE_OP_LAYERNORM:
	case NATIVE_ANE_OP_RMSNORM:
	case NATIVE_ANE_OP_SOFTMAX:
	case NATIVE_ANE_OP_SILU:
	case NATIVE_ANE_OP_GELU:
		return 1;
	default:
		return 0;
	}
}

/* Direct-plan v1 uses two external FP16 buffers (X=0, W=1).
 * Only X can refer to an earlier result. The DSP interprets W as
 * an offset into the external weight buffer, never as a result ID. */
static int qcom_htp_tensor_ok(const struct native_ane_tensor_v1 *t, uint32_t k)
{
	return t->dtype == 0U && t->storage_kind == 0U && !t->byte_offset &&
	       t->rank == 1U && t->dims[0] == k && t->byte_size == 2U * k;
}

static int qcom_htp_lower_plan(const void *plan_buf, size_t plan_len,
                               uint32_t target_arch,
                               struct qcom_htp_op *ops_out, uint32_t max_ops,
                               uint32_t *op_count_out, uint32_t *ops_bytes_out)
{
	const unsigned char *base = plan_buf;
	struct native_ane_plan_header_v1 hdr;
	const char *err = NULL;
	uint32_t outputs[QCOM_HTP_MAX_OPS];
	uint32_t out_offsets[QCOM_HTP_MAX_OPS];
	uint64_t cur_offset = 0ULL;
	uint32_t i;
	int rc;

	if (!plan_buf || !ops_out || !op_count_out || !ops_bytes_out)
		return -QCOM_HTP_EINVAL;
	if (max_ops == 0U || max_ops > QCOM_HTP_MAX_OPS)
		return -QCOM_HTP_EINVAL;

	rc = native_ane_plan_validate(plan_buf, plan_len, &err);
	if (rc) return rc;
	if (plan_len < sizeof(hdr)) return -QCOM_HTP_EINVAL;

	memcpy(&hdr, base, sizeof(hdr));
	if (hdr.op_count == 0U || hdr.op_count > max_ops)
		return -QCOM_HTP_EINVAL;
	if (hdr.target_id != target_arch)
		return -QCOM_HTP_ENOTSUP;

	if (hdr.flags || hdr.weights_size || hdr.tensor_count < 2U)
		return -QCOM_HTP_ENOTSUP;
	memset(ops_out, 0, (size_t)hdr.op_count * sizeof(struct qcom_htp_op));

	for (i = 0U; i < hdr.op_count; ++i) {
		struct native_ane_op_v1 src;
		struct native_ane_tensor_v1 out;
		struct qcom_htp_op *dst = &ops_out[i];
		uint32_t j;

		memcpy(&src, base + hdr.ops_offset + (size_t)i * sizeof(src), sizeof(src));
		if (!qcom_htp_opcode_supported(src.opcode)) return -QCOM_HTP_ENOTSUP;
		if (src.output >= hdr.tensor_count) return -QCOM_HTP_EINVAL;

		memcpy(&out, base + hdr.tensors_offset + (size_t)src.output * sizeof(out), sizeof(out));
		const uint32_t k = out.dims[0];
		if (!k || k > 8192U || !qcom_htp_tensor_ok(&out, k) ||
		    src.flags || src.output == 0U || src.input[0] == NATIVE_ANE_INPUT_UNUSED ||
		    src.input[2] != NATIVE_ANE_INPUT_UNUSED || src.input[3] != NATIVE_ANE_INPUT_UNUSED)
			return -QCOM_HTP_ENOTSUP;
		for (j = 0; j < i; ++j)
			if (src.output == outputs[j]) return -QCOM_HTP_EINVAL;

		const int norm = src.opcode == NATIVE_ANE_OP_LAYERNORM ||
		                 src.opcode == NATIVE_ANE_OP_RMSNORM;
		const int needs_w = norm || src.opcode == NATIVE_ANE_OP_ADD ||
		                    src.opcode == NATIVE_ANE_OP_MUL;
		if (norm) {
			/* One positive FP32 epsilon, followed separately by packed gamma/beta in W. */
			if (src.attr_size != sizeof(dst->a)) return -QCOM_HTP_EINVAL;
			memcpy(&dst->a, base + src.attr_offset, sizeof(dst->a));
			if (!(dst->a > 0.0f) || !__builtin_isfinite(dst->a)) return -QCOM_HTP_EINVAL;
		} else if (src.attr_size) return -QCOM_HTP_ENOTSUP;
		if (needs_w) {
			struct native_ane_tensor_v1 weight;
			if (src.input[1] != 1U || src.output == 1U) return -QCOM_HTP_ENOTSUP;
			for (j = 0; j < i; ++j)
				if (outputs[j] == 1U) return -QCOM_HTP_ENOTSUP;
			memcpy(&weight, base + hdr.tensors_offset + sizeof(weight), sizeof(weight));
			if (!qcom_htp_tensor_ok(&weight, src.opcode == NATIVE_ANE_OP_LAYERNORM ? 2U*k : k))
				return -QCOM_HTP_EINVAL;
		} else if (src.input[1] != 1U && src.input[1] != NATIVE_ANE_INPUT_UNUSED)
			return -QCOM_HTP_ENOTSUP;
		struct native_ane_tensor_v1 input;
		memcpy(&input, base + hdr.tensors_offset + (size_t)src.input[0] * sizeof(input), sizeof(input));
		if (!qcom_htp_tensor_ok(&input, k)) return -QCOM_HTP_EINVAL;
		if (src.input[0] != 0U) {
			for (j = 0; j < i && outputs[j] != src.input[0]; ++j) {}
			if (j == i) return -QCOM_HTP_ENOTSUP;
			dst->x = QCOM_HTP_OUTPUT_REF | out_offsets[j];
		}
		/* exec_plan requires 128-byte alignment of intermediate offsets. */
		cur_offset = (cur_offset + 127U) & ~UINT64_C(127);
		dst->op = src.opcode;
		dst->m = dst->n = 1U;
		dst->k = k;
		dst->y = (uint32_t)cur_offset;

		outputs[i] = src.output;
		out_offsets[i] = (uint32_t)cur_offset;
		cur_offset += out.byte_size;
	}

	*op_count_out = hdr.op_count;
	*ops_bytes_out = hdr.op_count * (uint32_t)sizeof(struct qcom_htp_op);
	return 0;
}

static int qcom_htp_prepare(void *opaque, const void *plan_buf,
                            size_t plan_len, void **model_out)
{
	const struct qcom_htp_ctx *ctx = opaque;
	struct qcom_htp_op lowered[QCOM_HTP_MAX_OPS];
	uint32_t op_count = 0U, ops_bytes = 0U;
	struct qcom_htp_model *model;
	int rc;

	if (!model_out) return -QCOM_HTP_EINVAL;
	*model_out = NULL;
	if (!ctx || !plan_buf) return -QCOM_HTP_EINVAL;

	rc = qcom_htp_lower_plan(plan_buf, plan_len, ctx->t.target_arch,
	                         lowered, QCOM_HTP_MAX_OPS, &op_count, &ops_bytes);
	if (rc) return rc;

	model = malloc(sizeof(*model) + ops_bytes);
	if (!model) return -QCOM_HTP_ENOMEM;
	model->ops_bytes = ops_bytes;
	model->op_count = op_count;
	model->x_bytes = lowered[0].k * 2U;
	model->w_bytes = 0U;
	for (uint32_t i = 0; i < op_count; ++i) {
		uint32_t op = lowered[i].op;
		if (op == NATIVE_ANE_OP_LAYERNORM) model->w_bytes = 4U * lowered[i].k;
		else if ((op == NATIVE_ANE_OP_ADD || op == NATIVE_ANE_OP_MUL ||
		          op == NATIVE_ANE_OP_RMSNORM) && model->w_bytes < 2U * lowered[i].k)
			model->w_bytes = 2U * lowered[i].k;
	}
	model->y_bytes = lowered[op_count - 1U].y + 2U * lowered[op_count - 1U].k;
	memcpy(model->ops, lowered, ops_bytes);

	*model_out = model;
	return 0;
}

static void qcom_htp_release_model(void *opaque, void *model)
{
	(void)opaque;
	free(model);
}

static int qcom_htp_buffer_arg(struct baldur_cdsp_karg *arg,
                               const struct native_ane_buffer *buf)
{
	if (!buf || buf->size == 0U || (!buf->cpu_va && buf->handle == 0U))
		return -QCOM_HTP_EINVAL;
	if (buf->handle && (!buf->gpu_or_iova || buf->gpu_or_iova > UINT32_MAX ||
	    buf->size - 1U > UINT32_MAX - buf->gpu_or_iova)) return -QCOM_HTP_EOVERFLOW;
	if (buf->handle && (buf->gpu_or_iova & 4095U)) return -QCOM_HTP_EINVAL;
	if (buf->size > UINT32_MAX - (buf->handle ? 4095U : 0U))
		return -QCOM_HTP_EOVERFLOW;

	arg->ptr      = buf->cpu_va;
	arg->len      = (uint32_t)buf->size;
	arg->is_dma   = (buf->handle != 0U);
	arg->dma_iova = arg->is_dma ? (uint32_t)buf->gpu_or_iova : 0U;
	arg->dma_span = arg->is_dma ? ((arg->len + 4095U) & ~4095U) : 0U;
	return 0;
}

static int qcom_htp_submit(void *opaque, void *model_ptr,
                           struct native_ane_job *job)
{
	struct qcom_htp_ctx *ctx = opaque;
	struct qcom_htp_model *model = model_ptr;
	struct baldur_cdsp_karg args[4] = { {0} };
	uint64_t start_ns = 0ULL, latency_ns = 0ULL;
	int32_t dsp_rv = 0;
	int rc;

	if (!ctx || !model || !job) return -QCOM_HTP_EINVAL;
	if (job->generation != ctx->gen || job->completed != 0) return -QCOM_HTP_ESTALE;
	if (job->input_count < 1U || job->input_count > 2U || job->output_count != 1U || !job->inputs || !job->outputs)
		return -QCOM_HTP_EINVAL;

	if (job->timeout_ms > UINT32_MAX) return -QCOM_HTP_EOVERFLOW;
	if (job->inputs[0].size < model->x_bytes || job->outputs[0].size < model->y_bytes ||
	    (model->w_bytes && (job->input_count != 2U || job->inputs[1].size < model->w_bytes)))
		return -QCOM_HTP_EINVAL;
	args[0].ptr = model->ops;
	args[0].len = model->ops_bytes;
	rc = qcom_htp_buffer_arg(&args[1], &job->inputs[0]);
	if (rc) return rc;
	rc = qcom_htp_buffer_arg(&args[2], &job->inputs[job->input_count > 1U ? 1U : 0U]);
	if (rc) return rc;
	rc = qcom_htp_buffer_arg(&args[3], &job->outputs[0]);
	if (rc) return rc;

	if (ctx->t.now_ns) start_ns = ctx->t.now_ns();
	rc = ctx->t.invoke_kargs(ctx->t.session, ctx->t.skel_handle,
	                         QCOM_HTP_EXEC_OPS_SC, args, 4U,
	                         (uint32_t)job->timeout_ms, &dsp_rv);
	if (ctx->t.now_ns) {
		const uint64_t end_ns = ctx->t.now_ns();
		if (end_ns >= start_ns) latency_ns = end_ns - start_ns;
	}
	return native_ane_job_complete(job, ctx->gen, rc ? rc : dsp_rv, latency_ns);
}

static int qcom_htp_cancel(void *opaque, struct native_ane_job *job)
{
	struct qcom_htp_ctx *ctx = opaque;
	return ctx ? native_ane_job_complete(job, ctx->gen, -125, 0ULL) : -QCOM_HTP_EINVAL;
}

static int qcom_htp_recover(void *opaque, uint64_t *new_generation)
{
	struct qcom_htp_ctx *ctx = opaque;
	if (!ctx || !new_generation) return -QCOM_HTP_EINVAL;
	*new_generation = ++ctx->gen;
	return 0;
}

static const struct native_ane_backend_ops qcom_htp_backend_ops = {
	.abi_version = NATIVE_ANE_BACKEND_ABI_VERSION,
	.struct_size = (uint32_t)sizeof(struct native_ane_backend_ops),
	.name        = "qcom-htp",
	.probe       = qcom_htp_probe,
	.open        = qcom_htp_open,
	.close       = qcom_htp_close,
	.prepare     = qcom_htp_prepare,
	.release     = qcom_htp_release_model,
	.submit      = qcom_htp_submit,
	.cancel      = qcom_htp_cancel,
	.recover     = qcom_htp_recover,
};

const struct native_ane_backend_ops *native_ane_qcom_htp_backend(void);
const struct native_ane_backend_ops *native_ane_qcom_htp_backend(void)
{
	return &qcom_htp_backend_ops;
}
