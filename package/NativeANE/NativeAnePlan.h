/* SPDX-License-Identifier: BSD-2-Clause-Patent */
#ifndef NATIVE_ANE_PLAN_H
#define NATIVE_ANE_PLAN_H

#include <stdint.h>
#include <stddef.h>

#define NATIVE_ANE_PLAN_MAGIC         0x454E414EU /* "NANE" */
#define NATIVE_ANE_PLAN_VERSION       1U
#define NATIVE_ANE_STORAGE_WEIGHTS    1U
#define NATIVE_ANE_INPUT_UNUSED       UINT32_MAX

/* All multibyte fields use little-endian encoding. */
struct native_ane_plan_header_v1 {
	uint32_t magic;
	uint32_t version;
	uint32_t header_size;
	uint32_t total_size;
	uint32_t target_id;
	uint32_t flags;
	uint32_t op_count;
	uint32_t tensor_count;
	uint32_t ops_offset;
	uint32_t tensors_offset;
	uint32_t weights_offset;
	uint32_t weights_size;
	uint32_t scratch_size;
	uint8_t content_hash[32];
};

struct native_ane_tensor_v1 {
	uint32_t dtype;
	uint32_t rank;
	uint32_t dims[4];
	uint32_t byte_offset;
	uint32_t byte_size;
	uint32_t storage_kind;
};

struct native_ane_op_v1 {
	uint32_t opcode;
	uint32_t flags;
	uint32_t input[4];
	uint32_t output;
	uint32_t attr_offset;
	uint32_t attr_size;
};

#define NATIVE_ANE_ASSERT_OFFSET(type, field, offset) \
	_Static_assert(offsetof(struct type, field) == (offset), \
	               #type "." #field " offset mismatch")

_Static_assert(sizeof(struct native_ane_plan_header_v1) == 84U,
               "native_ane_plan_header_v1 size mismatch");
NATIVE_ANE_ASSERT_OFFSET(native_ane_plan_header_v1, magic,           0U);
NATIVE_ANE_ASSERT_OFFSET(native_ane_plan_header_v1, version,         4U);
NATIVE_ANE_ASSERT_OFFSET(native_ane_plan_header_v1, header_size,     8U);
NATIVE_ANE_ASSERT_OFFSET(native_ane_plan_header_v1, total_size,     12U);
NATIVE_ANE_ASSERT_OFFSET(native_ane_plan_header_v1, target_id,      16U);
NATIVE_ANE_ASSERT_OFFSET(native_ane_plan_header_v1, flags,          20U);
NATIVE_ANE_ASSERT_OFFSET(native_ane_plan_header_v1, op_count,       24U);
NATIVE_ANE_ASSERT_OFFSET(native_ane_plan_header_v1, tensor_count,   28U);
NATIVE_ANE_ASSERT_OFFSET(native_ane_plan_header_v1, ops_offset,     32U);
NATIVE_ANE_ASSERT_OFFSET(native_ane_plan_header_v1, tensors_offset, 36U);
NATIVE_ANE_ASSERT_OFFSET(native_ane_plan_header_v1, weights_offset, 40U);
NATIVE_ANE_ASSERT_OFFSET(native_ane_plan_header_v1, weights_size,   44U);
NATIVE_ANE_ASSERT_OFFSET(native_ane_plan_header_v1, scratch_size,   48U);
NATIVE_ANE_ASSERT_OFFSET(native_ane_plan_header_v1, content_hash,   52U);

_Static_assert(sizeof(struct native_ane_tensor_v1) == 36U,
               "native_ane_tensor_v1 size mismatch");
NATIVE_ANE_ASSERT_OFFSET(native_ane_tensor_v1, dtype,         0U);
NATIVE_ANE_ASSERT_OFFSET(native_ane_tensor_v1, rank,          4U);
NATIVE_ANE_ASSERT_OFFSET(native_ane_tensor_v1, dims,          8U);
NATIVE_ANE_ASSERT_OFFSET(native_ane_tensor_v1, byte_offset,  24U);
NATIVE_ANE_ASSERT_OFFSET(native_ane_tensor_v1, byte_size,    28U);
NATIVE_ANE_ASSERT_OFFSET(native_ane_tensor_v1, storage_kind, 32U);

_Static_assert(sizeof(struct native_ane_op_v1) == 36U,
               "native_ane_op_v1 size mismatch");
NATIVE_ANE_ASSERT_OFFSET(native_ane_op_v1, opcode,       0U);
NATIVE_ANE_ASSERT_OFFSET(native_ane_op_v1, flags,        4U);
NATIVE_ANE_ASSERT_OFFSET(native_ane_op_v1, input,        8U);
NATIVE_ANE_ASSERT_OFFSET(native_ane_op_v1, output,      24U);
NATIVE_ANE_ASSERT_OFFSET(native_ane_op_v1, attr_offset, 28U);
NATIVE_ANE_ASSERT_OFFSET(native_ane_op_v1, attr_size,   32U);

#undef NATIVE_ANE_ASSERT_OFFSET

/* Bytewise loads support unaligned buffers on either host byte order. */
static inline uint32_t
native_ane_read_le32(const unsigned char *p)
{
	return (uint32_t)p[0] |
	       ((uint32_t)p[1] << 8) |
	       ((uint32_t)p[2] << 16) |
	       ((uint32_t)p[3] << 24);
}

static inline int
native_ane_range_valid(uint32_t offset, uint32_t size, uint32_t limit)
{
	return offset <= limit && size <= limit - offset;
}

static inline int
native_ane_table_valid(uint32_t offset, uint32_t count,
                       size_t entry_size, uint32_t limit)
{
	return offset <= limit && entry_size != 0U &&
	       count <= (limit - offset) / entry_size;
}

static inline int
native_ane_plan_error(const char **err_out, const char *message)
{
	if (err_out != NULL)
		*err_out = message;
	return -22; /* -EINVAL */
}

#define NATIVE_ANE_FIELD(p, type, field) \
	native_ane_read_le32((p) + offsetof(struct type, field))

static inline int
native_ane_plan_validate(const void *buf, size_t len, const char **err_out)
{
	const unsigned char *base = (const unsigned char *)buf;
	uint32_t header_size, total_size;
	uint32_t op_count, tensor_count;
	uint32_t ops_offset, tensors_offset;
	uint32_t weights_offset, weights_size;
	uint32_t i;

	if (err_out != NULL)
		*err_out = NULL;

	if (buf == NULL)
		return native_ane_plan_error(err_out, "null buffer");

	if (len < sizeof(struct native_ane_plan_header_v1))
		return native_ane_plan_error(err_out, "truncated header");

#define NATIVE_ANE_HEADER(field) \
	NATIVE_ANE_FIELD(base, native_ane_plan_header_v1, field)

	if (NATIVE_ANE_HEADER(magic) != NATIVE_ANE_PLAN_MAGIC)
		return native_ane_plan_error(err_out, "invalid magic");

	if (NATIVE_ANE_HEADER(version) != NATIVE_ANE_PLAN_VERSION)
		return native_ane_plan_error(err_out, "unsupported version");

	header_size = NATIVE_ANE_HEADER(header_size);
	total_size = NATIVE_ANE_HEADER(total_size);

	if (header_size != sizeof(struct native_ane_plan_header_v1))
		return native_ane_plan_error(err_out, "invalid header size");

	if (total_size < header_size || total_size > len)
		return native_ane_plan_error(err_out, "invalid total size");

	op_count = NATIVE_ANE_HEADER(op_count);
	tensor_count = NATIVE_ANE_HEADER(tensor_count);
	ops_offset = NATIVE_ANE_HEADER(ops_offset);
	tensors_offset = NATIVE_ANE_HEADER(tensors_offset);
	weights_offset = NATIVE_ANE_HEADER(weights_offset);
	weights_size = NATIVE_ANE_HEADER(weights_size);

#undef NATIVE_ANE_HEADER

	if (!native_ane_table_valid(ops_offset, op_count,
	                            sizeof(struct native_ane_op_v1),
	                            total_size))
		return native_ane_plan_error(err_out, "invalid ops table");

	if (!native_ane_table_valid(tensors_offset, tensor_count,
	                            sizeof(struct native_ane_tensor_v1),
	                            total_size))
		return native_ane_plan_error(err_out, "invalid tensors table");

	if (!native_ane_range_valid(weights_offset, weights_size, total_size))
		return native_ane_plan_error(err_out, "invalid weights range");

	for (i = 0U; i < tensor_count; ++i) {
		const unsigned char *t = base + tensors_offset +
		    (size_t)i * sizeof(struct native_ane_tensor_v1);

#define NATIVE_ANE_TENSOR(field) \
	NATIVE_ANE_FIELD(t, native_ane_tensor_v1, field)

		if (NATIVE_ANE_TENSOR(rank) > 4U)
			return native_ane_plan_error(err_out,
			                             "invalid tensor rank");

		if (NATIVE_ANE_TENSOR(storage_kind) == NATIVE_ANE_STORAGE_WEIGHTS &&
		    !native_ane_range_valid(NATIVE_ANE_TENSOR(byte_offset),
		                            NATIVE_ANE_TENSOR(byte_size),
		                            weights_size))
			return native_ane_plan_error(err_out,
			                             "invalid weight tensor range");

#undef NATIVE_ANE_TENSOR
	}

	for (i = 0U; i < op_count; ++i) {
		const unsigned char *op = base + ops_offset +
		    (size_t)i * sizeof(struct native_ane_op_v1);
		uint32_t k;

#define NATIVE_ANE_OP(field) \
	NATIVE_ANE_FIELD(op, native_ane_op_v1, field)

		for (k = 0U; k < 4U; ++k) {
			uint32_t input = native_ane_read_le32(
			    op + offsetof(struct native_ane_op_v1, input) +
			    (size_t)k * sizeof(uint32_t));

			if (input != NATIVE_ANE_INPUT_UNUSED &&
			    input >= tensor_count)
				return native_ane_plan_error(err_out,
				                             "invalid op input");
		}

		if (NATIVE_ANE_OP(output) >= tensor_count)
			return native_ane_plan_error(err_out,
			                             "invalid op output");

		if (!native_ane_range_valid(NATIVE_ANE_OP(attr_offset),
		                            NATIVE_ANE_OP(attr_size),
		                            total_size))
			return native_ane_plan_error(err_out,
			                             "invalid op attribute range");

#undef NATIVE_ANE_OP
	}

	return 0;
}

#undef NATIVE_ANE_FIELD

#endif /* NATIVE_ANE_PLAN_H */
