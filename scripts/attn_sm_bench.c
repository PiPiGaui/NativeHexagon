/*
 * attn_sm_bench.c
 *
 * Standalone Hexagon v73 HTP softmax and attention benchmark.
 *
 * Build on macOS arm64:
 *   clang -std=c11 -O3 -Wall -Wextra -Werror -arch arm64 \
 *       attn_sm_bench.c -o attn_sm_bench -lcdsprpc -lm
 *
 * Add the appropriate library search path for the FastRPC runtime.
 *
 * EXEC_OPS buffer layout assumed by this benchmark:
 *   pra[0]  Input   One Op descriptor
 *   pra[1]  Input   FP32 X (softmax input or attention queries)
 *   pra[2]  Input   FP32 W (attention keys followed by values)
 *   pra[3]  Output  FP32 Y
 *
 * Tensor layout:
 *   SM      X[m][n][k], Y[m][n][k], softmax over k
 *   ATTN    Q[m][k], K[n][k], V[n][k], Y[m][k]
 *   CAUSAL  Same as ATTN, with key positions j > i masked
 *
 * Each invocation uses one descriptor and zero buffer offsets.
 * SM supplies a zero-filled dummy W buffer.
 *
 * The supplied ABI does not specify tensor packing, element types,
 * or causal-mask alignment. The assumptions above must match the
 * implementation of libbaldur_htp_skel.so.
 */

#define _POSIX_C_SOURCE 200809L

#include <float.h>
#include <inttypes.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    uint32_t op, x, w, y, m, n, k, ih, iw, r, s, t, p;
    float a;
} Op;

_Static_assert(sizeof(Op) == 56, "Unexpected Op ABI size");
_Static_assert(offsetof(Op, a) == 52, "Unexpected Op ABI layout");
_Static_assert(sizeof(float) == 4, "FP32 is required");
_Static_assert(sizeof(__fp16) == 2, "FP16 is required");
_Static_assert(sizeof(void *) == 8, "64-bit ABI is required");

enum {
    SM = 11u,
    ATTN = 17u,
    CAUSAL = 18u
};

#define EXEC_OPS_SC UINT32_C(0x03030100)

typedef struct {
    void *pv;
    size_t nLen;
} remote_buf;

typedef union {
    remote_buf buf;
    uint64_t h;
} remote_arg;

_Static_assert(sizeof(remote_buf) == 16, "Unexpected remote_buf ABI");
_Static_assert(sizeof(remote_arg) == 16, "Unexpected remote_arg ABI");

extern int remote_handle64_open(const char *name, uint64_t *ph);
extern int remote_handle64_close(uint64_t h);
extern int remote_handle64_invoke(uint64_t h, uint32_t sc,
                                  remote_arg *pra);
extern void *rpcmem_alloc(int heapid, uint32_t flags, int size);
extern void rpcmem_free(void *po);
extern int remote_session_control(uint32_t req, void *data,
                                  uint32_t datalen);

#define SKEL_URI                                                     \
    "file:///libbaldur_htp_skel.so?"                                 \
    "baldur_htp_skel_handle_invoke&_modver=1.0&_dom=cdsp"

enum {
    RPCMEM_HEAP_ID_SYSTEM = 25,
    RPCMEM_DEFAULT_FLAGS = 1,
    WARMUP_ITERS = 3,
    TIMED_ITERS = 20
};

#define SM_TOLERANCE   1.0e-2f
#define ATTN_TOLERANCE 2.0e-2f
#define PRNG_SEED      UINT32_C(0x6d2b79f5)

typedef struct {
    uint32_t op;
    uint32_t m;
    uint32_t n;
    uint32_t k;
    float scale;
} TestCase;

typedef struct {
    Op *desc;
    __fp16 *x;
    __fp16 *w;
    __fp16 *y;
    float *ref;
    float *scratch;
    size_t x_count;
    size_t w_count;
    size_t y_count;
    remote_arg args[4];
} Buffers;

typedef struct {
    double avg_us;
    double min_us;
    float max_abs_err;
    size_t worst_index;
    float worst_actual;
    float worst_expected;
} Result;

static const char *op_name(uint32_t op)
{
    switch (op) {
    case SM:
        return "SM";
    case ATTN:
        return "ATTN";
    case CAUSAL:
        return "CAUSAL";
    default:
        return "UNKNOWN";
    }
}

static uint32_t prng_next(uint32_t *state)
{
    uint32_t x = *state;

    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;

    *state = x;
    return x;
}

static float prng_float(uint32_t *state)
{
    const uint32_t bits = prng_next(state) >> 8;

    return (float)bits * (2.0f / 16777215.0f) - 1.0f;
}

static void fill_random(__fp16 *dst, size_t count, uint32_t *state)
{
    for (size_t i = 0; i < count; ++i) {
        dst[i] = (__fp16)prng_float(state);
    }
}

static void fill_nan(__fp16 *dst, size_t count)
{
    for (size_t i = 0; i < count; ++i) {
        dst[i] = (__fp16)NAN;
    }
}

static void *alloc_rpc_bytes(size_t bytes)
{
    if (bytes == 0 || bytes > (size_t)INT32_MAX) {
        return NULL;
    }

    return rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM,
                        (uint32_t)RPCMEM_DEFAULT_FLAGS,
                        (int)bytes);
}

static void set_remote_buffer(remote_arg *arg, void *ptr, size_t bytes)
{
    arg->buf.pv = ptr;
    arg->buf.nLen = bytes;
}

static void free_buffers(Buffers *b)
{
    if (b->desc != NULL) {
        rpcmem_free(b->desc);
    }

    if (b->x != NULL) {
        rpcmem_free(b->x);
    }

    if (b->w != NULL) {
        rpcmem_free(b->w);
    }

    if (b->y != NULL) {
        rpcmem_free(b->y);
    }

    free(b->ref);
    free(b->scratch);

    memset(b, 0, sizeof(*b));
}

static int init_buffers(Buffers *b, const TestCase *tc,
                        uint32_t *prng_state)
{
    const size_t m = (size_t)tc->m;
    const size_t n = (size_t)tc->n;
    const size_t k = (size_t)tc->k;
    size_t scratch_count;

    memset(b, 0, sizeof(*b));

    if (m == 0 || n == 0 || k == 0) {
        return -1;
    }

    /*
     * All dimensions come from the fixed test table below. Check the
     * products before calculating tensor sizes for the RPC allocator.
     */
    const size_t max_elements = (size_t)INT32_MAX / sizeof(float);

    if (m > max_elements / k || n > max_elements / k) {
        return -1;
    }

    if (tc->op == SM) {
        if (m * k > max_elements / n) {
            return -1;
        }

        b->x_count = m * n * k;
        b->w_count = 1;
        b->y_count = b->x_count;
        scratch_count = 0;
    } else if (tc->op == ATTN || tc->op == CAUSAL) {
        if (n * k > max_elements / 2u) {
            return -1;
        }

        b->x_count = m * k;
        b->w_count = 2u * n * k;
        b->y_count = m * k;
        scratch_count = n;
    } else {
        return -1;
    }

    const size_t x_bytes = b->x_count * sizeof(__fp16);
    const size_t w_bytes = b->w_count * sizeof(__fp16);
    const size_t y_bytes = b->y_count * sizeof(__fp16);

    b->desc = alloc_rpc_bytes(sizeof(*b->desc));
    b->x = alloc_rpc_bytes(x_bytes);
    b->w = alloc_rpc_bytes(w_bytes);
    b->y = alloc_rpc_bytes(y_bytes);
    b->ref = malloc(b->y_count * sizeof(float));

    if (scratch_count != 0) {
        b->scratch = malloc(scratch_count * sizeof(float));
    }

    if (b->desc == NULL || b->x == NULL || b->w == NULL ||
        b->y == NULL || b->ref == NULL ||
        (scratch_count != 0 && b->scratch == NULL)) {
        free_buffers(b);
        return -1;
    }

    *b->desc = (Op){
        .op = tc->op,
        .x = 0,
        .w = 0,
        .y = 0,
        .m = tc->m,
        .n = tc->n,
        .k = tc->k,
        .ih = 0,
        .iw = 0,
        .r = 0,
        .s = 0,
        .t = 0,
        .p = 0,
        .a = tc->scale
    };

    fill_random(b->x, b->x_count, prng_state);

    if (tc->op == SM) {
        memset(b->w, 0, w_bytes);
    } else {
        fill_random(b->w, b->w_count, prng_state);
    }

    /*
     * Poison output so that an incomplete write cannot accidentally
     * pass verification.
     */
    fill_nan(b->y, b->y_count);

    set_remote_buffer(&b->args[0], b->desc, sizeof(*b->desc));
    set_remote_buffer(&b->args[1], b->x, x_bytes);
    set_remote_buffer(&b->args[2], b->w, w_bytes);
    set_remote_buffer(&b->args[3], b->y, y_bytes);

    return 0;
}

/*
 * Numerically stable FP32 softmax.
 * Input and output may refer to the same array.
 */
static void softmax_row_fp32(const float *x, float *y, size_t count)
{
    float max_value = x[0];

    for (size_t i = 1; i < count; ++i) {
        if (x[i] > max_value) {
            max_value = x[i];
        }
    }

    float sum = 0.0f;

    for (size_t i = 0; i < count; ++i) {
        const float e = expf(x[i] - max_value);

        y[i] = e;
        sum += e;
    }

    const float inv_sum = 1.0f / sum;

    for (size_t i = 0; i < count; ++i) {
        y[i] *= inv_sum;
    }
}

static void reference_softmax(const TestCase *tc, const Buffers *b)
{
    const size_t rows = (size_t)tc->m * (size_t)tc->n;
    const size_t k = (size_t)tc->k;

    for (size_t row = 0; row < rows; ++row) {
        const size_t offset = row * k;
        for (size_t d = 0; d < k; ++d) b->ref[offset + d] = (float)b->x[offset + d];
        softmax_row_fp32(b->ref + offset, b->ref + offset, k);
    }
}

/*
 * FP32 scaled dot-product attention:
 *
 *   scores[i][j] = scale * dot(Q[i], K[j])
 *   weights[i]   = softmax(scores[i])
 *   Y[i][d]      = sum_j weights[i][j] * V[j][d]
 *
 * For CAUSAL, only keys with j <= i participate in the softmax
 * and weighted sum.
 */
static void reference_attention(const TestCase *tc, const Buffers *b)
{
    const size_t m = (size_t)tc->m;
    const size_t n = (size_t)tc->n;
    const size_t k = (size_t)tc->k;
    const __fp16 *q = b->x;
    const __fp16 *keys = b->w;
    const __fp16 *values = b->w + n * k;
    float *scores = b->scratch;

    for (size_t i = 0; i < m; ++i) {
        const __fp16 *q_row = q + i * k;
        float *out = b->ref + i * k;
        size_t valid_keys = n;

        if (tc->op == CAUSAL) {
            valid_keys = (n >= m) ? (n - m + i + 1u) : (i + 1u);
            if (valid_keys > n) valid_keys = n;
        }

        for (size_t j = 0; j < valid_keys; ++j) {
            const __fp16 *key_row = keys + j * k;
            float dot = 0.0f;

            for (size_t d = 0; d < k; ++d) {
                dot += (float)q_row[d] * (float)key_row[d];
            }

            scores[j] = dot * tc->scale;
        }

        softmax_row_fp32(scores, scores, valid_keys);

        for (size_t d = 0; d < k; ++d) {
            float sum = 0.0f;

            for (size_t j = 0; j < valid_keys; ++j) {
                sum += scores[j] * (float)values[j * k + d];
            }

            out[d] = sum;
        }
    }
}

static void compute_reference(const TestCase *tc, const Buffers *b)
{
    if (tc->op == SM) {
        reference_softmax(tc, b);
    } else {
        reference_attention(tc, b);
    }
}

static uint64_t monotonic_ns(void)
{
    struct timespec ts;

    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        perror("clock_gettime");
        exit(EXIT_FAILURE);
    }

    return (uint64_t)ts.tv_sec * UINT64_C(1000000000) +
           (uint64_t)ts.tv_nsec;
}

static int invoke_ops(uint64_t handle, Buffers *b)
{
    return remote_handle64_invoke(handle, EXEC_OPS_SC, b->args);
}

static void update_accuracy(const Buffers *b, Result *result)
{
    for (size_t i = 0; i < b->y_count; ++i) {
        const float actual = (float)b->y[i];
        const float expected = b->ref[i];
        float err;

        if (!isfinite(actual) || !isfinite(expected)) {
            err = INFINITY;
        } else {
            err = fabsf(actual - expected);
        }

        if (err > result->max_abs_err) {
            result->max_abs_err = err;
            result->worst_index = i;
            result->worst_actual = actual;
            result->worst_expected = expected;
        }
    }
}

static void print_case_prefix(const TestCase *tc)
{
    printf("%-8s %5" PRIu32 " %5" PRIu32 " %6" PRIu32 " ",
           op_name(tc->op), tc->m, tc->n, tc->k);
}

static int run_benchmark(uint64_t handle, const TestCase *tc,
                         uint32_t *prng_state)
{
    Buffers b;
    Result result = {0};
    uint64_t total_ns = 0;
    uint64_t min_ns = UINT64_MAX;
    const float tolerance =
        tc->op == SM ? SM_TOLERANCE : ATTN_TOLERANCE;

    if (init_buffers(&b, tc, prng_state) != 0) {
        print_case_prefix(tc);
        printf("FAIL  buffer allocation failed\n");
        return 0;
    }

    compute_reference(tc, &b);

    for (int i = 0; i < WARMUP_ITERS; ++i) {
        const int rc = invoke_ops(handle, &b);

        if (rc != 0) {
            print_case_prefix(tc);
            printf("FAIL  warmup %d, rc=%d (0x%08" PRIx32 ")\n",
                   i + 1, rc, (uint32_t)rc);
            free_buffers(&b);
            return 0;
        }
    }

    /*
     * Only the synchronous FastRPC invocation is timed.
     * Output poisoning and accuracy verification are outside the
     * measured interval. Verify every timed invocation.
     */
    for (int i = 0; i < TIMED_ITERS; ++i) {
        fill_nan(b.y, b.y_count);

        const uint64_t start_ns = monotonic_ns();
        const int rc = invoke_ops(handle, &b);
        const uint64_t end_ns = monotonic_ns();

        if (rc != 0) {
            print_case_prefix(tc);
            printf("FAIL  timed iteration %d, rc=%d (0x%08" PRIx32 ")\n",
                   i + 1, rc, (uint32_t)rc);
            free_buffers(&b);
            return 0;
        }

        const uint64_t elapsed_ns = end_ns - start_ns;

        total_ns += elapsed_ns;

        if (elapsed_ns < min_ns) {
            min_ns = elapsed_ns;
        }

        update_accuracy(&b, &result);
    }

    result.avg_us = (double)total_ns / (1000.0 * (double)TIMED_ITERS);
    result.min_us = (double)min_ns / 1000.0;

    const int passed = isfinite(result.max_abs_err) &&
                       result.max_abs_err <= tolerance;

    print_case_prefix(tc);
    printf("%12.3f %12.3f %14.7e %10.2e  %s\n",
           result.avg_us,
           result.min_us,
           (double)result.max_abs_err,
           (double)tolerance,
           passed ? "PASS" : "FAIL");

    if (!passed) {
        printf("         Worst element [%zu] (row=%zu, col=%zu)"
               "  HTP=% .9e  CPU=% .9e\n",
               result.worst_index,
               result.worst_index / (size_t)tc->k,
               result.worst_index % (size_t)tc->k,
               (double)result.worst_actual,
               (double)result.worst_expected);
    }

    free_buffers(&b);
    return passed;
}

static int run_nan_rejection(uint64_t handle, uint32_t *prng_state)
{
    const TestCase tc = {
        .op = SM,
        .m = 16,
        .n = 1,
        .k = 2048,
        .scale = 1.0f
    };

    Buffers b;

    if (init_buffers(&b, &tc, prng_state) != 0) {
        printf("SM NaN rejection  FAIL  buffer allocation failed\n");
        return 0;
    }

    /*
     * Establish that this exact descriptor and buffer arrangement
     * succeeds with finite inputs before injecting a NaN.
     */
    const int baseline_rc = invoke_ops(handle, &b);

    if (baseline_rc != 0) {
        printf("SM NaN rejection  FAIL  finite-input baseline"
               " rc=%d (0x%08" PRIx32 ")\n",
               baseline_rc, (uint32_t)baseline_rc);
        free_buffers(&b);
        return 0;
    }

    const size_t nan_index = b.x_count / 2u + 17u;
    const __fp16 saved = b.x[nan_index];

    b.x[nan_index] = (__fp16)NAN;
    fill_nan(b.y, b.y_count);

    const int nan_rc = invoke_ops(handle, &b);

    b.x[nan_index] = saved;

    const int passed = nan_rc != 0;

    printf("SM NaN rejection  m=%" PRIu32 " n=%" PRIu32
           " k=%" PRIu32 "  x[%zu]=NaN"
           "  rc=%d (0x%08" PRIx32 ")  %s\n",
           tc.m, tc.n, tc.k, nan_index,
           nan_rc, (uint32_t)nan_rc,
           passed ? "PASS" : "FAIL");

    free_buffers(&b);
    return passed;
}

int main(void)
{
    const float scale64 = 1.0f / 8.0f;
    const float scale128 = 1.0f / sqrtf(128.0f);

    const TestCase cases[] = {
        { SM,     16,   1, 2048, 1.0f     },
        { SM,      4,   1, 8192, 1.0f     },
        { ATTN,   16,  64,   64, scale64  },
        { ATTN,   16, 128,  128, scale128 },
        { CAUSAL, 32,  64,   64, scale64  },
        { CAUSAL, 16,  64,  128, scale128 }
    };

    const size_t case_count = sizeof(cases) / sizeof(cases[0]);
    const size_t total_tests = case_count + 1u;

    struct {
        int32_t domain;
        int32_t enable;
    } unsigned_cfg = {3, 1};

    _Static_assert(sizeof(unsigned_cfg) == 8,
                   "Unexpected unsigned session configuration ABI");

    uint32_t prng_state = PRNG_SEED;
    uint64_t handle = 0;
    size_t passed = 0;

    printf("Hexagon v73 HTP softmax and attention benchmark\n");
    printf("Warmup=%d  Timed=%d  Seed=0x%08" PRIx32 "\n",
           WARMUP_ITERS, TIMED_ITERS, prng_state);
    printf("Timing includes synchronous FastRPC invocation\n");
    printf("Reference uses FP32 stable softmax and attention\n");
    printf("Opening %s\n", SKEL_URI);
    fflush(stdout);

    int rc = remote_session_control(2U, &unsigned_cfg,
                                    (uint32_t)sizeof(unsigned_cfg));

    if (rc != 0) {
        fprintf(stderr,
                "remote_session_control failed, rc=%d (0x%08" PRIx32 ")\n",
                rc, (uint32_t)rc);
        return EXIT_FAILURE;
    }

    rc = remote_handle64_open(SKEL_URI, &handle);

    if (rc != 0) {
        fprintf(stderr,
                "remote_handle64_open failed, rc=%d (0x%08" PRIx32 ")\n",
                rc, (uint32_t)rc);
        return EXIT_FAILURE;
    }

    printf("Handle=0x%016" PRIx64 "\n\n", handle);

    printf("%-8s %5s %5s %6s %12s %12s %14s %10s  %s\n",
           "Op", "m", "n", "k", "Avg (us)", "Min (us)",
           "max_abs_err", "Tolerance", "Result");

    printf("-------- ----- ----- ------ ------------ ------------"
           " -------------- ----------  ------\n");

    for (size_t i = 0; i < case_count; ++i) {
        if (run_benchmark(handle, &cases[i], &prng_state)) {
            ++passed;
        }

        fflush(stdout);
    }

    printf("\n");

    if (run_nan_rejection(handle, &prng_state)) {
        ++passed;
    }

    printf("\nSummary  %zu/%zu PASS  %zu/%zu FAIL\n",
           passed, total_tests, total_tests - passed, total_tests);

    rc = remote_handle64_close(handle);

    if (rc != 0) {
        fprintf(stderr,
                "remote_handle64_close failed, rc=%d (0x%08" PRIx32 ")\n",
                rc, (uint32_t)rc);
        return EXIT_FAILURE;
    }

    return passed == total_tests ? EXIT_SUCCESS : EXIT_FAILURE;
}
