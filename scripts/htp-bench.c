/*
 * htp_bench.c
 *
 * Build on macOS arm64:
 *   clang -std=c11 -O3 -Wall -Wextra -Wpedantic -Werror -arch arm64 \
 *       htp_bench.c -L. -lcdsprpc -Wl,-rpath,@loader_path -o htp_bench
 *
 * Run:
 *   ./htp_bench
 *
 * exec_ops argument order:
 *   pra[0] = Op array
 *   pra[1] = FP16 x buffer
 *   pra[2] = FP16 w buffer
 *   pra[3] = FP16 y buffer
 *
 * Timing includes the complete four-op chain.
 * Verification and warmup are excluded from reported timings.
 * Throughput counts four logical HTP operations per chain.
 */

#include <errno.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    uint32_t op, x, w, y, m, n, k, ih, iw, r, s, t, p;
    float a;
} Op;

_Static_assert(sizeof(Op) == 56, "Op ABI");
_Static_assert(sizeof(__fp16) == 2, "FP16 ABI");

enum { OP_RELU = 14u, OP_ADD = 15u, OP_MUL = 16u };

typedef struct { void *pv; size_t nLen; } remote_buf;
typedef union { remote_buf buf; uint64_t h; } remote_arg;

extern int remote_handle64_open(const char *name, uint64_t *ph);
extern int remote_handle64_close(uint64_t h);
extern int remote_handle64_invoke(uint64_t h, uint32_t sc, remote_arg *pra);
extern void *rpcmem_alloc(int heapid, uint32_t flags, int size);
extern void rpcmem_free(void *po);
extern void rpcmem_deinit(void);
extern int remote_session_control(uint32_t req, void *data, uint32_t datalen);

#define EXEC_OPS_SC UINT32_C(0x03030100)
#define Y_REF       UINT32_C(0x80000000)

enum {
    HEAP_ID = 25,
    RPCMEM_FLAGS = 1,
    CHAIN_OPS = 4,
    WARMUP_ITERS = 3,
    TIMED_ITERS = 30
};

static const char primary_uri[] =
    "file:///libqcom_htp_skel.so?"
    "qcom_htp_skel_handle_invoke&_modver=1.0&_dom=cdsp";

static const char fallback_uri[] =
    "file:///libbaldur_htp_skel.so?"
    "baldur_htp_skel_handle_invoke&_modver=1.0&_dom=cdsp";

typedef struct {
    uint64_t handle;
    uint32_t n;
    size_t bytes;

    __fp16 *host_x;
    __fp16 *host_w;
    __fp16 *expected;
    __fp16 *baseline_result;

    __fp16 *dma_x;
    __fp16 *dma_w;
    __fp16 *dma_a;
    __fp16 *dma_b;
    __fp16 *dma_y;

    Op separate[CHAIN_OPS];
    Op fused[CHAIN_OPS];
} Bench;

typedef struct {
    double avg_us;
    double p50_us;
    double min_us;
    double ops_sec;
} Stats;

typedef int (*RunFn)(Bench *bench);

static uint64_t monotonic_ns(void)
{
    struct timespec ts;

    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        perror("clock_gettime");
        exit(EXIT_FAILURE);
    }

    return (uint64_t)ts.tv_sec * UINT64_C(1000000000)
         + (uint64_t)ts.tv_nsec;
}

static int compare_u64(const void *lhs, const void *rhs)
{
    const uint64_t a = *(const uint64_t *)lhs;
    const uint64_t b = *(const uint64_t *)rhs;

    return (a > b) - (a < b);
}

static int open_htp(uint64_t *handle)
{
    struct { int domain; int enable; } unsigned_cfg = { 3, 1 };
    (void)remote_session_control(2U, &unsigned_cfg, (uint32_t)sizeof(unsigned_cfg));

    /* Older sheng listeners only serve the original skeleton filename. */
    const char *legacy = getenv("NATIVE_HEXAGON_LEGACY_URI");
    if (legacy && !strcmp(legacy, "1")) {
        printf("HTP skeleton: libbaldur_htp_skel.so (explicit legacy URI)\n");
        return remote_handle64_open(fallback_uri, handle);
    }
    int rc = remote_handle64_open(primary_uri, handle);

    if (rc == 0) {
        printf("HTP skeleton: libqcom_htp_skel.so\n");
        return 0;
    }

    fprintf(stderr,
            "Primary skeleton open failed (0x%08" PRIx32
            "), trying fallback.\n",
            (uint32_t)rc);

    rc = remote_handle64_open(fallback_uri, handle);

    if (rc != 0) {
        fprintf(stderr,
                "Fallback skeleton open failed (0x%08" PRIx32 ").\n",
                (uint32_t)rc);
        return rc;
    }

    printf("HTP skeleton: libbaldur_htp_skel.so\n");
    return 0;
}

static inline int exec_ops(uint64_t handle,
                           Op *ops,
                           size_t op_count,
                           __fp16 *x,
                           __fp16 *w,
                           __fp16 *y,
                           size_t input_bytes,
                           size_t output_bytes)
{
    remote_arg args[4] = {
        { .buf = { .pv = ops, .nLen = op_count * sizeof(*ops) } },
        { .buf = { .pv = x,   .nLen = input_bytes } },
        { .buf = { .pv = w,   .nLen = input_bytes } },
        { .buf = { .pv = y,   .nLen = output_bytes } }
    };

    return remote_handle64_invoke(handle, EXEC_OPS_SC, args);
}

static void initialize_ops(Bench *bench)
{
    static const uint32_t codes[CHAIN_OPS] = {
        OP_ADD, OP_RELU, OP_MUL, OP_RELU
    };

    const uint32_t stride = (uint32_t)bench->bytes;

    for (uint32_t i = 0; i < CHAIN_OPS; ++i) {
        bench->separate[i] = (Op){
            .op = codes[i],
            .x = 0,
            .w = 0,
            .y = 0,
            .m = 1,
            .n = 1,
            .k = bench->n
        };

        bench->fused[i] = bench->separate[i];
        bench->fused[i].y = i * stride;

        if (i != 0) {
            bench->fused[i].x = Y_REF | ((i - 1u) * stride);
        }
    }
}

static void initialize_inputs(Bench *bench)
{
    for (uint32_t i = 0; i < bench->n; ++i) {
        const int xi = (int)(i % 7u) - 3;
        const int wi = (int)(i % 5u) - 2;

        bench->host_x[i] = (__fp16)xi;
        bench->host_w[i] = (__fp16)wi;

        const float x = (float)bench->host_x[i];
        const float w = (float)bench->host_w[i];

        const float sum = x + w;
        const float relu1 = sum > 0.0f ? sum : 0.0f;
        const float product = relu1 * w;
        const float relu2 = product > 0.0f ? product : 0.0f;

        bench->expected[i] = (__fp16)relu2;
    }

    memcpy(bench->dma_x, bench->host_x, bench->bytes);
    memcpy(bench->dma_w, bench->host_w, bench->bytes);
}

static void destroy_bench(Bench *bench)
{
    if (bench->dma_y != NULL) {
        rpcmem_free(bench->dma_y);
    }
    if (bench->dma_b != NULL) {
        rpcmem_free(bench->dma_b);
    }
    if (bench->dma_a != NULL) {
        rpcmem_free(bench->dma_a);
    }
    if (bench->dma_w != NULL) {
        rpcmem_free(bench->dma_w);
    }
    if (bench->dma_x != NULL) {
        rpcmem_free(bench->dma_x);
    }

    free(bench->baseline_result);
    free(bench->expected);
    free(bench->host_w);
    free(bench->host_x);

    *bench = (Bench){0};
}

static int initialize_bench(Bench *bench, uint64_t handle, uint32_t n)
{
    *bench = (Bench){
        .handle = handle,
        .n = n,
        .bytes = (size_t)n * sizeof(__fp16)
    };

    const size_t bytes = bench->bytes;
    const size_t fused_bytes = CHAIN_OPS * bytes;

    bench->host_x = malloc(bytes);
    bench->host_w = malloc(bytes);
    bench->expected = malloc(bytes);
    bench->baseline_result = malloc(bytes);

    if (bench->host_x == NULL ||
        bench->host_w == NULL ||
        bench->expected == NULL ||
        bench->baseline_result == NULL) {
        fprintf(stderr, "Host allocation failed for N=%" PRIu32 ".\n", n);
        destroy_bench(bench);
        return -1;
    }

    bench->dma_x = rpcmem_alloc(HEAP_ID, RPCMEM_FLAGS, (int)bytes);
    bench->dma_w = rpcmem_alloc(HEAP_ID, RPCMEM_FLAGS, (int)bytes);
    bench->dma_a = rpcmem_alloc(HEAP_ID, RPCMEM_FLAGS, (int)bytes);
    bench->dma_b = rpcmem_alloc(HEAP_ID, RPCMEM_FLAGS, (int)bytes);
    bench->dma_y = rpcmem_alloc(HEAP_ID, RPCMEM_FLAGS, (int)fused_bytes);

    if (bench->dma_x == NULL ||
        bench->dma_w == NULL ||
        bench->dma_a == NULL ||
        bench->dma_b == NULL ||
        bench->dma_y == NULL) {
        fprintf(stderr,
                "rpcmem_alloc failed for N=%" PRIu32
                " (heap=%d, flags=%d).\n",
                n, HEAP_ID, RPCMEM_FLAGS);
        destroy_bench(bench);
        return -1;
    }

    initialize_ops(bench);
    initialize_inputs(bench);

    return 0;
}

/*
 * Four independent RPCs.
 * Each operation allocates and frees its own x, w and y buffers.
 * A host staging buffer preserves the preceding operation's output.
 */
static int run_baseline(Bench *bench)
{
    const size_t bytes = bench->bytes;

    for (size_t i = 0; i < CHAIN_OPS; ++i) {
        __fp16 *x = malloc(bytes);
        __fp16 *w = malloc(bytes);
        __fp16 *y = malloc(bytes);

        if (x == NULL || w == NULL || y == NULL) {
            free(y);
            free(w);
            free(x);
            return ENOMEM;
        }

        const __fp16 *src =
            i == 0 ? bench->host_x : bench->baseline_result;

        memcpy(x, src, bytes);
        memcpy(w, bench->host_w, bytes);

        const int rc = exec_ops(bench->handle,
                                &bench->separate[i],
                                1,
                                x,
                                w,
                                y,
                                bytes,
                                bytes);

        if (rc == 0) {
            memcpy(bench->baseline_result, y, bytes);
        }

        free(y);
        free(w);
        free(x);

        if (rc != 0) {
            fprintf(stderr,
                    "Baseline op %zu failed (0x%08" PRIx32 ").\n",
                    i, (uint32_t)rc);
            return rc;
        }
    }

    return 0;
}

/*
 * Four independent RPCs with persistent DMA buffers.
 * Intermediate outputs alternate between dma_a and dma_b.
 * No host-side intermediate copies are required.
 */
static int run_warm_dma(Bench *bench)
{
    __fp16 *src = bench->dma_x;
    __fp16 *dst = bench->dma_a;

    for (size_t i = 0; i < CHAIN_OPS; ++i) {
        const int rc = exec_ops(bench->handle,
                                &bench->separate[i],
                                1,
                                src,
                                bench->dma_w,
                                dst,
                                bench->bytes,
                                bench->bytes);

        if (rc != 0) {
            fprintf(stderr,
                    "WarmDMA op %zu failed (0x%08" PRIx32 ").\n",
                    i, (uint32_t)rc);
            return rc;
        }

        src = dst;
        dst = dst == bench->dma_a ? bench->dma_b : bench->dma_a;
    }

    return 0;
}

/*
 * One RPC containing all four operations.
 * Intermediate references use bit 31 plus a byte offset into dma_y.
 */
static int run_fused(Bench *bench)
{
    return exec_ops(bench->handle,
                    bench->fused,
                    CHAIN_OPS,
                    bench->dma_x,
                    bench->dma_w,
                    bench->dma_y,
                    bench->bytes,
                    CHAIN_OPS * bench->bytes);
}

static int verify_output(const Bench *bench,
                         const char *mode,
                         const char *phase,
                         unsigned iteration,
                         const __fp16 *actual)
{
    size_t mismatches = 0;

    for (uint32_t i = 0; i < bench->n; ++i) {
        const float got = (float)actual[i];
        const float expected = (float)bench->expected[i];

        if (got != expected) {
            if (mismatches < 5u) {
                fprintf(stderr,
                        "%s verification failed: N=%" PRIu32
                        ", %s=%u, index=%" PRIu32
                        ", x=%.1f, w=%.1f, expected=%.1f, got=%.9g\n",
                        mode,
                        bench->n,
                        phase,
                        iteration,
                        i,
                        (double)bench->host_x[i],
                        (double)bench->host_w[i],
                        (double)expected,
                        (double)got);
            }

            ++mismatches;
        }
    }

    if (mismatches != 0) {
        fprintf(stderr,
                "%s: %zu / %" PRIu32 " mismatched elements.\n",
                mode, mismatches, bench->n);
        return -1;
    }

    return 0;
}

static Stats calculate_stats(uint64_t samples[TIMED_ITERS])
{
    double sum_ns = 0.0;

    for (size_t i = 0; i < TIMED_ITERS; ++i) {
        sum_ns += (double)samples[i];
    }

    qsort(samples, TIMED_ITERS, sizeof(samples[0]), compare_u64);

    const double avg_ns = sum_ns / (double)TIMED_ITERS;
    const double p50_ns =
        0.5 * ((double)samples[(TIMED_ITERS - 1) / 2]
             + (double)samples[TIMED_ITERS / 2]);

    return (Stats){
        .avg_us = avg_ns / 1000.0,
        .p50_us = p50_ns / 1000.0,
        .min_us = (double)samples[0] / 1000.0,
        .ops_sec = (double)CHAIN_OPS * 1.0e9 / avg_ns
    };
}

static int benchmark_mode(Bench *bench,
                          const char *mode,
                          RunFn run,
                          __fp16 *output,
                          Stats *stats)
{
    uint64_t samples[TIMED_ITERS];

    for (unsigned i = 0; i < WARMUP_ITERS; ++i) {
        /* An all-ones FP16 bit pattern is a NaN. */
        memset(output, 0xff, bench->bytes);

        const int rc = run(bench);

        if (rc != 0) {
            fprintf(stderr,
                    "%s warmup %u failed: N=%" PRIu32
                    ", rc=0x%08" PRIx32 ".\n",
                    mode, i + 1u, bench->n, (uint32_t)rc);
            return -1;
        }

        if (verify_output(bench, mode, "warmup", i + 1u, output) != 0) {
            return -1;
        }
    }

    for (unsigned i = 0; i < TIMED_ITERS; ++i) {
        memset(output, 0xff, bench->bytes);

        const uint64_t start_ns = monotonic_ns();
        const int rc = run(bench);
        const uint64_t end_ns = monotonic_ns();

        if (rc != 0) {
            fprintf(stderr,
                    "%s iteration %u failed: N=%" PRIu32
                    ", rc=0x%08" PRIx32 ".\n",
                    mode, i + 1u, bench->n, (uint32_t)rc);
            return -1;
        }

        if (end_ns <= start_ns) {
            fprintf(stderr, "%s: invalid elapsed time.\n", mode);
            return -1;
        }

        samples[i] = end_ns - start_ns;

        if (verify_output(bench, mode, "iteration", i + 1u, output) != 0) {
            return -1;
        }
    }

    *stats = calculate_stats(samples);
    return 0;
}

static void print_stats(uint32_t n,
                        const char *mode,
                        unsigned rpc_count,
                        const Stats *stats)
{
    printf("%8" PRIu32 "  %-10s  %4u  %12.3f  %12.3f  %12.3f"
           "  %15.2f  %6s\n",
           n,
           mode,
           rpc_count,
           stats->avg_us,
           stats->p50_us,
           stats->min_us,
           stats->ops_sec,
           "PASS");
}

static void print_separator(void)
{
    puts("--------  ----------  ----  ------------  ------------"
         "  ------------  ---------------  ------");
}

static int benchmark_size(uint64_t handle, uint32_t n)
{
    Bench bench;
    Stats baseline;
    Stats warm_dma;
    Stats fused;
    int result = -1;

    if (initialize_bench(&bench, handle, n) != 0) {
        return -1;
    }

    if (benchmark_mode(&bench,
                       "Baseline",
                       run_baseline,
                       bench.baseline_result,
                       &baseline) != 0) {
        goto cleanup;
    }

    print_stats(n, "Baseline", 4, &baseline);
    fflush(stdout);

    if (benchmark_mode(&bench,
                       "WarmDMA",
                       run_warm_dma,
                       bench.dma_b,
                       &warm_dma) != 0) {
        goto cleanup;
    }

    print_stats(n, "WarmDMA", 4, &warm_dma);
    fflush(stdout);

    if (benchmark_mode(&bench,
                       "Fused",
                       run_fused,
                       bench.dma_y + 3u * (size_t)n,
                       &fused) != 0) {
        goto cleanup;
    }

    print_stats(n, "Fused", 1, &fused);

    printf("\n");
    printf("  WarmDMA vs Baseline : %.9fx\n",
           baseline.avg_us / warm_dma.avg_us);
    printf("  Fused   vs Baseline : %.9fx\n",
           baseline.avg_us / fused.avg_us);
    printf("  Fused   vs WarmDMA  : %.9fx\n",
           warm_dma.avg_us / fused.avg_us);
    printf("\n");

    print_separator();
    fflush(stdout);

    result = 0;

cleanup:
    destroy_bench(&bench);
    return result;
}

int main(void)
{
    static const uint32_t sizes[] = {
        UINT32_C(1024),
        UINT32_C(4096),
        UINT32_C(8192)
    };

    uint64_t handle = 0;
    int status = EXIT_SUCCESS;

    if (open_htp(&handle) != 0) {
        rpcmem_deinit();
        return EXIT_FAILURE;
    }

    printf("Hexagon v73 HTP exec_ops benchmark\n");
    printf("RPC scalar    : 0x%08" PRIx32 "\n", EXEC_OPS_SC);
    printf("Chain         : ADD -> RELU -> MUL -> RELU\n");
    printf("Data type     : FP16\n");
    printf("Op ABI        : %zu bytes\n", sizeof(Op));
    printf("Warmup        : %d iterations per mode\n", WARMUP_ITERS);
    printf("Timed         : %d iterations per mode\n", TIMED_ITERS);
    printf("Latency       : microseconds per four-op chain\n");
    printf("Throughput    : logical HTP operations per second\n");
    printf("Speedup       : ratio of unrounded mean latencies\n");
    printf("Verification  : every warmup and timed iteration\n\n");

    printf("%8s  %-10s  %4s  %12s  %12s  %12s  %15s  %6s\n",
           "N",
           "Mode",
           "RPCs",
           "Avg (us)",
           "P50 (us)",
           "Min (us)",
           "Ops/sec",
           "Verify");

    print_separator();
    fflush(stdout);

    for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]); ++i) {
        if (benchmark_size(handle, sizes[i]) != 0) {
            status = EXIT_FAILURE;
            break;
        }
    }

    const int close_rc = remote_handle64_close(handle);

    if (close_rc != 0) {
        fprintf(stderr,
                "remote_handle64_close failed (0x%08" PRIx32 ").\n",
                (uint32_t)close_rc);
        status = EXIT_FAILURE;
    }

    rpcmem_deinit();

    if (status == EXIT_SUCCESS) {
        puts("All benchmark modes passed FP16 verification.");
    }

    return status;
}
