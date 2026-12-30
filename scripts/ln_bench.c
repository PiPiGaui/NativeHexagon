#include <dlfcn.h>
#include <math.h>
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
enum { OP_LN = 9u, OP_RMS = 10u };
typedef struct { void *pv; size_t nLen; } remote_buf;
typedef union { remote_buf buf; uint64_t h; } remote_arg;
typedef struct { int domain; int enable; } unsigned_cfg;

static uint16_t f2h(float f) { __fp16 h = (__fp16)f; uint16_t u; memcpy(&u, &h, 2); return u; }
static float h2f(uint16_t u) { __fp16 h; memcpy(&h, &u, 2); return (float)h; }

int main(void) {
    const char *libpath = getenv("NATIVE_HEXAGON_LIBCDSPRPC");
    if (!libpath || !libpath[0]) libpath = "/usr/local/lib/libcdsprpc.dylib";
    void *dl = dlopen(libpath, RTLD_NOW | RTLD_LOCAL);
    if (!dl) { fprintf(stderr, "dlopen fail\n"); return 1; }
    int (*sess_ctrl)(uint32_t, void *, uint32_t) = dlsym(dl, "remote_session_control");
    int (*open64)(const char *, uint64_t *) = dlsym(dl, "remote_handle64_open");
    int (*close64)(uint64_t) = dlsym(dl, "remote_handle64_close");
    int (*invoke64)(uint64_t, uint32_t, remote_arg *) = dlsym(dl, "remote_handle64_invoke");
    void *(*rpc_alloc)(int, uint32_t, int) = dlsym(dl, "rpcmem_alloc");
    void (*rpc_free)(void *) = dlsym(dl, "rpcmem_free");
    if (!sess_ctrl || !open64 || !close64 || !invoke64 || !rpc_alloc || !rpc_free) return 1;
    unsigned_cfg cfg = { 3, 1 };
    if (sess_ctrl(2, &cfg, sizeof(cfg))) return 1;
    uint64_t h = 0;
    int rc = open64("file:///libbaldur_htp_skel.so?baldur_htp_skel_handle_invoke&_modver=1.0&_dom=cdsp", &h);
    if (rc != 0) { fprintf(stderr, "open fail 0x%x\n", rc); return 2; }

    /* Large-mean, small-variance LayerNorm stress test (classic one-pass cancellation killer) */
    const uint32_t M = 8, K = 1024;
    const float eps = 1e-5f;
    size_t bx = (((size_t)M * K * 2 + 4095) & ~(size_t)4095);
    size_t bw = (((size_t)K * 4 + 4095) & ~(size_t)4095);
    uint16_t *x = rpc_alloc(25, 1, (int)bx);
    uint16_t *w = rpc_alloc(25, 1, (int)bw);
    uint16_t *y = rpc_alloc(25, 1, (int)bx);
    if (!x || !w || !y) return 3;
    const float offsets[] = {512, -512, 64, -256, 0, 0, 1024, 8};
    for (uint32_t r = 0; r < M; ++r) {
        for (uint32_t c = 0; c < K; ++c) {
            x[r * K + c] = f2h(offsets[r] + (r == 5 ? 0.0f : r == 0 ? ((c & 1) ? 0.5f : -0.5f) : ((int)(c % 7) - 3) * 0.25f));
        }
    }
    for (uint32_t c = 0; c < K; ++c) { w[c] = f2h(1.0f); w[K + c] = f2h(0.0f); }
    memset(y, 0xff, bx);

    Op d = {0};
    d.op = OP_LN; d.m = M; d.n = K; d.k = K; d.a = eps;
    remote_arg args[4] = {0};
    args[0].buf.pv = &d; args[0].buf.nLen = sizeof(d);
    args[1].buf.pv = x;  args[1].buf.nLen = (size_t)M * K * 2;
    args[2].buf.pv = w;  args[2].buf.nLen = (size_t)K * 4;
    args[3].buf.pv = y;  args[3].buf.nLen = (size_t)M * K * 2;
    rc = invoke64(h, 0x03030100u, args);
    float max_err = 0.0f;
    for (uint32_t r = 0; r < M; ++r) {
        float row_err = 0;
        double mean = 0.0;
        for (uint32_t c = 0; c < K; ++c) mean += (double)h2f(x[r * K + c]);
        mean /= (double)K;
        double var = 0.0;
        for (uint32_t c = 0; c < K; ++c) { double df = (double)h2f(x[r * K + c]) - mean; var += df * df; }
        var /= (double)K;
        double inv = 1.0 / sqrt(var + (double)eps);
        for (uint32_t c = 0; c < K; ++c) {
            float ref = (float)(((double)h2f(x[r * K + c]) - mean) * inv);
            float e = fabsf(h2f(y[r * K + c]) - ref);
            if (!isfinite(e)) row_err = INFINITY;
            else if (e > row_err) row_err = e;
        }
        printf("row=%u mean=%g max_err=%g\n", r, mean, row_err);
        max_err = fmaxf(max_err, row_err);
    }
    int ok = (rc == 0 && max_err < 1e-2f);
    printf("%s LN offset and constant rows rc=%d max_err=%g\n", ok ? "PASS" : "FAIL", rc, max_err);
    rpc_free(x); rpc_free(w); rpc_free(y);
    int crc = close64(h);
    printf("LN_BENCH: ok=%d close_rc=%d\n", ok, crc);
    return ok && !crc ? 0 : 2;
}
