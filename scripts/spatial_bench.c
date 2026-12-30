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

enum { OP_MAXP = 7u, OP_AVGP = 8u };
typedef struct { void *pv; size_t nLen; } remote_buf;
typedef union { remote_buf buf; uint64_t h; } remote_arg;
typedef struct { int domain; int enable; } unsigned_cfg;

static uint64_t now_ns(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

static uint16_t f2h(float f) { __fp16 h = (__fp16)f; uint16_t u; memcpy(&u, &h, 2); return u; }
static float h2f(uint16_t u) { __fp16 h; memcpy(&h, &u, 2); return (float)h; }

static void ref_spatial(Op d, const __fp16 *x, __fp16 *y) {
    uint32_t oh = (d.ih + 2u * d.p - d.r) / d.t + 1u;
    uint32_t ow = (d.iw + 2u * d.p - d.s) / d.t + 1u;
    for (uint32_t i = 0; i < oh * ow; ++i) {
        uint32_t h0 = (i / ow) * d.t - d.p;
        uint32_t l0 = (i % ow) * d.t - d.p;
        for (uint32_t j = 0; j < d.k; ++j) {
            float a = (d.op == OP_MAXP) ? -__builtin_inff() : 0.0f;
            uint32_t cnt = 0;
            for (uint32_t r = 0; r < d.r; ++r) {
                uint32_t h = h0 + r;
                if (h >= d.ih) continue;
                for (uint32_t s = 0; s < d.s; ++s) {
                    uint32_t l = l0 + s;
                    if (l >= d.iw) continue;
                    float v = (float)x[(h * d.iw + l) * d.k + j];
                    if (d.op == OP_AVGP) a += v;
                    else if (v > a) a = v;
                    cnt++;
                }
            }
            y[i * d.k + j] = (__fp16)((d.op == OP_AVGP) ? (cnt ? a / (float)cnt : 0.0f) : a);
        }
    }
}

int main(void) {
    const char *libpath = getenv("NATIVE_HEXAGON_LIBCDSPRPC");
    if (!libpath || !libpath[0]) libpath = "/usr/local/lib/libcdsprpc.dylib";
    void *dl = dlopen(libpath, RTLD_NOW | RTLD_LOCAL);
    if (!dl) { fprintf(stderr, "dlopen failed: %s\n", dlerror()); return 1; }

    int (*sess_ctrl)(uint32_t, void *, uint32_t) = dlsym(dl, "remote_session_control");
    int (*open64)(const char *, uint64_t *) = dlsym(dl, "remote_handle64_open");
    int (*close64)(uint64_t) = dlsym(dl, "remote_handle64_close");
    int (*invoke64)(uint64_t, uint32_t, remote_arg *) = dlsym(dl, "remote_handle64_invoke");
    void *(*rpc_alloc)(int, uint32_t, int) = dlsym(dl, "rpcmem_alloc");
    void (*rpc_free)(void *) = dlsym(dl, "rpcmem_free");
    if (!sess_ctrl || !open64 || !close64 || !invoke64 || !rpc_alloc || !rpc_free) {
        fprintf(stderr, "missing symbols\n"); return 1;
    }

    unsigned_cfg cfg = { 3, 1 };
    sess_ctrl(2, &cfg, sizeof(cfg));
    uint64_t h = 0;
    const char *uri = "file:///libbaldur_htp_skel.so?baldur_htp_skel_handle_invoke&_modver=1.0&_dom=cdsp";
    int rc = open64(uri, &h);
    if (rc != 0) { fprintf(stderr, "open failed 0x%x\n", rc); return 2; }

    const struct { const char *name; uint32_t op, ih, iw, k, r, s, t, p; } cases[] = {
        { "MAXP 32x32x64  k3s2p1",  OP_MAXP, 32, 32,  64, 3, 3, 2, 1 },
        { "AVGP 32x32x64  k3s2p1",  OP_AVGP, 32, 32,  64, 3, 3, 2, 1 },
        { "MAXP 32x32x128 k3s2p1",  OP_MAXP, 32, 32, 128, 3, 3, 2, 1 },
        { "AVGP 32x32x128 k3s2p1",  OP_AVGP, 32, 32, 128, 3, 3, 2, 1 },
        { "MAXP 32x32x160 k3s2p1",  OP_MAXP, 32, 32, 160, 3, 3, 2, 1 },
        { "AVGP 32x32x160 k3s2p1",  OP_AVGP, 32, 32, 160, 3, 3, 2, 1 },
    };

    int fails = 0;
    for (size_t ci = 0; ci < sizeof(cases)/sizeof(cases[0]); ++ci) {
        Op d = {0};
        d.op = cases[ci].op; d.ih = cases[ci].ih; d.iw = cases[ci].iw;
        d.m = 1; d.k = cases[ci].k; d.n = cases[ci].k;
        d.r = cases[ci].r; d.s = cases[ci].s; d.t = cases[ci].t; d.p = cases[ci].p;
        uint32_t oh = (d.ih + 2u * d.p - d.r) / d.t + 1u;
        uint32_t ow = (d.iw + 2u * d.p - d.s) / d.t + 1u;
        size_t nx = (size_t)d.ih * d.iw * d.k;
        size_t ny = (size_t)oh * ow * d.k;
        size_t bx = ((nx * 2 + 4095) & ~(size_t)4095);
        size_t by = ((ny * 2 + 4095) & ~(size_t)4095);

        uint16_t *x = rpc_alloc(25, 1, (int)bx);
        uint16_t *y = rpc_alloc(25, 1, (int)by);
        uint16_t *ref = malloc(ny * 2);
        if (!x || !y || !ref) { fprintf(stderr, "alloc fail\n"); return 3; }

        for (size_t i = 0; i < nx; ++i) {
            float v = sinf((float)i * 0.037f) * 4.0f + cosf((float)i * 0.011f);
            x[i] = f2h(v);
        }
        memset(y, 0, by);
        ref_spatial(d, (const __fp16 *)x, (__fp16 *)ref);

        remote_arg args[4] = {0};
        args[0].buf.pv = &d; args[0].buf.nLen = sizeof(d);
        args[1].buf.pv = x;  args[1].buf.nLen = nx * 2;
        args[2].buf.pv = x;  args[2].buf.nLen = 2; /* unused w */
        args[3].buf.pv = y;  args[3].buf.nLen = ny * 2;

        /* warmup */
        rc = invoke64(h, 0x03030100u, args);
        if (rc != 0) {
            printf("FAIL %s invoke rc=0x%x\n", cases[ci].name, rc);
            fails++;
        } else {
            float max_err = 0.0f;
            for (size_t i = 0; i < ny; ++i) {
                float e = fabsf(h2f(y[i]) - h2f(ref[i]));
                if (!isfinite(e)) max_err = INFINITY; else if (e > max_err) max_err = e;
            }
            const int iters = 20;
            uint64_t t0 = now_ns(), tmin = ~0ULL;
            for (int it = 0; it < iters; ++it) {
                uint64_t a = now_ns();
                rc = invoke64(h, 0x03030100u, args);
                if (rc != 0) break;
                uint64_t b = now_ns() - a;
                if (b < tmin) tmin = b;
            }
            double avg_us = rc ? NAN : (double)(now_ns() - t0) / 1000.0 / iters;
            double min_us = rc ? NAN : (double)tmin / 1000.0;
            float tol = (d.op == OP_MAXP) ? 0.0f : 4e-3f;
            int ok = (rc == 0 && max_err <= tol);
            if (!ok) fails++;
            printf("%s %-24s avg=%8.1f us min=%8.1f us max_err=%g\n",
                   ok ? "PASS" : "FAIL", cases[ci].name, avg_us, min_us, max_err);
        }
        rpc_free(x);
        rpc_free(y);
        free(ref);
    }

    int crc = close64(h);
    printf("SPATIAL_BENCH: fails=%d close_rc=%d\n", fails, crc);
    return (fails || crc) ? 2 : 0;
}
