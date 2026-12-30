// SPDX-License-Identifier: BSD-2-Clause-Patent
// Device-only test of the v1 plan translator with real EXEC_OPS transport.
// Link with scripts/libcdsprpc.c, IOKit and CoreFoundation.
#include "../package/NativeANE/QcomHtpBackend.c"
#include <stdio.h>
#include <math.h>

typedef union { struct { void *pv; size_t nLen; } buf; uint64_t h; } remote_arg;
extern int remote_session_control(uint32_t, void *, uint32_t);
extern int remote_handle64_open(const char *, uint64_t *);
extern int remote_handle64_invoke(uint64_t, uint32_t, remote_arg *);
extern int remote_handle64_close(uint64_t);

#include "../package/QcomCdsp/QcomHtpDirect.h"
extern void *rpcmem_alloc(int, uint32_t, int);
extern int rpcmem_to_fd(void *);
extern void rpcmem_free(void *);
extern void rpcmem_deinit(void);
static int mode;
static uint64_t skel;

static int invoke(void *session, uint32_t handle, uint32_t sc,
                  struct baldur_cdsp_karg *args, uint32_t count,
                  uint32_t timeout, int32_t *dsp)
{
    (void)session;
    (void)timeout;
    if (count != 4) return -1;
    remote_arg a[4];
    for (unsigned i = 0; i < 4; ++i) {
        if (args[i].is_dma) return -1;
        a[i].buf.pv = args[i].ptr;
        a[i].buf.nLen = args[i].len;
    }
    *dsp = remote_handle64_invoke(handle, sc, a);
    return 0;
}

static int run(void *ctx, unsigned op, int mask)
{
    enum { K = 129, STRIDE = 192 };
    struct {
        struct native_ane_plan_header_v1 h;
        struct native_ane_tensor_v1 t[6];
        struct native_ane_op_v1 o[4];
        float eps;
    } p = {0};
    const unsigned chain[] = {15,14,16,14};
    const unsigned count = op ? 1 : 4;
    p.h.magic = NATIVE_ANE_PLAN_MAGIC;
    p.h.version = NATIVE_ANE_PLAN_VERSION;
    p.h.header_size = sizeof(p.h);
    p.h.total_size = sizeof(p);
    p.h.target_id = 73;
    p.h.tensor_count = count + 2;
    p.h.op_count = count;
    p.h.tensors_offset = (uint32_t)((char *)p.t - (char *)&p);
    p.h.ops_offset = (uint32_t)((char *)p.o - (char *)&p);
    p.eps = 1e-5f;
    for (unsigned i=0; i<p.h.tensor_count; ++i) {
        p.t[i].rank = 1;
        p.t[i].dims[0] = (i == 1 && op == 9) ? 2*K : K;
        p.t[i].byte_size = 2*p.t[i].dims[0];
    }
    for (unsigned i=0; i<count; ++i) {
        p.o[i].opcode = op ? op : chain[i];
        p.o[i].input[0] = i ? i+1 : 0;
        p.o[i].input[1] = 1;
        p.o[i].input[2] = p.o[i].input[3] = NATIVE_ANE_INPUT_UNUSED;
        p.o[i].output = i+2;
        if (op == 9 || op == 10) {
            p.o[i].attr_offset = (uint32_t)((char *)&p.eps - (char *)&p);
            p.o[i].attr_size = sizeof(float);
        }
    }
    __fp16 x[K], w[2*K], y[4*STRIDE];
    double sum=0, sq=0, ex=0;
    for (int i=0; i<K; ++i) {
        x[i] = (i%19-9)*0.125f;
        if (mask) x[i] = (mask == 2 && i == K-1) ? 0.0f : -INFINITY;
        w[i] = (i%7-2)*0.25f;
        w[i+K] = (i%5)*0.125f;
        sum += x[i]; sq += (double)x[i]*x[i]; ex += exp(x[i]);
    }
    memset(y, 0xff, sizeof(y));
    struct native_ane_buffer in[] = {{.cpu_va=x,.size=sizeof(x)}, {.cpu_va=w,.size=p.t[1].byte_size}};
    struct native_ane_buffer out = {.cpu_va=y,.size=sizeof(y)};
    struct native_ane_job job = {.inputs=in,.input_count=2,.outputs=&out,.output_count=1,.generation=1,.timeout_ms=5000};
    void *model = NULL;
    int rc = qcom_htp_prepare(ctx, &p, sizeof(p), &model);
    if (!rc && mode) {
        struct nh_direct_plan direct;
        struct qcom_htp_model *m=model;
        if (!nh_direct_lower(&p,sizeof(p),&direct) ||
            direct.count*sizeof(direct.ops[0])!=m->ops_bytes ||
            memcmp(m->ops,direct.ops,m->ops_bytes)) rc=1;
        void *dx=rpcmem_alloc(25,0,4096);
        void *dw=rpcmem_alloc(25,0,4096);
        void *dy=rpcmem_alloc(25,0,8192);
        if (!dx || !dw || !dy || rpcmem_to_fd(dx)<0 || rpcmem_to_fd(dw)<0 ||
            rpcmem_to_fd((char *)dy+4096)<0) rc=1;
        if (!rc) {
            void *dest=(char *)dy+4096;
            memcpy(dx,x,sizeof(x));
            memcpy(dw,w,sizeof(w));
            memset(dy,0xa5,8192);
            if (mode==2) {
                rc=qcom_htp_direct_plan(skel,&p,sizeof(p),dx,dw,dest);
            } else {
                remote_arg a[4]={{{m->ops,m->ops_bytes}},{{dx,direct.bytes[0]}},
                                 {{dw,direct.bytes[1]}},{{dest,direct.bytes[2]}}};
                rc=remote_handle64_invoke(skel,NH_DIRECT_SC,a);
            }
            if (!rc) {
                memcpy(y,dest,sizeof(y));
                for (unsigned i=0;i<8192;i++)
                    if ((i<4096 || i>=4096+direct.bytes[2]) && ((unsigned char *)dy)[i]!=0xa5) rc=1;
            }
        }
        if (dy) rpcmem_free(dy);
        if (dw) rpcmem_free(dw);
        if (dx) rpcmem_free(dx);
    } else if (!rc) {
        rc=qcom_htp_submit(ctx,model,&job);
        if (!job.completed || job.status) rc=1;
    }
    qcom_htp_release_model(ctx,model);
    if (rc) {
        fprintf(stderr,"op=%u mode=%d rc=%d\n",op,mode,rc);
        return 1;
    }
    double maxerr=0;
    for (int i=0; i<K; ++i) {
        double a=x[i], b=w[i], ref, mu=sum/K;
        switch (op) {
        case 0: ref=fmax(0,fmax(0,a+b)*b); break;
        case 9: ref=(a-mu)/sqrt(sq/K-mu*mu+p.eps)*b+w[K+i]; break;
        case 10: ref=a/sqrt(sq/K+p.eps)*b; break;
        case 11: ref=ex ? exp(a)/ex : 0; break;
        case 12: ref=a/(1+exp(-a)); break;
        case 13: ref=a*0.5*(1+erf(a/sqrt(2.0))); break;
        case 14: ref=fmax(0,a); break;
        case 15: ref=a+b; break;
        case 16: ref=a*b; break;
        default: return 1;
        }
        double got=y[(count-1)*STRIDE+i];
        if (!isfinite(got)) return 1;
        maxerr=fmax(maxerr,fabs(got-ref));
    }
    const double tolerance = op==11 ? 0.00002 : (op>=9 && op<=13 ? 0.002 : 0);
    printf("op=%u mask=%d K=%d maxerr=%.8g %s\n",op,mask,K,maxerr,maxerr<=tolerance?"PASS":"FAIL");
    return maxerr>tolerance;
}

int main(int argc, char **argv)
{
    if (argc==2 && !strcmp(argv[1],"dma")) mode=1;
    else if (argc==2 && !strcmp(argv[1],"direct")) mode=2;
    else if (argc!=1) return 1;
    printf("path=%s\n",mode==2?"kernel-direct":mode?"dma":"inline");
    int cfg[2]={3,1};
    uint64_t h=0;
    if (remote_session_control(2,cfg,sizeof(cfg))) return 1;
    if (remote_handle64_open("file:///libbaldur_htp_skel.so?baldur_htp_skel_handle_invoke&_modver=1.0&_dom=cdsp",&h)) return 2;
    skel=h;
    struct qcom_htp_transport t={.session=&h,.skel_handle=(uint32_t)h,.target_arch=73,.workers=4,.invoke_kargs=invoke};
    void *ctx=NULL;
    int failures=qcom_htp_open(&t,&ctx);
    if (!failures) {
        failures += run(ctx,0,0);
        for (unsigned op=9;op<=16;++op) failures+=run(ctx,op,0);
        failures += run(ctx,11,1);
        failures += run(ctx,11,2);
        qcom_htp_close(ctx);
    }
    int rc=remote_handle64_close(h);
    rpcmem_deinit();
    printf("failures=%d close=%d\n",failures,rc);
    return failures || rc;
}
