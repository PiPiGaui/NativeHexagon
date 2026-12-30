// Run against an isolated skel using the same RPC and pinned DMA path as Metal.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <dlfcn.h>
#include "../package/QcomHtp/bh.h"
typedef struct { void *pv; size_t len; } Arg;
static int (*invoke)(uint64_t,uint32_t,void*);
static void *(*alloc_dma)(int,uint32_t,int);
static void (*free_dma)(void *);
static uint64_t handle;
static int receipt(const int *r) {
    printf("arch=%d power=%d init=%d vtcm=%d hmx=%d context=%d mapped=%d lock=%d unlock=%d release=%d destroy=%d ",
        r[0],r[1],r[2],r[3],r[4],r[5],r[6],r[7],r[8],r[9],r[10]);
    return r[0]!=73||r[1]||r[2]||r[3]||r[4]||!r[5]||!r[6]||r[7]||r[8]||r[9]||r[10];
}
static int bench(U n,int mode,int runs) {
    int hmx=mode==1, half=mode==2;
    if (!n || n>512 || n%32 || runs<1 || runs>20) return 1;
    U len=n*n, size=hmx?128+2*len:half?2*len:4*len;
    H *a=alloc_dma(25,0,len*2), *b=alloc_dma(25,0,len*2);
    int *out=alloc_dma(25,0,size);
    float *ref=calloc(len,sizeof(float));
    int rc=1;
    if(!a||!b||!out||!ref) goto cleanup;
    int varied=getenv("BH_VARIED")!=NULL;
    U seed=587;
    for(U i=0;i<len;++i) {
        seed=1664525*seed+1013904223;
        a[i]=((int)(seed>>30)-2)*0.25f;
        b[i]=((int)((seed>>23)&3)-2)*0.25f;
        if(varied) {
            a[i]=((int)(seed>>16)-32768)/65536.f;
            b[i]=((int)(seed&65535)-32768)/65536.f;
        }
    }
    for(U i=0;i<n;++i)for(U j=0;j<n;++j)
        for(U k=0;k<n;++k)ref[i*n+j]+=(float)a[i*n+k]*(float)b[j*n+k];
    Op op={.op=half?MM:MM32,.m=n,.n=n,.k=n};
    Arg args[]={{hmx?(void*)&n:(void*)&op,hmx?sizeof(n):sizeof(op)},{a,len*2},{b,len*2},{out,size}};
    for(int pass=0;pass<runs;pass++) {
        memset(out,0xff,size);
        uint64_t t=clock_gettime_nsec_np(CLOCK_MONOTONIC);
        rc=invoke(handle,hmx?0x09030100:0x03030100,args);
        uint64_t ns=clock_gettime_nsec_np(CLOCK_MONOTONIC)-t;
        printf("%s n=%u pass=%d rpc_us=%llu rc=%d ",hmx?"HMX":half?"MM16":"HVX",n,pass,(unsigned long long)(ns/1000),rc);
        if(rc || (hmx && receipt(out))) { puts("failed"); rc=1; break; }
        if(hmx) printf("pack=%d dot=%d unpack=%d vec=%d unlockHVX=%d ",out[11],out[12],out[13],out[14],out[15]);
        if(hmx && out[15]) {rc=1;break;}
        U bad=0; float maxerr=0;
        for(U i=0;i<len;++i) {
            float v=half?(float)((H*)out)[i]:hmx?(float)((H*)(out+32))[i]:((float*)out)[i];
            float err=__builtin_fabsf(v-ref[i]);
            if(err>maxerr)maxerr=err;
            float tol=varied?(0.00025f+0.001f*__builtin_fabsf(ref[i])):((hmx||half)?0.0f:0.0001f);
            if(!(err<=tol) && ++bad<=3)printf("[%u]=%g/%g ",i,v,ref[i]);
        }
        printf("maxerr=%g bad=%u/%u\n",maxerr,bad,len);
        if(bad) {rc=1;break;}
    }
cleanup:
    if(out)free_dma(out);
    if(b)free_dma(b);
    if(a)free_dma(a);
    free(ref);
    return rc;
}
int main(int argc,char **argv) {
    setbuf(stdout,NULL);
    void *dl = dlopen("./libcdsprpc.dylib",RTLD_NOW);
    if(!dl){fprintf(stderr,"%s\n",dlerror());return 1;}
    int (*control)(uint32_t,void*,uint32_t)=dlsym(dl,"remote_session_control");
    int (*open64)(const char*,uint64_t*)=dlsym(dl,"remote_handle64_open");
    int (*close64)(uint64_t)=dlsym(dl,"remote_handle64_close");
    void (*deinit)(void)=dlsym(dl,"rpcmem_deinit");
    invoke=dlsym(dl,"remote_handle64_invoke");
    alloc_dma=dlsym(dl,"rpcmem_alloc");free_dma=dlsym(dl,"rpcmem_free");
    int cfg[]={3,1},result[32]={0};
    if(!deinit||!control||!open64||!close64||!invoke||!alloc_dma||!free_dma||control(2,cfg,sizeof(cfg)))return 2;
    int rc=open64("file:///libbaldur_htp_skel.so?baldur_htp_skel_handle_invoke&_modver=1.0&_dom=cdsp",&handle);
    if(rc||!handle){deinit();fprintf(stderr,"open=%d\n",rc);return 3;}
    Arg arg={result,32};
    rc=invoke(handle,0x02000100,&arg);
    printf("caps=%d v=%d workers=%d\n",rc,result[1],result[3]);
    if(result[1]!=73)rc=1;
    if(!rc && argc==2 && !strcmp(argv[1],"lock")){
        arg.len=sizeof(result);
        rc=invoke(handle,0x08000100,&arg);
        printf("invoke=%d ",rc);
        if(!rc)rc=receipt(result);
        puts("");
    } else if(!rc && argc>=4 && (!strcmp(argv[1],"hmx")||!strcmp(argv[1],"hvx")||!strcmp(argv[1],"mm16"))) {
        int hmx=!strcmp(argv[1],"mm16")?2:!strcmp(argv[1],"hmx");
        if(hmx!=1 && result[3]!=4)rc=1;
        for(int i=3;i<argc && !rc;++i)rc=bench(atoi(argv[i]),hmx,atoi(argv[2]));
    } else if(argc!=1)rc=1;
    uint64_t t=clock_gettime_nsec_np(CLOCK_MONOTONIC);
    int closed=close64(handle);
    printf("close=%d us=%llu\n",closed,(unsigned long long)((clock_gettime_nsec_np(CLOCK_MONOTONIC)-t)/1000));
    deinit();
    return rc||closed;
}
