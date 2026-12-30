// SPDX-License-Identifier: BSD-2-Clause-Patent
#include <assert.h>
#include <stdio.h>
#include "QcomHtpBackend.c"
#include "../QcomCdsp/QcomDirectPlan.h"

struct wire {
    struct native_ane_plan_header_v1 h;
    struct native_ane_tensor_v1 t[66];
    struct native_ane_op_v1 op[64];
    uint32_t eps;
};
int main(void)
{
    struct wire p={0};
    p.h.magic=NATIVE_ANE_PLAN_MAGIC;
    p.h.version=1;
    p.h.header_size=sizeof(p.h);
    p.h.total_size=sizeof(p);
    p.h.target_id=73;
    p.h.tensor_count=66;
    p.h.op_count=64;
    p.h.tensors_offset=offsetof(struct wire,t);
    p.h.ops_offset=offsetof(struct wire,op);
    p.eps=0x3727c5ac;
    for (unsigned i=0;i<66;i++) {
        p.t[i].rank=1;
        p.t[i].dims[0]=8192;
        p.t[i].byte_size=16384;
    }
    for (unsigned i=0;i<64;i++) {
        p.op[i].opcode=i?14:10;
        p.op[i].input[0]=i?i+1:0;
        p.op[i].input[1]=1;
        p.op[i].input[2]=p.op[i].input[3]=UINT32_MAX;
        p.op[i].output=i+2;
    }
    p.op[0].attr_offset=offsetof(struct wire,eps);
    p.op[0].attr_size=4;
    struct nh_direct_plan d;
    unsigned char unaligned[sizeof(p)+1];
    memcpy(unaligned+1,&p,sizeof(p));
    assert(nh_direct_lower(unaligned+1,sizeof(p),&d));
    assert(d.count==64 && d.bytes[2]==1048576 && d.bytes[1]==16384);
    struct qcom_htp_op ops[64];
    uint32_t count,bytes;
    assert(!qcom_htp_lower_plan(&p,sizeof(p),73,ops,64,&count,&bytes));
    assert(count==64 && bytes==sizeof(d.ops) && !memcmp(ops,d.ops,bytes));
    for (size_t n=0;n<sizeof(p);n++) assert(!nh_direct_lower(&p,n,&d));
#define BAD(field,value) do { uint32_t old=p.field; p.field=value; \
    assert(!nh_direct_lower(&p,sizeof(p),&d) && !d.count); p.field=old; } while (0)
    BAD(h.op_count,0); BAD(h.op_count,65); BAD(h.magic,0); BAD(h.flags,1);
    BAD(h.target_id,81); BAD(h.ops_offset,p.h.tensors_offset); BAD(h.scratch_size,1);
    BAD(h.tensors_offset,UINT32_MAX-3); BAD(h.tensor_count,UINT32_MAX);
    BAD(t[1].rank,2); BAD(t[0].dims[0],8193); BAD(t[3].storage_kind,1);
    BAD(t[1].byte_offset,4); BAD(t[1].byte_size,1); BAD(t[1].dtype,1);
    BAD(op[0].attr_offset,p.h.ops_offset); BAD(op[0].attr_offset,UINT32_MAX);
    BAD(op[0].attr_size,8); BAD(op[63].input[0],0); BAD(op[63].output,0);
    BAD(op[1].input[2],0); BAD(op[0].input[1],2); BAD(op[3].opcode,17);
    BAD(eps,0); BAD(eps,0xff800000); BAD(eps,0x7fc00000); BAD(eps,0xbf800000);
    assert(nh_direct_range(0xfffff000,4096,0,4096,4096,1,0));
    assert(!nh_direct_range(0xfffff000,8192,0,4096,4096,1,0));
    assert(!nh_direct_range(4096,4096,0,4096,4096,1,1));
    puts("PASS direct DMA wire, 64-op differential, bounds and invalid chains");
    return 0;
}
