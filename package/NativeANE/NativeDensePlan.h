#pragma once
#include "BaldurMilLowering.h"
#include "../QcomHtp/bh.h"
#include <cstring>

namespace baldur {
struct DenseIO {
    BhDense spec;
    U rows, inCols, outCols, inStride, outStride;
    U paddedRows() const { return spec.rows ? spec.rows : BH_BATCH; }
    U inBytes() const { return 2*((rows-1)*inStride+inCols); }
    U outBytes() const { return 2*((rows-1)*outStride+outCols); }
};
static_assert(sizeof(DenseIO)<=BH_LINE);
inline U tileCols(U n) { return (n+63U)&~63U; }

// Lower only a single, contiguous chain. A failed match leaves no partial plan.
inline bool lowerDensePlan(const BaldurHtpGraph &g, B &out, bool wide=true, bool stream=false) {
    out.clear();
    if (g.inputs.size()!=1 || g.outputs.size()!=1) return false;
    auto plain=[](const Tensor &t) {
        if (t.type!=F16 || t.cpad || t.lut.valid() || t.shape.empty()) return false;
        if (!t.strides.empty() && t.strides.size()!=t.shape.size()) return false;
        int stride=1;
        for (size_t i=t.shape.size();i--;) {
            int d=t.shape[i];
            if (d<1 || d>BH_DENSE_COLS*BH_DENSE_COLS/stride ||
                (d>1 && !t.strides.empty() && t.strides[i]!=stride)) return false;
            stride*=d;
        }
        return true;
    };
    U last=g.inputs[0];
    if(last>=g.tensors.size() || g.tensors[last].shape.size()!=2) return false;
    int rows=g.tensors[last].shape[0];
    if(rows<1 || rows>BH_BATCH) return false;
    auto matrix=[&](U id) {
        const auto &t=g.tensors[id];
        if (t.shape.size()!=2 || t.shape[0]!=rows || t.shape[1]<1 ||
            t.shape[1]>(wide?int(BH_DENSE_COLS):int(BH_COLS))) return false;
        if (plain(t)) return true;
        return (id==g.inputs[0] || id==g.outputs[0]) && !t.cpad && t.type==F16 &&
               !t.isConstant() && t.strides.size()==2 && t.strides[1]==1 &&
               t.strides[0]>=t.shape[1] && t.strides[0]<=BH_DENSE_COLS;
    };
    if (!matrix(last)) return false;
    DenseIO io={};
    io.rows=rows;
    io.spec.rows=wide && rows<=32 ? 32 : 0;
    io.inCols=g.tensors[last].shape[1];
    io.inStride=rows==1 || g.tensors[last].strides.empty()?io.inCols:g.tensors[last].strides[0];
    auto &h=io.spec.shape;
    h.k=tileCols(io.inCols);
    U words=0;
    B blob(BH_LINE);
    bool canBias=false;
    for (const Step &st:g.steps) {
        if (st.x.empty() || st.x[0]!=last || st.y.size()!=1 || st.y[0]>=g.tensors.size()) return false;
        for (U id:st.x) if (id>=g.tensors.size()) return false;
        U k=g.tensors[last].shape[1];
        last=st.y[0];
        if (!matrix(last)) return false;
        U n=g.tensors[last].shape[1];
        // E5RT inserts shape-preserving copies at both IOSurface boundaries.
        if (st.code==Reshape && st.x.size()==1 && k==n) continue;
        if ((st.code==Relu || st.code==Silu || st.code==Gelu) && st.x.size()==1 && h.layers && k==n) {
            U bit=1U<<(h.layers-1);
            if ((h.relu | io.spec.silu | io.spec.gelu)&bit) return false;
            if (st.code==Relu) h.relu|=bit;
            else if (!wide) return false;
            else if (st.code==Silu) io.spec.silu|=bit;
            else if (st.a==D{1}) io.spec.gelu|=bit;
            else return false;
            canBias=false;
            continue;
        }
        U pk=tileCols(k), pn=tileCols(n);
        auto bias=[&](U id) {
            const Tensor &t=g.tensors[id];
            if (!plain(t) || t.shape!=D{int(n)} || t.data.size()!=2*n) return false;
            memcpy(blob.data()+blob.size()-2*pn,t.data.data(),2*n);
            return true;
        };
        if (st.code==Add && st.x.size()==2 && canBias && k==n) {
            if (!bias(st.x[1])) return false;
            canBias=false;
            continue;
        }
        const bool mm=st.code==Matmul;
        if (h.layers>=BH_LAYERS || (mm ? (st.x.size()!=2 || (st.a!=D{0,0} && st.a!=D{0,1}))
             : (st.code!=Linear || (st.x.size()!=2 && st.x.size()!=3)))) return false;
        bool kn=mm && !st.a[1];
        const Tensor &w=g.tensors[st.x[1]];
        if (!plain(w) || w.shape!=(kn?D{int(k),int(n)}:D{int(n),int(k)}) ||
            w.data.size()!=2*k*n) return false;
        words+=pn*pk;
        if(words>(stream?BH_STREAM_WORDS:BH_DENSE_WORDS)) return false;
        size_t begin=blob.size();
        blob.resize(begin+2*pn*(pk+1));
        for (U j=0;j<n;j++) for (U c=0;c<k;c++) {
            U p=(j/32)*32*pk+(c/2)*64+2*(j%32)+c%2;
            memcpy(blob.data()+begin+2*p,w.data.data()+2*(kn?c*n+j:j*k+c),2);
        }
        canBias=st.x.size()==2;
        if (!canBias && !bias(st.x[2])) return false;
        h.n[h.layers++]=pn;
    }
    if (!h.layers || last!=g.outputs[0]) return false;
    io.outCols=g.tensors[last].shape[1];
    io.outStride=rows==1 || g.tensors[last].strides.empty()?io.outCols:g.tensors[last].strides[0];
    memcpy(blob.data(),&io,sizeof(io));
    out.swap(blob);
    return true;
}

// Single-head pre-norm encoder with a SwiGLU MLP. Match tensor edges,
// not names or model IDs. The DSP schedule requires compact FP16 slots.
inline bool lowerPreNormBlock(const BaldurHtpGraph &g,B &out) {
    out.clear();
    if(g.inputs.size()!=1 || g.outputs.size()!=1 || g.steps.size()!=22) return false;
    const auto &s=g.steps;
    auto valid=[&](U id,const D &shape,size_t bytes=0) {
        if(id>=g.tensors.size()) return false;
        const auto &t=g.tensors[id];
        if(t.type!=F16 || t.cpad || t.lut.valid() || t.shape!=shape || t.placeholderConst || t.data.size()!=bytes) return false;
        if(t.strides.empty()) return true;
        if(t.strides.size()!=shape.size()) return false;
        int stride=1;
        for(size_t i=shape.size();i--;) {
            if(t.strides[i]!=stride) return false;
            stride*=shape[i];
        }
        return true;
    };
    U input=g.inputs[0];
    if(!valid(input,{32,64})) return false;
    for(size_t i=0;i<s.size();i++) {
        int cols=(i>=4 && i<=6)?32:(i>=11 && i<=13)?1:64;
        if(s[i].y.size()!=1 || !valid(s[i].y[0],{32,cols}) || s[i].y[0]==input) return false;
        for(size_t j=0;j<i;j++) if(s[i].y==s[j].y) return false;
    }
    auto y=[&](int i){return s[i].y[0];};
    auto op=[&](int i,Code code,V x,D attrs=D{}) {
        return s[i].code==code && s[i].x==x && s[i].a==attrs;
    };
    auto scalar=[&](int i,Code code,U x,float &v) {
        if(s[i].code!=code || s[i].x.size()!=2 || s[i].x[0]!=x || !valid(s[i].x[1],{},2)) return false;
        _Float16 half;
        memcpy(&half,g.tensors[s[i].x[1]].data.data(),2);
        v=float(half);
        return !!__builtin_isfinite(v);
    };
    float scale,eps;
    if(!op(0,LayerNorm,{input},{1}) || s[0].f.size()!=1 || !(s[0].f[0]>0) ||
       !__builtin_isfinite(s[0].f[0]) || !op(4,Matmul,{y(1),y(2)},{0,1}) ||
       !scalar(5,Mul,y(4),scale) || scale!=0.125f || !op(6,Softmax,{y(5)},{1}) ||
       !op(7,Matmul,{y(6),y(3)},{0,0}) || !op(9,Add,{input,y(8)}) ||
       !op(10,Mul,{y(9),y(9)}) || !op(11,ReduceMean,{y(10)},{1,1}) ||
       !scalar(12,Add,y(11),eps) || eps<=0 || !op(13,Rsqrt,{y(12)}) || s[13].f!=F{0} ||
       !op(14,Mul,{y(9),y(13)}) || !op(16,Silu,{y(15)}) || !op(18,Mul,{y(16),y(17)}) ||
       !op(20,Add,{y(9),y(19)}) || y(21)!=g.outputs[0]) return false;
    DenseIO io={};
    io.rows=io.spec.rows=32;
    io.inCols=io.outCols=io.inStride=io.outStride=io.spec.shape.k=64;
    io.spec.kind=BH_PRENORM;
    io.spec.ln_eps=s[0].f[0];
    io.spec.rms_eps=eps;
    B blob(BH_LINE);
    auto projection=[&](int i,U src) {
        const auto &a=s[i].x;
        if(s[i].code!=Linear || a.size()!=3 || a[0]!=src ||
           !valid(a[1],{64,64},8192) || !valid(a[2],{64},128)) return false;
        const auto &w=g.tensors[a[1]].data;
        const auto &bias=g.tensors[a[2]].data;
        size_t base=blob.size();
        blob.resize(base+8192);
        for(U j=0;j<64;j++) for(U k=0;k<64;k++) {
            U p=(j/32)*2048+(k/2)*64+2*(j%32)+k%2;
            memcpy(blob.data()+base+2*p,w.data()+2*(j*64+k),2);
        }
        blob.insert(blob.end(),bias.begin(),bias.end());
        io.spec.shape.n[io.spec.shape.layers++]=64;
        return true;
    };
    if(!projection(1,y(0)) || !projection(2,y(0)) || !projection(3,y(0)) ||
       !projection(8,y(7)) || !projection(15,y(14)) || !projection(17,y(14)) ||
       !projection(19,y(18)) || !projection(21,y(20))) return false;
    memcpy(blob.data(),&io,sizeof(io));
    out.swap(blob);
    return true;
}
}
