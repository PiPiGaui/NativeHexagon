#include "NativeDensePlan.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>

using namespace baldur;

static Tensor tensor(Type ty, D d)
{
    Tensor t;
    t.type = ty;
    t.shape = std::move(d);
    return t;
}

static Tensor scalar(float v, D d = {})
{
    Tensor t = tensor(F32, std::move(d));

    t.data.resize(4);
    std::memcpy(t.data.data(), &v, 4);

    return t;
}

static float first(const Tensor &t)
{
    assert(t.data.size() >= 4);

    float v;
    std::memcpy(&v, t.data.data(), 4);
    return v;
}

static Node node(
    const char *name,
    V x,
    V y,
    D a = {},
    F f = {})
{
    Node n;

    n.op = name;
    n.x = std::move(x);
    n.y = std::move(y);
    n.a = std::move(a);
    n.f = std::move(f);

    return n;
}

static Caps mockCaps()
{
    Caps c;

    c.abi = BHG_ABI;
    c.workspaceBytes = 16U << 20;
    c.maxArgBytes = 65536;

    c.ioTypes =
        (1U << F16) |
        (1U << F32) |
        (1U << baldur::I8) |
        (1U << U8) |
        (1U << B1);

    for (U &v : c.types)
        v = c.ioTypes;

    c.hmxFp16 = true;
    c.hmxInt8 = true;

    return c;
}

static void testFusion()
{
    Mil m;

    m.tensors = {
        tensor(F32, {1,1,2,2}),  // 0 input
        scalar(2, {1,1,1,1}),    // 1 weight
        scalar(1, {1}),          // 2 conv bias
        scalar(3, {1,1,1,1}),    // 3 add bias
        scalar(2, {1}),          // 4 mean
        scalar(3, {1}),          // 5 variance
        scalar(4, {1}),          // 6 gamma
        scalar(-1, {1}),         // 7 beta
        tensor(F32, {1,1,2,2}),  // 8 conv
        tensor(F32, {1,1,2,2}),  // 9 add
        tensor(F32, {1,1,2,2})   // 10 BN
    };

    m.inputs = {0};
    m.outputs = {10};

    for (U id = 1; id <= 7; ++id)
        m.nodes.push_back(node("const", {}, {id}));

    m.nodes.push_back(node(
        "conv", {0,1,2}, {8},
        {1,1,1,1,1,0,0,0,0,0}));

    m.nodes.push_back(node("add", {8,3}, {9}));

    m.nodes.push_back(node(
        "batch_norm", {9,4,5,6,7}, {10},
        {}, {1.0f}));

    BaldurHtpGraph g;

    auto r = baldur_mil_check_support(m, mockCaps(), &g);

    assert(r.empty());

    assert(g.steps.size() == 3);
    assert(g.steps[0].code == PackNHWC);
    assert(g.steps[1].code == Conv);
    assert(g.steps[2].code == UnpackNCHW);

    auto &c = g.steps[1];

    assert(first(g.tensors[c.x[1]]) == 4.0f);
    assert(first(g.tensors[c.x[2]]) == 3.0f);

    // Original weights are preserved.
    assert(first(m.tensors[1]) == 2.0f);

    assert(g.wire.size() % 128 == 0);

    assert(g.wire[0] == 'B');
    assert(g.wire[1] == 'H');
    assert(g.wire[2] == 'G');
    assert(g.wire[3] == '1');

    std::puts("PASS fusion + serialization");
}

static void testTranspose()
{
    Mil m;

    m.tensors = {
        tensor(F16, {1,3,4,5}),
        tensor(F16, {1,4,5,3}),
        tensor(F16, {1,3,4,5})
    };

    m.inputs = {0};
    m.outputs = {2};

    m.nodes = {
        node("transpose", {0}, {1}, {0,2,3,1}),
        node("transpose", {1}, {2}, {0,3,1,2})
    };

    BaldurHtpGraph g;

    auto r = baldur_mil_check_support(m, mockCaps(), &g);

    assert(r.empty());
    assert(g.steps.empty());
    assert(g.inputs[0] == g.outputs[0]);

    std::puts("PASS inverse transpose elimination");
}

static void testReject()
{
    Mil m;

    m.tensors = {
        tensor(BF16, {1,3}),
        tensor(BF16, {1,3}),
        tensor(BF16, {1,3})
    };

    m.inputs = {0};
    m.outputs = {2};

    m.nodes = {
        node("gather", {0}, {1}),
        node("unknown_custom_op", {1}, {2})
    };

    BaldurHtpGraph g;

    auto r = baldur_mil_check_support(m, mockCaps(), &g);

    bool gather = false;
    bool custom = false;
    bool bf16 = false;

    for (const auto &e : r) {
        gather |= e.op == "gather";
        custom |= e.op == "unknown_custom_op";
        bf16 |= e.reason.find("bf16") != std::string::npos;
    }

    assert(gather && custom && bf16);
    assert(g.wire.empty());

    std::puts("PASS unsupported op/dtype report");
}

static void testLayout()
{
    Tensor a = tensor(F16, {1,65,4,4});

    a.cpad = 128;

    assert(baldur_mil_tensor_bytes(a) == 4096);

    Tensor b = tensor(baldur::I8, {1,129,4,4});

    b.cpad = 256;

    assert(baldur_mil_tensor_bytes(b) == 4096);

    std::puts("PASS physical layout sizes");
}

static void testMissingKernel()
{
    Mil m;

    m.tensors = {
        tensor(F16, {1,64}),
        tensor(F16, {1,64})
    };

    m.inputs = {0};
    m.outputs = {1};

    m.nodes = {
        node("relu", {0}, {1})
    };

    Caps c = mockCaps();
    c.types[Relu] = 0;

    BaldurHtpGraph g;
    auto r = baldur_mil_check_support(m, c, &g);

    assert(!r.empty());
    assert(r[0].op == "relu");
    assert(g.wire.empty());

    std::puts("PASS missing SKEL kernel");
}

static void testSDPA()
{
    Mil m;

    m.tensors = {
        tensor(F16, {1,2,8,16}),
        tensor(F16, {1,2,12,16}),
        tensor(F16, {1,2,12,32}),
        tensor(B1, {8,12}),
        tensor(F16, {1,2,8,32})
    };

    m.inputs = {0,1,2,3};
    m.outputs = {4};

    m.nodes = {
        node("scaled_dot_product_attention",
             {0,1,2,3}, {4})
    };

    BaldurHtpGraph g;

    auto r = baldur_mil_check_support(m, mockCaps(), &g);

    assert(r.empty());
    assert(g.steps.size() == 1);
    assert(g.steps[0].code == SDPA);
    assert(g.steps[0].f[0] == 0.25f);

    m.tensors[3].shape = {8,11};

    r = baldur_mil_check_support(m, mockCaps(), &g);

    assert(!r.empty());

    std::puts("PASS SDPA mask and dimensions");
}

static void testDensePlan()
{
    BaldurHtpGraph g;
    g.tensors={tensor(F16,{64,128}),tensor(F16,{128,64}),tensor(F16,{64,64}),
               tensor(F16,{64}),tensor(F16,{64,64}),tensor(F16,{64,64})};
    g.inputs={0};
    g.outputs={5};
    g.tensors[1].data.resize(128*64*2);
    g.tensors[3].data.resize(128,0x33);
    for (uint16_t i=0;i<128*64;i++)
        memcpy(g.tensors[1].data.data()+2*i,&i,2);
    Step mm,add,relu;
    mm.code=Matmul; mm.x={0,1}; mm.y={2}; mm.a={0,0};
    add.code=Add; add.x={2,3}; add.y={4};
    relu.code=Relu; relu.x={4}; relu.y={5};
    g.steps={mm,add,relu};
    baldur::B plan;
    assert(lowerDensePlan(g,plan));
    assert(plan.size()==128+2*64*129);
    BhSparse h;
    memcpy(&h,plan.data(),sizeof(h));
    assert(h.layers==1 && h.relu==1 && h.k==128 && h.n[0]==64);
    assert(!memcmp(plan.data()+plan.size()-128,g.tensors[3].data.data(),128));
    auto kn=g.tensors[1].data;
    for (U c=0;c<128;c++) for (U j=0;j<64;j++) {
        unsigned offset=(j/32)*4096+(c/2)*64+(j%32)*2+c%2;
        assert(!memcmp(plan.data()+128+2*offset,kn.data()+2*(c*64+j),2));
        memcpy(g.tensors[1].data.data()+2*(j*128+c),kn.data()+2*(c*64+j),2);
    }
    g.tensors[1].shape={64,128};
    g.steps[0].a={0,1};
    baldur::B transposed;
    assert(lowerDensePlan(g,transposed) && plan==transposed);
    g.steps[0].a={1,1};
    assert(!lowerDensePlan(g,plan) && plan.empty());
    g.steps[0].a={0,1};
    g.tensors[1].strides={129,1};
    assert(!lowerDensePlan(g,plan));
    g.tensors[1].strides.clear();
    g.steps[1].x[1]=Bad;
    assert(!lowerDensePlan(g,plan));
    g.steps[1].x[1]=3;
    g.tensors[3].data.pop_back();
    assert(!lowerDensePlan(g,plan));
    std::puts("PASS dense HMX packing, matmul + bias + ReLU and rejection");
}

static void testPaddedChain()
{
    BaldurHtpGraph g;
    g.inputs={0}; g.outputs={5};
    g.tensors={tensor(F16,{7,129}),tensor(F16,{7,129}),tensor(F16,{97,129}),
               tensor(F16,{7,97}),tensor(F16,{7,97}),tensor(F16,{7,97})};
    g.tensors[0].strides={160,1};
    g.tensors[5].strides={128,1};
    g.tensors[2].data.resize(2*97*129,0x31);
    Step in,fc,act,out;
    in.code=Reshape; in.x={0}; in.y={1};
    fc.code=Linear; fc.x={1,2}; fc.y={3};
    act.code=Gelu; act.a={1}; act.x={3}; act.y={4};
    out.code=Reshape; out.x={4}; out.y={5};
    g.steps={in,fc,act,out};
    baldur::B plan;
    assert(lowerDensePlan(g,plan));
    DenseIO io;
    memcpy(&io,plan.data(),sizeof(io));
    assert(io.rows==7 && io.paddedRows()==32 && io.spec.gelu==1);
    assert(io.spec.shape.k==192 && io.spec.shape.n[0]==128);
    assert(io.inBytes()==2*(6*160+129) && io.outBytes()==2*(6*128+97));
    assert(plan.size()==128+2*128*193);
    assert(plan[128]==0x31 && plan[128+2*64*64+2]==0);
    assert(!lowerDensePlan(g,plan,false));
    g.steps[2].a={0};
    assert(!lowerDensePlan(g,plan));
    g.steps[2].a.clear(); g.steps[2].code=Silu;
    assert(lowerDensePlan(g,plan));
    g.tensors[0].strides={128,1};
    assert(!lowerDensePlan(g,plan));
    g.tensors[0].strides={160,1};
    g.tensors[1].shape={3,301};
    assert(!lowerDensePlan(g,plan));
    std::puts("PASS E5RT stride, padded weights, GELU mode and shape guards");
}

static void testPreNormBlock() {
    BaldurHtpGraph g;
    auto value=[&](D shape,size_t bytes=0) {
        Tensor t=tensor(F16,shape);
        t.data.resize(bytes);
        g.tensors.push_back(t);
        return U(g.tensors.size()-1);
    };
    auto half=[&](_Float16 h) {
        U id=value({},2);
        memcpy(g.tensors[id].data.data(),&h,2);
        return id;
    };
    auto node=[&](Code code,V args,int n=64,D a={},F f={}) {
        Step s;
        s.code=code; s.x=args; s.a=a; s.f=f;
        s.y={value({32,n})};
        g.steps.push_back(s);
        return s.y[0];
    };
    auto fc=[&](U x) {
        return node(Linear,{x,value({64,64},8192),value({64},128)});
    };
    U x=value({32,64});
    g.inputs={x};
    U z=node(LayerNorm,{x},64,{1},{.001f});
    U q=fc(z),k=fc(z),v=fc(z);
    U scores=node(Matmul,{q,k},32,{0,1});
    U p=node(Softmax,{node(Mul,{scores,half(.125f)},32)},32,{1});
    U h=node(Add,{x,fc(node(Matmul,{p,v},64,{0,0}))});
    U r=node(ReduceMean,{node(Mul,{h,h})},1,{1,1});
    U inv=node(Rsqrt,{node(Add,{r,half(.001f)},1)},1,{},{0});
    U normalized=node(Mul,{h,inv});
    U gate=node(Silu,{fc(normalized)});
    U product=node(Mul,{gate,fc(normalized)});
    g.outputs={fc(node(Add,{h,fc(product)}))};
    baldur::B blob;
    assert(lowerPreNormBlock(g,blob) && blob.size()==66688);
    DenseIO io;
    memcpy(&io,blob.data(),sizeof(io));
    assert(io.spec.kind==BH_PRENORM && io.spec.shape.layers==8);
    for(U i=0;i<22;i++) {
        auto original=g.steps[i];
        g.steps[i].x[0]=Bad;
        assert(!lowerPreNormBlock(g,blob) && blob.empty());
        g.steps[i]=original;
    }
    g.steps[6].a={0};
    assert(!lowerPreNormBlock(g,blob));
    g.steps[6].a={1};
    g.steps[5].x[1]=half(.25f);
    assert(!lowerPreNormBlock(g,blob));
    g.steps[5].x[1]=half(.125f);
    g.tensors[k].strides={65,1};
    assert(!lowerPreNormBlock(g,blob));
    g.tensors[k].strides.clear();
    g.steps[13].f={.001f};
    assert(!lowerPreNormBlock(g,blob));
}

int main()
{
    testDensePlan();
    testPreNormBlock();
    testPaddedChain();
    testFusion();
    testTranspose();
    testReject();
    testLayout();
    testMissingKernel();
    testSDPA();

    std::puts("BaldurMilLowering tests passed");
    return 0;
}
