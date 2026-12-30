// Exercise the real daemon procedure without opening the system daemon service.
// Compile this translation unit instead of baldur_aned.mm for isolated checks.
#import <CoreML/CoreML.h>
#include <fstream>
#define main daemon_entry
#include "../package/NativeANE/baldur_aned.mm"
#undef main

static int probe(const std::string &dir,bool host,bool sparse) {
    std::ifstream ms(dir+"/model.mil"), ws(dir+"/weights/weight.bin",std::ios::binary);
    std::string text((std::istreambuf_iterator<char>(ms)),{}), err;
    baldur::B weights((std::istreambuf_iterator<char>(ws)),{});
    Procedure proc;
    baldur::Report issues;
    if (!baldur::parseMil(text,weights,proc.mil,err) ||
        !baldur::baldur_mil_lower(proc.mil,makeBaldurHtpCaps(),proc.graph,issues)) {
        fprintf(stderr,"lower failed %s %s\n",err.c_str(),issues.empty()?"":issues.front().reason.c_str());
        return 2;
    }
    baldur::B plan;
    if (!(sparse?packSparsePlan(proc.graph,plan):baldur::lowerDensePlan(proc.graph,plan))) return 3;
    printf("steps=%zu plan=%zu sparse=%d\n",proc.graph.steps.size(),plan.size(),sparse);
    NSURL *url=[NSURL fileURLWithPath:[NSString stringWithUTF8String:dir.c_str()]];
    MLModelConfiguration *config=[MLModelConfiguration new];
    config.computeUnits=MLComputeUnitsCPUOnly;
    NSError *error=nil;
    MLModel *cpu=[MLModel modelWithContentsOfURL:url configuration:config error:&error];
    auto *x=[[MLMultiArray alloc] initWithShape:@[@64,@256] dataType:MLMultiArrayDataTypeFloat16 error:&error];
    auto *input=[[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"x":x} error:&error];
    if (!cpu || !input || x.strides[0].intValue!=256 || x.strides[1].intValue!=1) return 4;
    static H data[8][16384];
    static float ref[8][8192];
    U seed=73;
    for(int b=0;b<8;b++) {
        for(auto &v:data[b]) { seed=seed*1664525+1013904223; v=(int(seed>>24)-128)/128.f; }
        memcpy(x.dataPointer,data[b],32768);
        auto *result=[cpu predictionFromFeatures:input error:&error];
        if (result.featureNames.count!=1) return 5;
        auto *out=[result featureValueForName:result.featureNames.anyObject].multiArrayValue;
        if (out.count!=8192) return 6;
        for(int j=0;j<8192;j++) ref[b][j]=out[j].floatValue;
    }
    if(host) { puts("CPU references ready"); return 0; }
    auto &h=gState.htp;
    if(!h.ensureLive() || !(h.features&(sparse?BH_FEATURE_SPARSE:BH_FEATURE_DENSE))) return 7;
    static BanPayload packet;
    packet.inputSid=1;
    packet.inputSize=32768;
    gActiveReq.packet=&packet;
    BanSessionEval session={};
    session.tag=BAN_SESSION_TAG;
    session.inputBytes=32768;
    session.outputBytes=16384;
    std::vector<U> in={1},out={2};
    for(int route=0;route<2;route++) {
        gActiveReq.session=route?&session:nullptr;
        std::vector<double> times;
        float worst=0;
        h.finishBurst();
        for(int i=0;i<102;i++) {
            int b=i%8;
            memcpy(packet.input,data[b],32768);
            packet.outputCount=0;
            bool ran=false;
            auto start=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            bool ok=executeProcedure(proc,in,out,&ran);
            double us=(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-start)*.001;
            if(!ok || !ran || proc.dense==sparse || packet.outputCount!=1 ||
               packet.outputSize[0]!=16384 || packet.outputSid[0]!=2) {
                fprintf(stderr,"failed route=%d iter=%d rpc=%x\n",route,i,h.streamResult);
                return 8;
            }
            if(i) times.push_back(us); else printf("route=%d first_us=%.2f\n",route,us);
            for(int j=0;j<8192;j++) {
                float actual=((H *)packet.output[0])[j], delta=fabsf(actual-ref[b][j]);
                if(!std::isfinite(delta) || delta>0.002f) {
                    fprintf(stderr,"mismatch %d %d %g vs %g\n",i,j,actual,ref[b][j]);
                    return 9;
                }
                worst=std::max(worst,delta);
            }
        }
        std::sort(times.begin(),times.end());
        printf("PASS procedure session=%d p50_us=%.2f p90_us=%.2f maxerr=%g replies=%llu bursts=%llu\n",
             route,times[50],times[90],worst,(unsigned long long)h.replies,(unsigned long long)h.bursts);
    }
    gActiveReq={};
    h.clearResident();
    return 0;
}
int main(int argc,char **argv) {
    if(argc!=3) return 1;
    @autoreleasepool {
        gVerbose=false;
        int rc=probe(argv[1],!strcmp(argv[2],"host"),strstr(argv[1],"sparse")!=nullptr);
        gState.htp.releaseSession();
        printf("rc=%d\n",rc);
        return rc;
    }
}
